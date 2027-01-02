import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import wandb
from rqvae.model import RQVAE
from train.train_baseline import get_device, set_seed

console = Console()


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None, help="Path to YAML")
    config_args, _ = config_parser.parse_known_args()

    parser = argparse.ArgumentParser(
        parents=[config_parser], description="Train and evaluate a RQVAE model."
    )
    parser.add_argument("--modelname", type=str, help="Model name")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument(
        "--ckpt_path", type=str, default="./checkpoints", help="Checkpoint path"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/processed/beauty",
        help="Path to the data directory",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for training and evaluation",
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./results",
        help="Directory to save JSON evaluation metrics",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="OpenTIGER",
        help="Weights & Biases project name",
    )
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")

    parser.add_argument(
        "--num_embed",
        type=int,
        default=256,
        help="Number of embeddings in the codebook",
    )
    parser.add_argument(
        "--embed_dim", type=int, default=32, help="Dimension of each embedding vector"
    )
    parser.add_argument(
        "--num_quantizers",
        type=int,
        default=3,
        help="Number of quantizers in the RQVAE model",
    )
    parser.add_argument(
        "--beta", type=float, default=0.25, help="Weight for the commitment loss"
    )
    parser.add_argument(
        "--quant_mode",
        type=str,
        default="vanilla",
        choices=["ema", "sinkhorn", "vanilla"],
        help="Quantization mode: 'ema' , 'sinkhorn' or 'vanilla'",
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.99,
        help="Decay rate for EMA updates (only used in 'ema' mode)",
    )
    parser.add_argument(
        "--ema_eps",
        type=float,
        default=1e-5,
        help="Small constant for numerical stability in EMA updates (only used in 'ema' mode",
    )
    parser.add_argument(
        "--ema_dead_threshold",
        type=float,
        default=0.01,
        help="Threshold for dead embeddings in EMA updates (only used in 'ema' mode)",
    )
    parser.add_argument(
        "--sinkhorn_eps",
        type=float,
        default=0.05,
        help="Regularization parameter for Sinkhorn algorithm (only used in 'sinkhorn' mode)",
    )
    parser.add_argument(
        "--sinkhorn_iters",
        type=int,
        default=3,
        help="Number of iterations for Sinkhorn algorithm (only used in 'sinkhorn' mode)",
    )
    parser.add_argument(
        "--use_kmeans_init",
        action=argparse.BooleanOptionalAction,
        help="Use KMeans initialization for embeddings (only used in 'vanilla' mode)",
    )

    if config_args.config is not None:
        with open(config_args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        parser.set_defaults(**config)

    args = parser.parse_args()
    assert args.modelname is not None, (
        "请通过 --config 或 --modelname 指定模型（rqvae）"
    )
    return args


def evaluate_codebook(model, dataloader, device, num_embed):
    model.eval()
    with torch.no_grad():
        total_codes = []
        total_recon_loss = 0.0
        for (x,) in dataloader:
            x = x.to(device)
            x_hat, recon_loss, vq_loss, total_loss, codes = model(x)
            total_codes.append(codes.cpu())
            total_recon_loss += recon_loss.item() * x.size(0)

        all_codes = torch.concat(total_codes, dim=0)  # [12101,num_quantizers]

        total_recon_loss /= len(all_codes)

        util_L1 = all_codes[:, 0].unique().numel() / num_embed
        util_L2 = all_codes[:, 1].unique().numel() / num_embed
        util_L3 = all_codes[:, 2].unique().numel() / num_embed

        counter = collections.Counter(map(tuple, all_codes.cpu().tolist()))
        collision_rate = 1.0 - len(counter) / len(all_codes)

        max_bucket_size = max(counter.values())

        return {
            "eval_recon_loss": total_recon_loss,
            "util_L1": util_L1,
            "util_L2": util_L2,
            "util_L3": util_L3,
            "collision_rate": collision_rate,
            "max_bucket_size": max_bucket_size,
        }


def train(
    model,
    modelname,
    lr,
    weight_decay,
    ckpt_path,
    epochs,
    train_dataloader,
    val_dataloader,
    device,
    num_embed,
    results_dir,
    run_name,
    config,
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_path / f"{run_name}_best.pt"

    best_collision_rate = float("inf")
    best_recon_loss = float("inf")
    best_epoch = -1

    for epoch in tqdm(range(epochs), desc=f"Training {run_name}"):
        model.train()
        recon_loss_total = 0.0
        vq_loss_total = 0.0
        total_loss_total = 0.0

        # TensorDataset(emb_tensor) 每次迭代返回的是一个 单元素 tuple (x,)（不是裸张量 x），所以循环里要记得解包
        for (x,) in train_dataloader:
            x = x.to(device)
            optimizer.zero_grad()
            x_hat, recon_loss, vq_loss, total_loss, codes = model(x)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            recon_loss_total += recon_loss.item()
            vq_loss_total += vq_loss.item()
            total_loss_total += total_loss.item()

        avg_recon = recon_loss_total / len(train_dataloader)
        avg_vq = vq_loss_total / len(train_dataloader)
        avg_total = total_loss_total / len(train_dataloader)

        val_metrics = evaluate_codebook(model, val_dataloader, device, num_embed)

        wandb.log(
            {
                "epoch": epoch + 1,
                "train/recon_loss": avg_recon,
                "train/vq_loss": avg_vq,
                "train/total_loss": avg_total,
                "val/eval_recon_loss": val_metrics["eval_recon_loss"],
                "val/util_L1": val_metrics["util_L1"],
                "val/util_L2": val_metrics["util_L2"],
                "val/util_L3": val_metrics["util_L3"],
                "val/collision_rate": val_metrics["collision_rate"],
                "val/max_bucket_size": val_metrics["max_bucket_size"],
            }
        )

        console.print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Loss: {avg_total:.6f} (Recon: {avg_recon:.6f}, VQ: {avg_vq:.6f}) | "
            f"Util: {val_metrics['util_L1']:.1%}/{val_metrics['util_L2']:.1%}/{val_metrics['util_L3']:.1%} | "
            f"Coll: {val_metrics['collision_rate']:.2%} | "
            f"MaxBucket: {val_metrics['max_bucket_size']}"
        )

        if val_metrics["max_bucket_size"] < num_embed and (
            val_metrics["collision_rate"] < best_collision_rate
            or (
                val_metrics["collision_rate"] == best_collision_rate
                and val_metrics["eval_recon_loss"] < best_recon_loss
            )
        ):
            best_collision_rate = val_metrics["collision_rate"]
            best_recon_loss = val_metrics["eval_recon_loss"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_ckpt)
            console.print(
                f"  [bold green]★ New best at Epoch {best_epoch:03d} | "
                f"Coll: {best_collision_rate:.2%} | "
                f"Recon: {best_recon_loss:.6f} | "
                f"MaxBucket: {val_metrics['max_bucket_size']} "
                f"(saved to {best_ckpt})[/bold green]"
            )

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_metrics = evaluate_codebook(model, val_dataloader, device, num_embed)
    best_collision_rate = val_metrics["collision_rate"]
    best_recon_loss = val_metrics["eval_recon_loss"]

    table = Table(
        title=f"Final Evaluation Metrics ({run_name}, Best Epoch {best_epoch})",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="bold green")
    table.add_row("Eval Recon MSE", f"{val_metrics['eval_recon_loss']:.6f}")
    table.add_row("Utilization L1", f"{val_metrics['util_L1']:.2%}")
    table.add_row("Utilization L2", f"{val_metrics['util_L2']:.2%}")
    table.add_row("Utilization L3", f"{val_metrics['util_L3']:.2%}")
    table.add_row("Collision Rate (3-tuple)", f"{val_metrics['collision_rate']:.2%}")
    table.add_row("Max Bucket Size", f"{val_metrics['max_bucket_size']}")
    console.print(table)

    best_log = {
        "best/epoch": best_epoch,
        **{f"best/{k}": v for k, v in val_metrics.items()},
    }
    wandb.log(best_log)
    wandb.summary.update(best_log)

    results_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"{run_name}_metrics.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "best_epoch": best_epoch,
                "best_collision_rate": best_collision_rate,
                "best_recon_loss": best_recon_loss,
                "final_eval_metrics": val_metrics,
            },
            f,
            indent=2,
        )
    console.print(f"[cyan]Metrics saved to {result_file}[/cyan]")
    wandb.finish()


def main():
    args = parse_args()

    modelname = args.modelname
    lr = args.lr
    weight_decay = args.weight_decay
    epochs = args.epochs
    ckpt_path = Path(args.ckpt_path)
    data_dir = args.data_dir
    batch_size = args.batch_size
    dropout = args.dropout
    seed = args.seed
    results_dir = Path(args.results_dir)
    wandb_project = args.wandb_project
    no_wandb = args.no_wandb
    num_embed = args.num_embed
    embed_dim = args.embed_dim
    num_quantizers = args.num_quantizers
    beta = args.beta
    quant_mode = args.quant_mode
    ema_decay = args.ema_decay
    ema_eps = args.ema_eps
    ema_dead_threshold = args.ema_dead_threshold
    sinkhorn_eps = args.sinkhorn_eps
    sinkhorn_iters = args.sinkhorn_iters
    use_kmeans_init = args.use_kmeans_init

    cfg_text = "\n".join(f"[cyan]{k:<16}[/cyan]: {v}" for k, v in vars(args).items())
    console.print(
        Panel(
            cfg_text,
            title=f"[bold magenta]OpenTIGER · {modelname.upper()}[/bold magenta]",
            expand=False,
        )
    )

    device = get_device()
    console.print(f"[cyan]Using device: {device}[/cyan]")
    set_seed(seed)
    run_name = f"{modelname}_{quant_mode}_km{int(use_kmeans_init)}"

    wandb.init(
        project=wandb_project,
        name=run_name,
        config=vars(args),
        mode="disabled" if no_wandb else "online",
    )

    emb = np.load(Path(data_dir) / "item_text_emb.npy")[1:]  # [12101, 768]
    emb_tensor = torch.from_numpy(emb).float()  # [12101, 768]
    console.print(
        f"[cyan]Loaded item_text_emb: {tuple(emb_tensor.shape)} (PAD row 0 excluded)[/cyan]"
    )

    model = RQVAE(
        num_embed=num_embed,
        embed_dim=embed_dim,
        num_quantizers=num_quantizers,
        beta=beta,
        dropout=dropout,
        quant_mode=quant_mode,
        ema_decay=ema_decay,
        ema_eps=ema_eps,
        ema_dead_threshold=ema_dead_threshold,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_iters=sinkhorn_iters,
    )
    if use_kmeans_init:
        console.print(
            "[cyan]Initializing codebooks with sequential residual K-Means...[/cyan]"
        )
        model.init_codebooks_with_kmeans(emb_tensor)
        console.print("[green]K-Means codebook initialization completed.[/green]")

    dataset = TensorDataset(emb_tensor)
    train_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    train(
        model,
        modelname=modelname,
        lr=lr,
        weight_decay=weight_decay,
        ckpt_path=ckpt_path,
        epochs=epochs,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=device,
        num_embed=num_embed,
        results_dir=results_dir,
        run_name=run_name,
        config=vars(args),
    )


if __name__ == "__main__":
    main()
