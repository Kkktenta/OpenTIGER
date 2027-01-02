"""Stage 2 传统 ID Baseline（GRU4Rec / SASRec）通用训练与全库评测入口。

支持：
- 固定随机种子与自动设备选择（CUDA / Apple Silicon MPS / CPU）
- AdamW 优化器 + 梯度裁剪 + 基于验证集 All NDCG@10 的 Early Stopping 与最优权重保存
- 训练结束后加载最优权重，在测试集上输出全量（all）及冷/热分桶（cold/warm）Full-Ranking 指标

Usage:
    uv run python -m train.train_baseline --config configs/gru4rec.yaml
    uv run python -m train.train_baseline --config configs/sasrec.yaml --dropout 0.5
"""

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from data.dataset import SeqEvalDataset, SeqTrainDataset
from models.gru4rec import GRU4Rec
from models.sasrec import SASRec
from train.evaluator import evaluate_topk, scores_to_topk

console = Console()


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config"
    )
    config_args, _ = config_parser.parse_known_args()

    parser = argparse.ArgumentParser(
        parents=[config_parser], description="Train and evaluate a baseline model."
    )
    parser.add_argument("--modelname", type=str, help="Model name")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Early stopping patience"
    )
    parser.add_argument(
        "--ckpt_path", type=str, default="./checkpoints", help="Checkpoint path"
    )
    parser.add_argument(
        "--filter_history",
        action="store_true",
        help="Filter history during evaluation",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/processed/beauty",
        help="Path to the data directory",
    )
    parser.add_argument(
        "--max_len",
        type=int,
        default=20,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for training and evaluation",
    )
    parser.add_argument(
        "--d_model", type=int, default=64, help="Item embedding and hidden dimension"
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument(
        "--num_layers", type=int, default=1, help="Number of GRU / Transformer layers"
    )
    parser.add_argument(
        "--n_heads",
        type=int,
        default=4,
        help="Number of attention heads (SASRec only)",
    )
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

    if config_args.config is not None:
        with open(config_args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        parser.set_defaults(**config)

    args = parser.parse_args()
    assert args.modelname is not None, (
        "请通过 --config 或 --modelname 指定模型（gru4rec / sasrec）"
    )
    return args


def set_seed(seed=42):
    """固定 Python / NumPy / PyTorch 随机种子以保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """按优先级自动选择计算设备：CUDA（Kaggle T4）> MPS（Apple Silicon）> CPU。"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def evaluate_model(model, dataloader, item_freq, device, filter_history=False):
    """在验证集或测试集上执行全库排序评测（Full-Ranking）。

    Args:
        model: 实现 predict_full(input_ids) 的推荐模型
        dataloader: SeqEvalDataset 对应的 DataLoader
        item_freq: 训练集商品频次字典（用于冷启动分桶）
        device: 推理设备
        filter_history: 是否在 Top-K 排序时屏蔽用户历史已交互商品（默认 False，对齐 TIGER 论文）

    Returns:
        dict[str, dict[str, float]]: all / cold / warm 三个桶的 Recall@5/10 与 NDCG@5/10
    """
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        model.to(device)
        model.eval()
        for input_ids, target_ids in dataloader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            scores = model.predict_full(input_ids)  # [Batch_size, num_items + 1]
            topk = scores_to_topk(
                scores, max_k=10, histories=input_ids, filter_history=filter_history
            )
            all_preds.append(topk.cpu())
            all_targets.append(target_ids.cpu())

    return evaluate_topk(
        torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0), item_freq
    )


def train(
    model,
    lr,
    weight_decay,
    ckpt_path,
    epochs,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    device,
    item_freq,
    patience,
    results_dir,
    run_name,
    config,
    filter_history=False,
):
    """执行完整训练循环、验证集早停（Early Stopping）与最终测试集评测。"""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_path / f"{run_name}_best.pt"

    best_ndcg10 = -1.0
    bad_epochs = 0

    for epoch in tqdm(range(epochs), desc=f"Training {run_name}"):
        model.train()
        total_loss = 0.0

        for input_ids, target_ids in train_dataloader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            optimizer.zero_grad()
            loss = model.compute_loss(input_ids, target_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dataloader)

        val_metrics = evaluate_model(
            model, val_dataloader, item_freq, device, filter_history=filter_history
        )
        val_all = val_metrics["all"]
        val_recall10 = val_all["Recall@10"]
        val_ndcg10 = val_all["NDCG@10"]

        wandb.log(
            {
                "epoch": epoch + 1,
                "train/loss": avg_loss,
                "val/Recall@5": val_all["Recall@5"],
                "val/Recall@10": val_all["Recall@10"],
                "val/NDCG@5": val_all["NDCG@5"],
                "val/NDCG@10": val_all["NDCG@10"],
                "val/cold_Recall@10": val_metrics["cold"]["Recall@10"],
                "val/cold_NDCG@10": val_metrics["cold"]["NDCG@10"],
            }
        )
        console.print(
            f"Epoch {epoch + 1:03d}/{epochs} | Loss: {avg_loss:.4f} | "
            f"Val R@5: {val_all['Recall@5']:.4f} R@10: {val_recall10:.4f} "
            f"N@5: {val_all['NDCG@5']:.4f} N@10: {val_ndcg10:.4f}"
        )

        if val_ndcg10 > best_ndcg10:
            best_ndcg10 = val_ndcg10
            bad_epochs = 0
            torch.save(model.state_dict(), best_ckpt)
            console.print(
                f"  [bold green]★ New best Val NDCG@10: {best_ndcg10:.4f} (saved to {best_ckpt})[/bold green]"
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                console.print(
                    f"[bold yellow]Early stopping triggered at epoch {epoch + 1} (patience={patience}).[/bold yellow]"
                )
                break

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate_model(
        model, test_dataloader, item_freq, device, filter_history=filter_history
    )

    table = Table(
        title=f"Final Test Results ({run_name})",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Bucket", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("Recall@5", justify="right")
    table.add_column("Recall@10", justify="right")
    table.add_column("NDCG@5", justify="right")
    table.add_column("NDCG@10", justify="right", style="bold green")

    for bucket in ("all", "cold", "warm"):
        m = test_metrics[bucket]
        table.add_row(
            bucket,
            f"{int(m['count']):,}",
            f"{m['Recall@5']:.4f}",
            f"{m['Recall@10']:.4f}",
            f"{m['NDCG@5']:.4f}",
            f"{m['NDCG@10']:.4f}",
        )
    console.print(table)

    test_log = {
        f"test/{bucket}_{metric_name}": test_metrics[bucket][metric_name]
        for bucket in ("all", "cold", "warm")
        for metric_name in ("Recall@5", "Recall@10", "NDCG@5", "NDCG@10")
    }
    wandb.log(test_log)
    wandb.summary.update(test_log)

    results_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"{run_name}_metrics.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "best_val_ndcg10": best_ndcg10,
                "test_metrics": test_metrics,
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
    patience = args.patience
    ckpt_path = Path(args.ckpt_path)
    filter_history = args.filter_history
    data_dir = args.data_dir
    max_len = args.max_len
    batch_size = args.batch_size
    d_model = args.d_model
    dropout = args.dropout
    num_layers = args.num_layers
    n_heads = args.n_heads
    seed = args.seed
    results_dir = Path(args.results_dir)
    wandb_project = args.wandb_project
    no_wandb = args.no_wandb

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
    run_name = f"{modelname}_d{d_model}_L{num_layers}_h{n_heads}_dp{dropout}"

    wandb.init(
        project=wandb_project,
        name=run_name,
        config=vars(args),
        mode="disabled" if no_wandb else "online",
    )

    with open(f"{data_dir}/item_freq.json", "r") as f:
        item_freq = json.load(f)
        num_items = len(item_freq)

    with open(f"{data_dir}/interactions.pkl", "rb") as f:
        interactions = pickle.load(f)

    if modelname == "gru4rec":
        model = GRU4Rec(
            num_items=num_items,
            d_model=d_model,
            dropout=dropout,
            num_layers=num_layers,
        )
    elif modelname == "sasrec":
        model = SASRec(
            num_item=num_items,
            d_model=d_model,
            max_len=max_len,
            n_heads=n_heads,
            dropout=dropout,
            num_layers=num_layers,
        )
    else:
        raise ValueError(f"Unknown model: {modelname}")

    train_dataset = SeqTrainDataset(interactions["train"], max_len=args.max_len)
    val_dataset = SeqEvalDataset(
        interactions["train"],
        interactions["val"],
        interactions["test"],
        mode="val",
        max_len=max_len,
    )
    test_dataset = SeqEvalDataset(
        interactions["train"],
        interactions["val"],
        interactions["test"],
        mode="test",
        max_len=max_len,
    )

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    train(
        model,
        lr=lr,
        weight_decay=weight_decay,
        ckpt_path=ckpt_path,
        epochs=epochs,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        device=device,
        item_freq=item_freq,
        patience=patience,
        results_dir=results_dir,
        run_name=run_name,
        config=vars(args),
        filter_history=filter_history,
    )


if __name__ == "__main__":
    main()
