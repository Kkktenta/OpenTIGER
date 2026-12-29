import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SeqEvalDataset, SeqTrainDataset
from models.gru4rec import GRU4Rec
from train.evaluator import evaluate_topk, scores_to_topk


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def evaluate_model(model, dataloader, item_freq, device, filter_history=False):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        model.to(device)
        model.eval()
        for input_ids, target_ids in tqdm(dataloader, desc="Evaluating"):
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
    modelname,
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
    filter_history=False,
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_path / f"{modelname}_best.pt"

    best_ndcg10 = -1.0
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for input_ids, target_ids in tqdm(
            train_dataloader, desc=f" Training Epoch {epoch + 1}/{epochs}"
        ):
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

        print(
            f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | "
            f"Val R@5: {val_all['Recall@5']:.4f} R@10: {val_recall10:.4f} "
            f"N@5: {val_all['NDCG@5']:.4f} N@10: {val_ndcg10:.4f}"
        )

        if val_ndcg10 > best_ndcg10:
            best_ndcg10 = val_ndcg10
            bad_epochs = 0
            torch.save(model.state_dict(), best_ckpt)
            print(
                f"  -> New best Val NDCG@10: {best_ndcg10:.4f} (saved to {best_ckpt})"
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} (patience={patience})."
                )
                break

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate_model(
        model, test_dataloader, item_freq, device, filter_history=filter_history
    )

    print("\n" + "=" * 65)
    print(f"Final Test Results ({modelname})")
    print("=" * 65)
    for bucket in ("all", "cold", "warm"):
        m = test_metrics[bucket]
        print(
            f"[{bucket:<4}] (n={int(m['count']):>5}) | "
            f"R@5: {m['Recall@5']:.4f} | R@10: {m['Recall@10']:.4f} | "
            f"N@5: {m['NDCG@5']:.4f} | N@10: {m['NDCG@10']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a baselinemodel.")
    parser.add_argument("--modelname", type=str, required=True, help="Model name")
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
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num_layers", type=int, default=1)
    args = parser.parse_args()

    device = get_device()
    set_seed(42)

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

    with open(f"{data_dir}/item_freq.json", "r") as f:
        item_freq = json.load(f)
        num_items = len(item_freq)

    with open(f"{data_dir}/interactions.pkl", "rb") as f:
        interactions = pickle.load(f)

    if modelname == "gru4rec":
        model = GRU4Rec(
            num_items=num_items,
            d_model=args.d_model,
            dropout=args.dropout,
            num_layers=args.num_layers,
        )
    elif modelname == "sasrec":
        # 明天 Day 6 写完 models/sasrec.py 后，在这里接入即可
        raise NotImplementedError("SASRec will be implemented in Day 6")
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
        modelname=modelname,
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
        filter_history=filter_history,
    )


if __name__ == "__main__":
    main()
