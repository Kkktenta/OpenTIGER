"""统一全库排序评测模块（Full-Ranking Evaluator）。

本模块贯穿 Stage 2（GRU4Rec / SASRec）、Stage 4（TIGER）与 Stage 5（DPO）：
- `scores_to_topk`: 将打分式模型的全库打分矩阵 [B, N_items+1] 转为 Top-K 预测 ID；
- `evaluate_topk`:  直接基于 Top-K 预测 ID 计算全局（all）及冷/热分桶（cold/warm）的 Recall@K 与 NDCG@K。
"""

import math

import torch
from torch import Tensor


def scores_to_topk(
    scores: torch.Tensor,
    max_k: int = 10,
    histories: Tensor | None = None,
    filter_history: bool = False,
) -> Tensor:
    """专门给打分式模型将[B,N_items+1]转换成[B,max_k]

    Args:
        scores (torch.Tensor): 原始分数[B,N_items+1]
        max_k (int, optional): 最多多少个商品. Defaults to 10.
        histories (Tensor | None, optional): 用户购买的商品序列. Defaults to None.
        filter_history (bool, optional): 是否允许用户对商品进行复购 TIGER原论文允许复购. Defaults to False.

    Returns:
        Tensor: 模型给出的topk个最高可能性购买的商品indices
    """
    scores = scores.clone()
    scores[:, 0] = -float("inf")
    if filter_history and histories is not None:
        for i, hist in enumerate(histories):
            scores[i, hist] = -float("inf")
    return torch.topk(scores, k=max_k, dim=1).indices


def evaluate_topk(
    pred_items: torch.Tensor,
    target_items: torch.Tensor,
    item_freq: dict[str, int],
    ks: tuple[int, ...] = (5, 10),
    cold_threshold: int = 5,
):
    """基于 Top-K 预测商品列表计算 Leave-One-Out 评测指标（支持冷启动 / 长尾分桶）。

    在单目标 Leave-One-Out 场景下：
    - Recall@K = 1 if target in pred[:K] else 0
    - NDCG@K   = 1 / log2(rank + 1) if 1 <= rank <= K else 0（rank 为 1-based 排名）

    Args:
        pred_items: 排好序的 Top-K 预测商品 ID，形状 [N_users, max_k]
        target_items: 每个用户的唯一真实目标商品 ID，形状 [N_users]
        item_freq: 仅基于训练集统计的商品频次字典 {str(item_id): count}
        ks: 评测截断位置元组，默认 (5, 10)
        cold_threshold: 低频 / 冷启动分桶阈值，默认 freq <= 5 归入 cold 桶

    Returns:
        dict[str, dict[str, float]]: 包含 "all" / "cold" / "warm" 三个桶的 count、Recall@K、NDCG@K
    """
    preds = pred_items.tolist()
    targets = target_items.tolist()

    assert len(preds) == len(targets), (
        "pred items and targets must have the same length"
    )

    stats: dict[str, dict[str, float]] = {}
    for bucket in ("all", "cold", "warm"):
        stats[bucket] = {"count": 0}
        for k in ks:
            stats[bucket][f"Recall@{k}"] = 0.0
            stats[bucket][f"NDCG@{k}"] = 0.0

    for pred, target in zip(preds, targets):
        freq = item_freq.get(str(target), 0)
        user_buckets = ["all", "cold" if freq <= cold_threshold else "warm"]

        rank = pred.index(target) + 1 if target in pred else None

        for bucket in user_buckets:
            stats[bucket]["count"] += 1
            if rank is not None:
                for k in ks:
                    if rank <= k:
                        stats[bucket][f"Recall@{k}"] += 1
                        stats[bucket][f"NDCG@{k}"] += 1 / math.log2(rank + 1)

    for bucket, metric in stats.items():
        count = metric["count"]
        if count > 0:
            for k in ks:
                metric[f"Recall@{k}"] /= count
                metric[f"NDCG@{k}"] /= count

    return stats
