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
