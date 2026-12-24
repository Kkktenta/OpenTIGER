import math

import pytest
import torch

from train.evaluator import evaluate_topk, scores_to_topk


def test_scores_to_topk():
    """测试屏蔽 PAD(0) 以及 filter_history 开关"""
    fake_scores = torch.tensor([[999.0, 1.0, 5.0, 3.0, 500.0, 2.0]])
    fake_hist = torch.tensor([[0, 4]])

    # 不过滤历史：0号PAD被屏蔽，4号排第1
    top_no_filter = scores_to_topk(
        fake_scores, max_k=3, histories=fake_hist, filter_history=False
    )
    assert top_no_filter[0].tolist() == [4, 2, 3]

    # 过滤历史：0号PAD和4号历史商品都被屏蔽
    top_filtered = scores_to_topk(
        fake_scores, max_k=3, histories=fake_hist, filter_history=True
    )
    assert top_filtered[0].tolist() == [2, 3, 5]


def test_evaluate_topk():
    """测试 Recall@K / NDCG@K 以及 all/cold/warm 分桶计算"""
    pred_items = torch.tensor(
        [
            [3, 1, 2, 4, 5, 6, 7, 8, 9, 10],  # rank 1 (cold)
            [1, 2, 3, 4, 15, 6, 7, 8, 9, 10],  # rank 5 (warm)
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # miss   (cold)
        ]
    )
    targets = torch.tensor([3, 15, 19])
    item_freq = {"3": 2, "15": 20, "19": 0}

    metrics = evaluate_topk(
        pred_items, targets, item_freq, ks=(5, 10), cold_threshold=5
    )
    ndcg_rank5 = 1.0 / math.log2(6)

    assert metrics["all"]["count"] == 3
    assert metrics["all"]["Recall@5"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["all"]["NDCG@5"] == pytest.approx((1.0 + ndcg_rank5) / 3, abs=1e-6)

    assert metrics["cold"]["count"] == 2
    assert metrics["cold"]["Recall@5"] == pytest.approx(0.5, abs=1e-6)
    assert metrics["cold"]["NDCG@10"] == pytest.approx(0.5, abs=1e-6)

    assert metrics["warm"]["count"] == 1
    assert metrics["warm"]["Recall@5"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["warm"]["NDCG@5"] == pytest.approx(ndcg_rank5, abs=1e-6)
