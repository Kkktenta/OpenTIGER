import torch
from torch.utils.data import DataLoader

from data.dataset import SeqEvalDataset, SeqTrainDataset, left_pad


def test_left_pad():
    """测试左填充、等长保留以及超长截断（保留最近 max_len 个）"""
    assert left_pad([10, 20], max_len=5) == [0, 0, 0, 10, 20]
    assert left_pad([1, 2, 3, 4, 5], max_len=5) == [1, 2, 3, 4, 5]
    assert left_pad([1, 2, 3, 4, 5, 6, 7], max_len=5) == [3, 4, 5, 6, 7]


def test_seq_train_dataset():
    """测试全位置错位监督以及过滤长度 < 2 的序列"""
    train_sequences = {
        1: [10, 20, 30, 40],            # 长度 4 -> 有效错位 3 步
        2: [1, 2, 3, 4, 5, 6, 7],       # 长度 7 > max_len+1(6) -> 截断最近 6 个 [2,3,4,5,6,7]
        3: [99],                        # 长度 < 2 -> 应被过滤掉
    }
    ds = SeqTrainDataset(train_sequences, max_len=5)
    assert len(ds) == 2

    # 样本 0: [10, 20, 30, 40] -> input=[0,0,10,20,30], target=[0,0,20,30,40]
    inp0, tgt0 = ds[0]
    assert inp0.shape == (5,) and tgt0.shape == (5,)
    assert inp0.dtype == torch.long and tgt0.dtype == torch.long
    assert inp0.tolist() == [0, 0, 10, 20, 30]
    assert tgt0.tolist() == [0, 0, 20, 30, 40]

    # 样本 1: 截断为 [2,3,4,5,6,7] -> input=[2,3,4,5,6], target=[3,4,5,6,7]
    inp1, tgt1 = ds[1]
    assert inp1.tolist() == [2, 3, 4, 5, 6]
    assert tgt1.tolist() == [3, 4, 5, 6, 7]


def test_seq_eval_dataset_val_and_test():
    """测试 Leave-One-Out 验证集与测试集的历史拼接与目标对齐"""
    train_sequences = {
        1: [10, 20, 30],
        2: [1, 2, 3, 4, 5],
    }
    val_targets = {1: 40, 2: 6}
    test_targets = {1: 50, 2: 7}

    # --- Val 模式：历史不含 val_target，目标为 val_target ---
    val_ds = SeqEvalDataset(
        train_sequences, val_targets, test_targets, mode="val", max_len=5
    )
    assert len(val_ds) == 2

    inp_u1, tgt_u1 = val_ds[0]
    assert inp_u1.tolist() == [0, 0, 10, 20, 30]
    assert tgt_u1.item() == 40

    inp_u2, tgt_u2 = val_ds[1]
    assert inp_u2.tolist() == [1, 2, 3, 4, 5]
    assert tgt_u2.item() == 6

    # --- Test 模式：历史末尾拼上 val_target（超长自动左截断），目标为 test_target ---
    test_ds = SeqEvalDataset(
        train_sequences, val_targets, test_targets, mode="test", max_len=5
    )
    inp_u1_t, tgt_u1_t = test_ds[0]
    assert inp_u1_t.tolist() == [0, 10, 20, 30, 40]
    assert tgt_u1_t.item() == 50

    inp_u2_t, tgt_u2_t = test_ds[1]
    assert inp_u2_t.tolist() == [2, 3, 4, 5, 6]  # 拼上 6 后长度 6 -> 保留最近 5 个
    assert tgt_u2_t.item() == 7


def test_dataloader_batching():
    """测试与 PyTorch DataLoader 联调时的 Batch 张量形状"""
    train_sequences = {1: [10, 20, 30], 2: [40, 50, 60, 70]}
    val_targets = {1: 80, 2: 90}
    test_targets = {1: 100, 2: 110}

    train_loader = DataLoader(
        SeqTrainDataset(train_sequences, max_len=5), batch_size=2, shuffle=False
    )
    train_inps, train_tgts = next(iter(train_loader))
    assert train_inps.shape == (2, 5)
    assert train_tgts.shape == (2, 5)

    eval_loader = DataLoader(
        SeqEvalDataset(train_sequences, val_targets, test_targets, mode="test", max_len=5),
        batch_size=2,
        shuffle=False,
    )
    eval_inps, eval_tgts = next(iter(eval_loader))
    assert eval_inps.shape == (2, 5)
    assert eval_tgts.shape == (2,)
