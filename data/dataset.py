"""通用序列推荐数据集定义（Stage 2 Baseline 共用）。

统一采用「左填充（Left-Padding，PAD=0）」策略：
- 任意长度序列的最后一个有效商品永远对齐在下标 -1；
- 训练时采用全位置错位监督（All-Position Next-Item Supervision）；
- 验证/测试时严格遵循 Leave-One-Out 历史拼接规则。
"""

from typing import Any

import torch
from torch.utils.data import Dataset


def left_pad(seq: list[int], max_len: int, pad_id: int = 0) -> list[int]:
    """对商品 ID 序列执行左填充或左侧截断，保证输出长度严格等于 max_len。

    - 若长度 >= max_len：保留最近的 max_len 个商品（seq[-max_len:]）
    - 若长度 < max_len：在左侧补 pad_id，使最后一个有效商品固定在下标 -1
    """
    if len(seq) >= max_len:
        return seq[-max_len:]
    else:
        return [pad_id] * (max_len - len(seq)) + seq


class SeqTrainDataset(Dataset):
    """序列推荐训练数据集（全位置错位 Next-Item 监督）。

    对用户训练序列 seq（截断最近 max_len + 1 个商品）：
    - input_ids  = left_pad(seq[:-1], max_len)
    - target_ids = left_pad(seq[1:],  max_len)
    训练时配合 CrossEntropyLoss(ignore_index=0) 自动跳过 PAD 位置。
    """
    def __init__(
        self, train_sequences: dict[int, list[int]], max_len: int = 20
    ) -> None:
        super().__init__()
        self.sequences = [seq for seq in train_sequences.values() if len(seq) >= 2]
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index) -> Any:
        seq = self.sequences[index][-(self.max_len + 1) :]
        input_ids = torch.tensor(left_pad(seq[:-1], self.max_len), dtype=torch.long)
        target_ids = torch.tensor(left_pad(seq[1:], self.max_len), dtype=torch.long)
        return input_ids, target_ids


class SeqEvalDataset(Dataset):
    """Leave-One-Out 验证 / 测试数据集。

    - mode == "val" : 输入 train[uid]，预测目标 val[uid]
    - mode == "test": 输入 train[uid] + [val[uid]]，预测目标 test[uid]
    """
    def __init__(
        self,
        train_sequences: dict[int, list[int]],
        val_targets: dict[int, int],
        test_targets: dict[int, int] | None = None,
        mode: str = "val",
        max_len: int = 20,
    ) -> None:
        assert mode in ["val", "test"], (
            f"mode must be one of ['val','test'], but got {mode}"
        )
        if mode == "test":
            assert test_targets is not None, (
                "test targets must be provided when mode is 'test'"
            )

        self.user_ids = sorted(list(train_sequences.keys()))
        self.val_targets = val_targets
        self.test_targets = test_targets
        self.train_sequences = train_sequences
        self.max_len = max_len
        self.mode = mode
        super().__init__()

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, index) -> Any:
        uid = self.user_ids[index]
        if self.mode == "val":
            hist = self.train_sequences[uid]
            target_ids = self.val_targets[uid]
        else:
            hist = self.train_sequences[uid] + [self.val_targets[uid]]
            target_ids = self.test_targets[uid]

        input_ids = left_pad(hist, self.max_len)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            target_ids, dtype=torch.long
        )
