from typing import Any

import torch
from torch.utils.data import Dataset


def left_pad(seq, max_len, pad_id=0):
    if len(seq) >= max_len:
        return seq[-max_len:]
    else:
        return [pad_id] * (max_len - len(seq)) + seq


class SeqTrainDataset(Dataset):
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
