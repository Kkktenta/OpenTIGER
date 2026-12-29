from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GRU4Rec(nn.Module):
    def __init__(
        self,
        num_items: int,
        d_model,
        dropout: float = 0.2,
        num_layers: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.item_embedding.weight.data.normal_(mean=0.0, std=0.02)
        self.item_embedding.weight.data[0].zero_()
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            d_model,
            d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        """返回每个时间步的隐藏状态hidden_state

        Args:
            input_ids (Tensor): [Batch_size,Length]

        Returns:
            Tensor: hidden_state[Batch_size,Length,d_model]
        """
        x = self.item_embedding(input_ids)
        x = self.embedding_dropout(x)
        hidden_state, _ = self.gru(x)
        return hidden_state

    def predict_full(self, input_ids) -> Tensor:
        hidden = self.forward(input_ids)
        user_emb = hidden[
            :, -1, :
        ]  # [Batch_size,d_model]取最后一个时间步的隐藏状态作为用户表示 由于我们使用了左padding 因此在这里取最后一个时间步的隐藏状态是合理的
        scores = torch.matmul(
            user_emb, self.item_embedding.weight.T
        )  # [Batch_size,d_model] @ [d_model,num_items+1] ->[Batch_size,num_items+1]
        return scores

    def compute_loss(self, input_ids: Tensor, target_ids: Tensor) -> Tensor:
        """训练时使用计算最终输出的交叉熵损失

        Args:
            input_ids (Tensor): 输入的物品ID [Batch_size,Length]
            target_ids (Tensor): 目标物品ID [Batch_size,Length]

        Returns:
            Tensor: 对于每一个batch和时间步的交叉熵损失 ]
        """
        hidden = self.forward(input_ids)  # [Batch_size,Length,d_model]
        logits = (
            hidden @ self.item_embedding.weight.T
        )  # [Batch_size,Length,d_model]@[d_model,num_items+1] -> [Batch_size,Length,num_items+1]
        logits[:, :, 0] = -1e9
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), ignore_index=0
        )
        return loss
