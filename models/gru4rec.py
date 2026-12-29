"""GRU4Rec 序列推荐模型实现（Stage 2 Baseline）。"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GRU4Rec(nn.Module):
    """Session-based Recommendation with GRU (Hidasi et al., ICLR 2016).

    采用多层 GRU 对左填充的用户交互序列建模，
    并通过权重共享（Weight Tying）实现全库商品打分与 Full-Softmax 训练。
    """

    def __init__(
        self,
        num_items: int,
        d_model: int,
        dropout: float = 0.2,
        num_layers: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """初始化 GRU4Rec 模型。

        Args:
            num_items (int): 全库有效商品数量（ID 范围 1..num_items，0 留给 PAD）
            d_model (int): 商品向量与 GRU 隐藏层维度
            dropout (float, optional): Embedding 与多层 GRU 间 Dropout 比例. Defaults to 0.2.
            num_layers (int, optional): 堆叠的 GRU 层数. Defaults to 1.
        """
        super().__init__(*args, **kwargs)
        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.item_embedding.weight.data.normal_(mean=0.0, std=0.02)
        self.item_embedding.weight.data[0].zero_()
        self.embedding_dropout = nn.Dropout(dropout)
        # GRU天生有界 自带sigmoid和tanh限幅GRU内部每一步 无论跑多少步都不会数值爆炸
        self.gru = nn.GRU(
            d_model,
            d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        """前向传播，返回每个时间步的因果上下文隐藏表示。

        Args:
            input_ids (torch.Tensor): 左填充后的用户历史商品序列 [Batch_size, Length]

        Returns:
            Tensor: 每个时间步的隐藏状态表示 [Batch_size, Length, d_model]（PAD 位置已清零）
        """
        x = self.item_embedding(input_ids)
        x = self.embedding_dropout(x)
        hidden, _ = self.gru(x)
        return hidden

    def predict_full(self, input_ids: Tensor) -> Tensor:
        """验证/测试时计算用户对全库商品的预测打分（Full-Ranking）

        Args:
            input_ids (Tensor): 左填充后的用户历史交互序列 [Batch_size, Length]

        Returns:
            Tensor: 全库候选商品打分矩阵 [Batch_size, num_items + 1]
        """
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
            Tensor: 所有有效时间步的平均全库交叉熵损失（0 维标量）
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
