"""SASRec 序列推荐模型实现（Stage 2 强 Baseline）。"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation (Kang & McAuley, ICDM 2018).

    采用 Pre-LN Causal Transformer 对左填充的用户交互序列建模，
    并通过权重共享（Weight Tying）实现全库商品打分与 Full-Softmax 训练。
    """

    def __init__(
        self,
        num_item: int,
        d_model: int,
        max_len: int,
        n_heads: int = 2,
        dropout: float = 0.2,
        num_layers: int = 4,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """初始化 SASRec 模型。

        Args:
            num_item (int): 全库有效商品数量（ID 范围 1..num_item，0 留给 PAD）
            d_model (int): 商品向量与 Transformer 隐藏层维度
            max_len (int): 最大输入序列长度（用于可学习位置编码）
            n_heads (int): 多头自注意力头数（需整除 d_model）
            dropout (float): Embedding 与 Transformer 内部 Dropout 比例
            num_layers (int): 堆叠的 Causal Transformer 层数
        """
        super().__init__(*args, **kwargs)
        self.item_embedding = nn.Embedding(num_item + 1, d_model, padding_idx=0)
        self.item_embedding.weight.data.normal_(mean=0.0, std=0.02)
        self.item_embedding.weight.data[0].zero_()
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.pos_embedding.weight.data.normal_(mean=0.0, std=0.02)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.n_heads = n_heads

        # Causal Transformer Encoder（无 Cross-Attention，通过上三角 mask 实现单向因果建模）
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=num_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor) -> Tensor:
        """前向传播，返回每个时间步的因果上下文隐藏表示。

        Args:
            input_ids (torch.Tensor): 左填充后的用户历史商品序列 [Batch_size, Length]

        Returns:
            Tensor: 每个时间步的隐藏状态表示 [Batch_size, Length, d_model]（PAD 位置已清零）
        """
        x = self.item_embedding(input_ids) + self.pos_embedding(
            torch.arange(input_ids.size(1), device=input_ids.device)
        ).unsqueeze(0)
        x = self.emb_norm(x)
        x = self.emb_dropout(x)

        B, L, D = x.shape
        device = input_ids.device
        # 1. 因果 mask: [L, L]，True 表示屏蔽未来 (j > i)
        casual_mask = torch.triu(
            torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1
        )

        # 2. Padding mask: [B, L]，True 表示该位置是 PAD(0)
        pad_mask = input_ids == 0

        # 3. 合并成 [B, L, L]：既屏蔽未来，又屏蔽所有 PAD 列
        attn_mask = casual_mask.unsqueeze(0) | pad_mask.unsqueeze(1)

        # 4. 关键防 NaN：把主对角线强制置 False（让 PAD 位置至少能看自己，避免整行全 True 出 NaN；
        #    而所有有效商品位置依然 100% 看不见任何 PAD 列和任何未来位置！）
        diag = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
        attn_mask = attn_mask & ~diag

        attn_mask = attn_mask.repeat_interleave(self.n_heads, dim=0)

        hidden = self.encoder(x, mask=attn_mask)
        hidden = self.final_norm(hidden)
        # [B, L, D] * [B, L, 1] -> [B, L, D]，将 PAD 位置的输出清零
        hidden = hidden * (~pad_mask).unsqueeze(-1)
        return hidden

    def predict_full(self, input_ids) -> Tensor:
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
        hidden = self.forward(input_ids)
        logits = (
            hidden @ self.item_embedding.weight.T
        )  # [Batch_size,Length,d_model]@[d_model,num_items+1] -> [Batch_size,Length,num_items+1]
        logits[:, :, 0] = -1e9
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), ignore_index=0
        )
        return loss
