from typing import Any

import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        num_embed: int,
        embed_dim: int,
        beta: float,
        quant_mode: str,
        ema_decay: float,
        ema_eps: float,
        ema_dead_threshold: float,
        sinkhorn_eps: float,
        sinkhorn_iters: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.num_embed = num_embed
        self.embed_dim = embed_dim
        self.beta = beta
        self.codebook = nn.Embedding(num_embed, embed_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_embed, 1.0 / num_embed)

        self.quant_mode = quant_mode
        self.ema_decay = ema_decay
        self.ema_eps = ema_eps
        self.ema_dead_threshold = ema_dead_threshold
        # register_buffer：随 model.to(device) 移动、随 state_dict 保存，但不参与梯度下降！
        self.register_buffer("ema_cluster_size", torch.ones(num_embed))
        self.register_buffer("ema_embed_sum", self.codebook.weight.data.clone())
        if self.quant_mode == "ema":
            self.codebook.weight.requires_grad_(False)  # EMA模式下关闭codebook梯度

        self.sinkhorn_eps = sinkhorn_eps
        self.sinkhorn_iters = sinkhorn_iters

    @torch.no_grad()
    def init_codebook_with_kmeans(self, r: torch.Tensor) -> None:
        kmeans = KMeans(n_clusters=self.num_embed, random_state=42, n_init="auto")
        # K-Means 只负责“把点分堆再求每堆的中心”，永远不会改变向量的维度！
        # 这里传入的r是[12101,32],所以K-Means会把12101个32维向量分成256堆，
        # 然后求每堆的中心点，得到256个32维向量作为码本！
        kmeans.fit(r.detach().cpu().numpy())
        centers = torch.from_numpy(kmeans.cluster_centers_).to(r.device)
        self.codebook.weight.data.copy_(centers)

        self.ema_cluster_size.fill_(1.0)
        self.ema_embed_sum.copy_(centers)

    @torch.no_grad()
    def _ema_update(self, r, indices):
        indices_onehot = F.one_hot(indices, self.num_embed).to(r.dtype)  # [B,K]
        ema_cluster_size = indices_onehot.sum(0)  # [K]
        ema_embed_sum = torch.einsum("b n,b d->n d", indices_onehot, r)  # [K,D]

        self.ema_cluster_size.mul_(self.ema_decay).add_(
            ema_cluster_size, alpha=1.0 - self.ema_decay
        )
        self.ema_embed_sum.mul_(self.ema_decay).add_(
            ema_embed_sum, alpha=1.0 - self.ema_decay
        )

        dead_indices = self.ema_cluster_size < self.ema_dead_threshold  # [B,K]
        if dead_indices.any():
            self.ema_cluster_size[dead_indices] = 1.0

            n_dead = int(dead_indices.sum().item())
            rand_idx = torch.randint(0, r.size(0), (n_dead,), device=r.device)
            reset_vec = r[rand_idx].detach() + 1e-4 * torch.randn(
                n_dead, self.embed_dim, device=r.device, dtype=r.dtype
            )
            self.ema_embed_sum[dead_indices] = reset_vec

        # 做Laplace smoothing，避免出现除零的情况
        # 万一以后做消融实验把 dead_threshold 设为 0.0（想关掉死码复活、单独测纯 EMA 效果），
        # 如果没有 Laplace 平滑，一旦有码字衰减成 0，就会直接 0 / 0 = NaN 炸训练；
        n = self.ema_cluster_size.sum()
        smoothed_size = (
            (self.ema_cluster_size + self.ema_eps)
            / (n + self.num_embed * self.ema_eps)
            * n
        )
        self.codebook.weight.data.copy_(
            self.ema_embed_sum / smoothed_size.unsqueeze(-1)
        )

    @torch.no_grad()
    def _sinkhorn_assign(self, distance: torch.Tensor) -> torch.Tensor:
        """使用 Sinkhorn-Knopp 迭代在当前 Batch 上做均衡码字分配，防止码本坍塌。

        Note:
            仅在训练阶段 (self.training=True) 使用，推理阶段必须退回 argmin，原因有三：
            1. 单样本失效：当 B=1 时列归一化会使整行全变为 1.0，距离信息归零，永远返回 0 号码字。
            2. Batch 耦合：列归一化依赖同批次的其他样本，同一商品在不同 Batch 中会拿到不同 ID，
               破坏推理所需的单样本确定性。
            3. 目标不同（类似 Dropout）：训练期用 Sinkhorn 迫使码本均匀铺满语义空间；推理期码本
               已冻结，直接用 argmin 匹配最近码字即可。

        Args:
            distance: 样本到各码字的平方欧氏距离矩阵，形状为 [B, K]。

        Returns:
            每个样本分配到的码字索引，形状为 [B]。
        """
        d = distance.detach()  # [B, K]
        # 统一缩放到 [0, 1]，使同一组 sinkhorn_eps 适配不同尺度的残差层
        d = d / (d.max() + 1e-8)
        scores = -d / self.sinkhorn_eps
        # 逐行减去最大值，防止小 eps 或 fp16 下 exp 下溢成全 0
        scores = scores - scores.max(dim=-1, keepdim=True).values
        Q = torch.exp(scores)  # [B, K]
        for _ in range(self.sinkhorn_iters):
            Q = Q / (Q.sum(dim=0, keepdim=True) + 1e-12)
            Q = Q / (Q.sum(dim=1, keepdim=True) + 1e-12)
        return Q.argmax(dim=-1)  # [B]

    def forward(
        self, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        r_sq = torch.sum(r**2, dim=-1, keepdim=True)  # [B,1]
        e_sq = torch.sum(self.codebook.weight**2, dim=-1).unsqueeze(0)  # [1,K]
        dist = 2 * torch.einsum("b d, n d->b n", r, self.codebook.weight)  # [B,K]
        distance = (r_sq + e_sq - dist).clamp(0.0)  # [B,K]

        # 仅在训练期启用 Sinkhorn 均衡分配；推理期退回 argmin 保证单样本确定性（详见 _sinkhorn_assign）
        if self.quant_mode == "sinkhorn" and self.training:
            indices = self._sinkhorn_assign(distance)  # [B]
        else:
            indices = distance.argmin(-1)  # [B]
        q = self.codebook(indices)  # [B,D]

        commit_loss = F.mse_loss(r, q.detach())

        if self.quant_mode == "ema":
            if self.training:
                self._ema_update(r, indices)
            vq_loss = self.beta * commit_loss
        else:
            codebook_loss = F.mse_loss(r.detach(), q)
            vq_loss = codebook_loss + self.beta * commit_loss

        return q, indices, vq_loss


class ResidualQuantizer(nn.Module):
    def __init__(
        self,
        num_embed: int,
        embed_dim: int,
        beta: float,
        num_quantizers: int,
        quant_mode: str,
        ema_decay: float,
        ema_eps: float,
        ema_dead_threshold: float,
        sinkhorn_eps: float,
        sinkhorn_iters: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.quantizers = nn.ModuleList(
            [
                VectorQuantizer(
                    num_embed,
                    embed_dim,
                    beta,
                    quant_mode,
                    ema_decay,
                    ema_eps,
                    ema_dead_threshold,
                    sinkhorn_eps,
                    sinkhorn_iters,
                )
                for _ in range(num_quantizers)
            ]
        )

    @torch.no_grad()
    def init_codebooks_with_kmeans(self, z: torch.Tensor) -> None:
        r = z
        for quantizer in self.quantizers:
            quantizer.init_codebook_with_kmeans(r)
            q, _, _ = quantizer(r)
            r = r - q

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = z
        z_q = torch.zeros_like(z)
        all_indices: list[torch.Tensor] = []
        total_vq_loss = z.new_tensor(0.0)
        for quantizer in self.quantizers:
            q, indices, vq_loss = quantizer(residual)
            # 加上 q.detach() 后，每一级码本只受自己那一级的 Codebook Loss（或 EMA）更新，各级分工明确、从粗到细的语义层次更稳！
            residual = residual - q.detach()
            z_q = z_q + q
            all_indices.append(indices)
            total_vq_loss = total_vq_loss + vq_loss
        z_q = z + (z_q - z).detach()
        codes = torch.stack(all_indices, dim=-1)  # [B, Q]
        return z_q, codes, total_vq_loss


class RQVAE(nn.Module):
    def __init__(
        self,
        num_embed: int = 256,
        embed_dim: int = 32,
        num_quantizers: int = 3,
        beta: float = 0.25,
        dropout: float = 0.0,
        quant_mode: str = "ema",
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        ema_dead_threshold: float = 0.1,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.Encoder = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
        )
        self.Decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 768),
        )
        self.residual_quantizer = ResidualQuantizer(
            num_embed=num_embed,
            embed_dim=embed_dim,
            beta=beta,
            num_quantizers=num_quantizers,
            quant_mode=quant_mode,
            ema_decay=ema_decay,
            ema_eps=ema_eps,
            ema_dead_threshold=ema_dead_threshold,
            sinkhorn_eps=sinkhorn_eps,
            sinkhorn_iters=sinkhorn_iters,
        )

    def forward(self, x: torch.Tensor):
        z = self.Encoder(x)
        z_q, codes, vq_loss = self.residual_quantizer(z)
        x_hat = self.Decoder(z_q)
        # 这里由于我们的x是经过L2归一化后的768维度向量 每个维度的方差很小
        # 如果我们使用MSE loss来计算重建误差，可能会导致重建误差非常小，
        # 从而使得VQ loss在总损失中占比过大，导致模型发现一条作弊捷径：
        # 只要把所有 12,101 个商品全部映射到同一个常数点，vq_loss 瞬间归零，
        # 而recon_loss 才多付出 0.0005的代价，这会严重影响模型的训练效果。
        # recon_loss = F.mse_loss(x_hat, x)
        recon_loss = (x_hat - x).pow(2).sum(dim=-1).mean()
        total_loss = recon_loss + vq_loss
        return x_hat, recon_loss, vq_loss, total_loss, codes

    @torch.no_grad()
    def init_codebooks_with_kmeans(self, x: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        z = self.Encoder(x)
        self.residual_quantizer.init_codebooks_with_kmeans(z)
        if was_training:
            self.train()

    @torch.no_grad()
    def get_code(self, x: torch.Tensor):
        z = self.Encoder(x)
        _, codes, _ = self.residual_quantizer(z)
        return codes
