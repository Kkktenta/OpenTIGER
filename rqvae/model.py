from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        num_embed: int,
        embed_dim: int,
        beta: float,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.num_embed = num_embed
        self.embed_dim = embed_dim
        self.beta = beta
        self.codebook = nn.Embedding(num_embed, embed_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_embed, 1.0 / num_embed)

    def forward(
        self, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_sq = torch.sum(r**2, dim=-1, keepdim=True)  # [B,1]
        e_sq = torch.sum(self.codebook.weight**2, dim=-1).unsqueeze(0)  # [1,N]
        dist = 2 * torch.einsum("b d, n d->b n", r, self.codebook.weight)  # [B,N]
        distance = (r_sq + e_sq - dist).clamp(0.0)  # [B,N]

        indices = distance.argmin(-1)  # [B]
        q = self.codebook(indices)  # [B,D]

        codebook_loss = F.mse_loss(r.detach(), q)
        commit_loss = F.mse_loss(r, q.detach())
        vq_loss = codebook_loss + self.beta * commit_loss

        return q, indices, vq_loss


class ResidualQuantizer(nn.Module):
    def __init__(
        self,
        num_embed: int,
        embed_dim: int,
        beta: float,
        num_quantizers: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.quantizers = nn.ModuleList(
            [VectorQuantizer(num_embed, embed_dim, beta) for _ in range(num_quantizers)]
        )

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
        num_embed=256,
        embed_dim=32,
        num_quantizers=3,
        beta=0.25,
        dropout=0.0,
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
        )

    def forward(self, x: torch.Tensor):
        z = self.Encoder(x)
        z_q, codes, vq_loss = self.residual_quantizer(z)
        x_hat = self.Decoder(z_q)
        recon_loss = F.mse_loss(x_hat, x)
        total_loss = recon_loss + vq_loss
        return x_hat, recon_loss, vq_loss, total_loss, codes

    @torch.no_grad()
    def get_code(self, x: torch.Tensor):
        z = self.Encoder(x)
        _, codes, _ = self.residual_quantizer(z)
        return codes
