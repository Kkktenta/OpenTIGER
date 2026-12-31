import torch

from rqvae.model import RQVAE, VectorQuantizer


def test_vector_quantizer_shape_and_range():
    """测试单级 VectorQuantizer 的输出形状、码字值域与标量损失。"""
    torch.manual_seed(42)
    vq = VectorQuantizer(num_embed=256, embed_dim=32, beta=0.25)
    r = torch.randn(16, 32)

    q, indices, vq_loss = vq(r)

    assert q.shape == (16, 32)
    assert indices.shape == (16,)
    assert indices.dtype == torch.long
    assert indices.min().item() >= 0 and indices.max().item() < 256
    assert vq_loss.ndim == 0 and torch.isfinite(vq_loss) and vq_loss.item() >= 0.0


def test_rqvae_forward_and_get_code():
    """测试完整 RQVAE 前向重构输出与 eval 模式下 get_code 一致性。"""
    torch.manual_seed(42)
    model = RQVAE(dropout=0.1)
    x = torch.randn(32, 768)

    model.eval()
    x_hat, recon_loss, vq_loss, total_loss, codes = model(x)

    assert x_hat.shape == (32, 768)
    assert codes.shape == (32, 3)
    assert codes.min().item() >= 0 and codes.max().item() < 256
    assert recon_loss.ndim == 0 and vq_loss.ndim == 0 and total_loss.ndim == 0
    assert torch.allclose(total_loss, recon_loss + vq_loss)

    infer_codes = model.get_code(x)
    assert torch.equal(codes, infer_codes)


def test_rqvae_ste_gradient_flow():
    """验证 Straight-Through Estimator 能将梯度穿透 argmin 回传至 Encoder 与码本。"""
    torch.manual_seed(42)
    model = RQVAE(dropout=0.0)
    x = torch.randn(16, 768)

    _, _, _, total_loss, _ = model(x)
    total_loss.backward()

    # 1. Encoder 第 1 层必须收到有效非零梯度（证明 STE 生效）
    enc_first_grad = model.Encoder[0].weight.grad
    assert enc_first_grad is not None
    assert torch.isfinite(enc_first_grad).all()
    assert enc_first_grad.abs().sum().item() > 0.0

    # 2. Decoder 最后一层必须收到有效梯度
    dec_last_grad = model.Decoder[-1].weight.grad
    assert dec_last_grad is not None
    assert torch.isfinite(dec_last_grad).all()

    # 3. 3 级码本全部收到有效梯度
    for level, quantizer in enumerate(model.residual_quantizer.quantizers):
        cb_grad = quantizer.codebook.weight.grad
        assert cb_grad is not None, f"Level {level} codebook grad is None"
        assert torch.isfinite(cb_grad).all(), f"Level {level} codebook grad has NaN/Inf"
        assert cb_grad.abs().sum().item() > 0.0, f"Level {level} codebook grad is all zero"
