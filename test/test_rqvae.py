import pytest
import torch

from rqvae.model import RQVAE, VectorQuantizer


@pytest.mark.parametrize("quant_mode", ["vanilla", "ema", "sinkhorn"])
def test_vector_quantizer_shape_and_range(quant_mode: str):
    """测试单级 VectorQuantizer（vanilla / ema / sinkhorn）的输出形状、码字值域与标量损失。"""
    torch.manual_seed(42)
    vq = VectorQuantizer(
        num_embed=256,
        embed_dim=32,
        beta=0.25,
        quant_mode=quant_mode,
        ema_decay=0.99,
        ema_eps=1e-5,
        ema_dead_threshold=0.1,
        sinkhorn_eps=0.05,
        sinkhorn_iters=3,
    )
    r = torch.randn(16, 32)

    q, indices, vq_loss = vq(r)

    assert q.shape == (16, 32)
    assert indices.shape == (16,)
    assert indices.dtype == torch.long
    assert indices.min().item() >= 0 and indices.max().item() < 256
    assert vq_loss.ndim == 0 and torch.isfinite(vq_loss) and vq_loss.item() >= 0.0


@pytest.mark.parametrize("quant_mode", ["vanilla", "ema", "sinkhorn"])
def test_rqvae_forward_and_get_code(quant_mode: str):
    """测试完整 RQVAE（三种模式）前向重构输出与 eval 模式下 get_code 一致性。"""
    torch.manual_seed(42)
    model = RQVAE(dropout=0.1, quant_mode=quant_mode)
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


def test_rqvae_ste_gradient_flow_vanilla():
    """验证 Vanilla 模式下 STE 能将梯度回传至 Encoder、Decoder 与全部 3 级码本。"""
    torch.manual_seed(42)
    model = RQVAE(dropout=0.0, quant_mode="vanilla")
    x = torch.randn(16, 768)

    _, _, _, total_loss, _ = model(x)
    total_loss.backward()

    enc_first_grad = model.Encoder[0].weight.grad
    assert enc_first_grad is not None and torch.isfinite(enc_first_grad).all()
    assert enc_first_grad.abs().sum().item() > 0.0

    dec_last_grad = model.Decoder[-1].weight.grad
    assert dec_last_grad is not None and torch.isfinite(dec_last_grad).all()

    for level, quantizer in enumerate(model.residual_quantizer.quantizers):
        cb_grad = quantizer.codebook.weight.grad
        assert cb_grad is not None, f"Level {level} codebook grad is None"
        assert torch.isfinite(cb_grad).all()
        assert cb_grad.abs().sum().item() > 0.0


def test_rqvae_ema_update_and_eval_freeze():
    """验证 EMA 模式：码本不走梯度、train() 时 EMA 更新码本、eval() 时严格冻结码本。"""
    torch.manual_seed(42)
    model = RQVAE(
        dropout=0.0, quant_mode="ema", ema_decay=0.99, ema_dead_threshold=0.1
    )
    x = torch.randn(32, 768)

    # 1. train() 模式下前向 + 反向：Encoder 有梯度、码本无梯度但权重已被 EMA 更新
    before_train = model.residual_quantizer.quantizers[0].codebook.weight.data.clone()
    model.train()
    _, _, _, total_loss, _ = model(x)
    total_loss.backward()

    assert model.Encoder[0].weight.grad is not None
    assert model.Encoder[0].weight.grad.abs().sum().item() > 0.0
    for q in model.residual_quantizer.quantizers:
        assert not q.codebook.weight.requires_grad
        assert q.codebook.weight.grad is None

    after_train = model.residual_quantizer.quantizers[0].codebook.weight.data.clone()
    assert not torch.allclose(before_train, after_train), "EMA 应在 train() 下更新码本"

    # 2. eval() 模式下前向：码本必须严格冻结不变化
    model.eval()
    _ = model(x)
    after_eval = model.residual_quantizer.quantizers[0].codebook.weight.data.clone()
    assert torch.equal(after_train, after_eval), "eval() 模式下严禁修改 EMA 码本"


def test_rqvae_kmeans_init_and_dead_code_reset():
    """验证逐级残差 K-Means 初始化同步 EMA 账本，以及死码复活机制生效。"""
    torch.manual_seed(42)
    model = RQVAE(
        num_embed=16,
        embed_dim=32,
        num_quantizers=3,
        dropout=0.1,
        quant_mode="ema",
        ema_dead_threshold=0.1,
    )
    x = torch.randn(64, 768)

    # 1. K-Means 初始化后，码本和 ema_embed_sum 应完全同步，ema_cluster_size 全为 1.0
    model.train()
    model.init_codebooks_with_kmeans(x)
    assert model.training, "init_codebooks_with_kmeans 结束后应恢复原 training 模式"
    for q in model.residual_quantizer.quantizers:
        assert torch.allclose(q.ema_cluster_size, torch.ones_like(q.ema_cluster_size))
        assert torch.allclose(q.codebook.weight.data, q.ema_embed_sum)

    # 2. 人为制造一个死码（0 号码字计数置为 0.01 < 0.1），前向一步后应被复活重置为 1.0
    q0 = model.residual_quantizer.quantizers[0]
    q0.ema_cluster_size[0] = 0.01
    old_dead_vec = q0.codebook.weight.data[0].clone()

    _ = model(x)
    assert q0.ema_cluster_size[0].item() == pytest.approx(1.0, abs=1e-6)
    assert not torch.allclose(old_dead_vec, q0.codebook.weight.data[0])


def test_rqvae_sinkhorn_train_and_deterministic_eval():
    """验证 Sinkhorn 模式：训练期梯度正常且更均衡，推理期退回 argmin 保证单样本确定性。"""
    torch.manual_seed(42)
    model = RQVAE(
        num_embed=16,
        embed_dim=32,
        num_quantizers=3,
        dropout=0.0,
        quant_mode="sinkhorn",
        sinkhorn_eps=0.05,
        sinkhorn_iters=3,
    )
    x = torch.randn(32, 768)

    # 1. train() 模式下前向 + 反向：Encoder、Decoder 与 3 级码本均有有限梯度
    model.train()
    _, _, _, total_loss, _ = model(x)
    total_loss.backward()
    assert model.Encoder[0].weight.grad is not None
    assert model.Encoder[0].weight.grad.abs().sum().item() > 0.0
    for level, q in enumerate(model.residual_quantizer.quantizers):
        assert q.codebook.weight.grad is not None, f"Level {level} codebook grad is None"
        assert torch.isfinite(q.codebook.weight.grad).all()

    # 2. eval() 模式下退回 argmin：单条推理与整批推理的首条结果必须严格一致（无 Batch 耦合）
    model.eval()
    batch_codes = model.get_code(x)
    single_code = model.get_code(x[:1])
    assert torch.equal(batch_codes[:1], single_code)


def test_sinkhorn_prevents_collapse_on_concentrated_batch():
    """验证在样本高度扎堆的极端 Batch 上，Sinkhorn 训练期分配的码字数严格多于普通 argmin。"""
    torch.manual_seed(42)
    vq = VectorQuantizer(
        num_embed=16,
        embed_dim=32,
        beta=0.25,
        quant_mode="sinkhorn",
        ema_decay=0.99,
        ema_eps=1e-5,
        ema_dead_threshold=0.1,
        sinkhorn_eps=0.05,
        sinkhorn_iters=3,
    )
    # 人为构造高度扎堆的 Batch：64 个样本全部集中在 0 号码字附近加极小噪声
    center = vq.codebook.weight.data[0].clone()
    r = center.unsqueeze(0) + 0.02 * torch.randn(64, 32)

    # eval() 模式走普通 argmin：几乎全部塌缩到少数码字
    vq.eval()
    _, argmin_indices, _ = vq(r)

    # train() 模式走 Sinkhorn：通过列归一化强制分散到更多码字
    vq.train()
    _, sinkhorn_indices, _ = vq(r)

    assert sinkhorn_indices.unique().numel() > argmin_indices.unique().numel()
