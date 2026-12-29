"""离线抽取全库商品的 BGE 文本语义向量（Stage 1）。

输出 `item_text_emb.npy`：
- Shape: [N_items + 1, 768]，dtype: float32
- 第 0 行永久为全 0 向量（对应 PAD=0）
- 第 i 行（i = 1..N_items）对应 item_id == i 的 L2 归一化 BGE 语义向量

Usage:
    uv run python data/extract_text_emb.py --meta_path data/processed/beauty/item_meta.json
"""

import argparse
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def load_item_texts(meta_path):
    """严格按 item_id = 1..N_items 的升序加载全库商品拼接文本，保证行下标与 item_id 精准对齐。"""
    with open(meta_path, "r", encoding="utf-8") as f:
        item_meta = json.load(f)
        num_items = len(item_meta)
        texts = [item_meta[str(i)]["text"] for i in range(1, num_items + 1)]
    return texts


def encode_texts(texts, model_name, output_path, batch_size=128, max_seq_length=256):
    """使用冻结的 SentenceTransformer（默认 BAAI/bge-base-en-v1.5）批量编码并保存向量矩阵。

    Args:
        texts: 按 item_id=1..N 排列的商品文本列表
        model_name: HuggingFace 模型名称
        output_path: 输出 .npy 文件路径
        batch_size: 推理批大小
        max_seq_length: 单条文本最大 token 截断长度

    Returns:
        np.ndarray: 含第 0 行 PAD 零向量的完整矩阵 [N_items + 1, 768] (float32)
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    if device == "cuda":
        model.half()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # 第 0 行留作 PAD 全 0 向量，第 1..N 行填入 L2 归一化后的商品语义向量
    full_embeddings = np.zeros((len(texts) + 1, embeddings.shape[1]), dtype=np.float32)
    full_embeddings[1:] = embeddings
    np.save(output_path, full_embeddings)
    return full_embeddings


def sanity_check(full_embeddings, meta_path):
    """数值完整性断言（shape / NaN / Inf / PAD=0 / L2 模长=1）+ 随机 5 个商品的 Top-5 语义近邻人工抽查。"""
    with open(meta_path, "r", encoding="utf-8") as f:
        item_meta = json.load(f)
        num_items = len(item_meta)

    assert full_embeddings.shape == (num_items + 1, 768), (
        f"Expected shape {(num_items + 1, 768)}, but got {full_embeddings.shape}"
    )
    assert not np.isnan(full_embeddings).any(), "Embeddings contain NaN values"
    assert not np.isinf(full_embeddings).any(), "Embeddings contain Inf values"
    assert np.allclose(full_embeddings[0], 0), (
        "The first embedding should be a zero vector"
    )
    assert np.allclose(np.linalg.norm(full_embeddings[1:], axis=1), 1.0, atol=1e-3), (
        f"Embeddings are not normalized. Norms: {np.linalg.norm(full_embeddings[1:], axis=1)}"
    )

    for i in range(5):
        target_id = np.random.randint(1, num_items + 1)
        sims = full_embeddings[1:] @ full_embeddings[target_id]
        sims[target_id - 1] = -np.inf
        top_indices = np.argsort(sims)[::-1][:5]
        target_info = item_meta[str(target_id)]
        print("=" * 70)
        print(f"[Query item_id={target_id}]{target_info['title']}")
        print(f"  Categories: {target_info['categories']}")
        print("-" * 70)
        for rank, idx in enumerate(top_indices, start=1):
            neighbor_id = int(idx) + 1
            info = item_meta[str(neighbor_id)]
            print(
                f"  Top-{rank} (sim={sims[idx]:.4f}, id={neighbor_id}): "
                f"{info['title']} | [{info['categories']}]"
            )


def main():
    parser = argparse.ArgumentParser(description="Extract text embeddings for items")
    parser.add_argument(
        "--meta_path",
        type=str,
        default="data/processed/beauty/item_meta.json",
    )
    parser.add_argument(
        "--output_path", type=str, default="data/processed/beauty/item_text_emb.npy"
    )
    parser.add_argument("--model_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_seq_length", type=int, default=256)

    args = parser.parse_args()

    meta_path = args.meta_path
    output_path = args.output_path
    model_name = args.model_name
    batch_size = args.batch_size
    max_seq_length = args.max_seq_length

    texts = load_item_texts(meta_path)
    full_embeddings = encode_texts(
        texts,
        model_name,
        output_path,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
    )
    sanity_check(full_embeddings, meta_path)


if __name__ == "__main__":
    main()
