import argparse
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def load_item_texts(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        item_meta = json.load(f)
        num_items = len(item_meta)
        texts = [item_meta[str(i)]["text"] for i in range(1, num_items + 1)]
    return texts


def encode_texts(texts, model_name, output_path, batch_size=128, max_seq_length=256):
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

    full_embeddings = np.zeros((len(texts) + 1, embeddings.shape[1]), dtype=np.float32)
    full_embeddings[1:] = embeddings
    np.save(output_path, full_embeddings)
    return full_embeddings


def sanity_check(full_embeddings, meta_path):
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
