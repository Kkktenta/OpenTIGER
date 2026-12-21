"""EDA script for Amazon Reviews 2014 5-core dataset (e.g., Beauty).

Usage:
    uv run python data/eda_amazon.py --data_dir data/raw/beauty --category Beauty
"""

import argparse
import ast
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ASIN_PATTERN = re.compile(r"""['"]asin['"]\s*:\s*['"]([^'"]+)['"]""")


def is_missing(value) -> bool:
    """Check whether a metadata field is effectively missing/empty."""
    if value is None:
        return True
    if isinstance(value, str):
        return len(value.strip()) == 0
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def analyze_reviews(review_path: Path):
    """Step 1: Parse 5-core review interactions and compute user sequence stats."""
    user_counts = Counter()
    item_set = set()
    total_interactions = 0

    with gzip.open(review_path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            user_id = record["reviewerID"]
            item_id = record["asin"]

            user_counts[user_id] += 1
            item_set.add(item_id)
            total_interactions += 1

    seq_lengths = np.array(list(user_counts.values()), dtype=np.int64)

    print("=" * 60)
    print("1. 交互数据规模（Interactions）")
    print("=" * 60)
    print(f"用户数 (Users)        : {len(user_counts):,}")
    print(f"商品数 (Items)        : {len(item_set):,}")
    print(f"交互数 (Interactions) : {total_interactions:,}")
    density = total_interactions / (len(user_counts) * len(item_set)) * 100
    print(f"矩阵稀疏度/密度       : {density:.4f}%")

    print("\n" + "=" * 60)
    print("2. 用户序列长度分布（User Sequence Length）")
    print("=" * 60)
    print(f"Min    : {seq_lengths.min()}")
    print(f"Median : {np.median(seq_lengths):.1f}")
    print(f"Mean   : {seq_lengths.mean():.2f}")
    print(f"P95    : {np.percentile(seq_lengths, 95):.1f}")
    print(f"Max    : {seq_lengths.max()}")
    gt_20_ratio = (seq_lengths > 20).mean() * 100
    print(f"长度 > 20 的用户占比  : {gt_20_ratio:.2f}% (截断 max_len=20 参考)")

    return item_set


def analyze_metadata(meta_path: Path, active_items: set[str]):
    """Step 2: Parse product metadata and check missing rates on active 5-core items."""
    fields = ["title", "brand", "categories", "price", "description"]
    missing_counts = {field: 0 for field in fields}
    matched_items = 0
    total_meta_rows = 0
    sample_item = None

    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            total_meta_rows += 1
            # 先用正则快速提取 asin 过滤，只对 5-core 活跃商品调用 ast.literal_eval（提速 ~10x）
            match = ASIN_PATTERN.search(line)
            if match is None or match.group(1) not in active_items:
                continue

            # 2014 Amazon metadata 是单引号 Python dict 格式，不是严格 JSON，因此必须严格使用ast.literal_eval解析
            record = ast.literal_eval(line)
            asin = record.get("asin")
            if asin not in active_items:
                continue

            matched_items += 1
            if sample_item is None:
                sample_item = record

            for field in fields:
                if is_missing(record.get(field)):
                    missing_counts[field] += 1

    print("\n" + "=" * 60)
    print("3. 元数据覆盖率与字段缺失率（仅统计 5-core 活跃商品）")
    print("=" * 60)
    print(f"Meta 文件总商品数     : {total_meta_rows:,}")
    print(
        f"5-core 命中商品数     : {matched_items:,} / {len(active_items):,} "
        f"({matched_items / len(active_items) * 100:.2f}%)"
    )
    print("-" * 60)
    for field in fields:
        miss = missing_counts[field]
        miss_rate = miss / matched_items * 100 if matched_items > 0 else 0.0
        print(
            f"字段 {field:<12} 缺失 : {miss:>6,} / {matched_items:,} ({miss_rate:5.2f}%)"
        )

    if sample_item is not None:
        print("\n" + "=" * 60)
        print("4. 商品元数据样例（Sample Item）")
        print("=" * 60)
        for key in ["asin", *fields]:
            val = sample_item.get(key)
            if isinstance(val, str) and len(val) > 120:
                val = val[:120] + "..."
            print(f"{key:<12}: {val}")


def main():
    parser = argparse.ArgumentParser(description="EDA for Amazon 5-core dataset")
    parser.add_argument("--data_dir", type=str, default="data/raw/beauty")
    parser.add_argument("--category", type=str, default="Beauty")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    review_path = data_dir / f"reviews_{args.category}_5.json.gz"
    meta_path = data_dir / f"meta_{args.category}.json.gz"

    active_items = analyze_reviews(review_path)
    analyze_metadata(meta_path, active_items)


if __name__ == "__main__":
    main()
