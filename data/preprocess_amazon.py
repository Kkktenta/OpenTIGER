import argparse
import ast
import gzip
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path


def build_id_maps(
    raw_user_sequences: dict[str, list[str]],
    usermap_output_path: Path,
    itemmap_output_path: Path,
    idmap_output_path: Path,
) -> tuple[dict[str, int], dict[str, int], dict[int, str]]:
    user_id_map = sorted(raw_user_sequences.keys())
    item_id_map = sorted({asin for seq in raw_user_sequences.values() for asin in seq})
    user2id = {u: idx for idx, u in enumerate(user_id_map, start=1)}
    item2id = {i: idx for idx, i in enumerate(item_id_map, start=1)}
    id2item = {idx: i for i, idx in item2id.items()}
    with open(usermap_output_path, "w", encoding="utf-8") as f:
        json.dump(user2id, f)
    with open(itemmap_output_path, "w", encoding="utf-8") as f:
        json.dump(item2id, f)
    with open(idmap_output_path, "w", encoding="utf-8") as f:
        json.dump(id2item, f)
    return user2id, item2id, id2item


def encode_sequences(
    raw_user_sequences: dict[str, list[str]],
    user2id: dict[str, int],
    item2id: dict[str, int],
) -> dict[int, list[int]]:
    return {
        user2id[u]: [item2id[i] for i in seq] for u, seq in raw_user_sequences.items()
    }


def sort_reviews(input_path: Path) -> dict[str, list[str]]:
    user_events: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with gzip.open(input_path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            user_id = record["reviewerID"]
            item_id = record["asin"]
            time = record["unixReviewTime"]
            user_events[user_id].append((time, item_id))

    raw_user_sequences: dict[str, list[str]] = {}
    for user_id, events in user_events.items():
        if len(events) < 3:
            continue
        events.sort(key=lambda x: x[0])
        raw_user_sequences[user_id] = [asin for _, asin in events]
    return raw_user_sequences


def leave_one_out_split(
    user_sequences: dict[int, list[int]],
) -> tuple[dict[int, list[int]], dict[int, int], dict[int, int]]:
    train_sequences: dict[int, list[int]] = {}
    eval_sequences: dict[int, int] = {}
    test_sequences: dict[int, int] = {}

    for user_id, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        train_sequences[user_id] = seq[:-2]
        eval_sequences[user_id] = seq[-2]
        test_sequences[user_id] = seq[-1]

    return train_sequences, eval_sequences, test_sequences


def count_frequencies(
    train_sequences: dict[int, list[int]], num_items: int, output_path: Path
) -> dict[int, int]:
    item_freq: dict[int, int] = {item_id: 0 for item_id in range(1, num_items + 1)}
    for seq in train_sequences.values():
        for item_id in seq:
            item_freq[item_id] += 1
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(item_freq, f)
    return item_freq


def build_item_meta(
    meta_path: Path,
    item2id: dict[str, int],
    output_path: Path,
    max_desc_words: int = 200,
) -> dict[int, dict[str, str]]:
    def clean_str(value: str, default="Unknown") -> str:
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
        return default

    def format_categories(categories: list[str]) -> str:
        if not categories:
            return "Unknown"
        flat: list[str] = []
        seen: set[str] = set()
        for path in categories:
            items = path if isinstance(path, list) else [path]
            for item in items:
                item_str = str(item).strip()
                if item_str and item_str not in seen:
                    seen.add(item_str)
                    flat.append(item_str)
        return ">".join(flat) if flat else "Unknown"

    active_item = set(item2id.keys())
    item_meta: dict[int, dict[str, str]] = {}
    ASIN_PATTERN = re.compile(r"""['"]asin['"]\s*:\s*['"]([^'"]+)['"]""")
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            match = ASIN_PATTERN.search(line)
            if match is None or match.group(1) not in active_item:
                continue
            record = ast.literal_eval(line)
            asin = record.get("asin")
            if asin not in active_item:
                continue

            title = clean_str(record.get("title"))
            brand = clean_str(record.get("brand"))
            categories = format_categories(record.get("categories", []))

            raw_price = record.get("price")
            price_str = f"{float(raw_price):.2f}" if raw_price else "Unknown"

            raw_desc = clean_str(record.get("description"))
            desc = (
                " ".join(raw_desc.split()[:max_desc_words]) if raw_desc else "Unknown"
            )

            text = f"Title: {title}\nBrand: {brand}\nCategories: {categories}\nPrice: {price_str}\nDescription: {desc}"

            item_id = item2id[asin]
            item_meta[item_id] = {
                "asin": asin,
                "title": title,
                "brand": brand,
                "categories": categories,
                "price": price_str,
                "description": desc,
                "text": text,
            }

    item_meta = dict(sorted(item_meta.items()))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(item_meta, f, ensure_ascii=False, indent=2)
    return item_meta


def sanity_check(
    train_sequence: dict[int, list[int]],
    val_sequence: dict[int, int],
    test_sequence: dict[int, int],
    item_meta: dict[int, dict[str, str]],
):
    interaction_item_ids: set[int] = set()
    for seq in train_sequence.values():
        interaction_item_ids.update(seq)
    interaction_item_ids.update(val_sequence.values())
    interaction_item_ids.update(test_sequence.values())

    meta_items = set(item_meta.keys())
    missing_items = interaction_item_ids - meta_items
    assert len(missing_items) == 0, f"Missing items in metadata: {missing_items}"
    assert 0 not in interaction_item_ids, (
        "Item ID 0 should not be present in sequences."
    )
    assert interaction_item_ids == set(range(1, len(item_meta) + 1)), (
        f"Item IDs should be continuous from 1 to {len(item_meta)}"
    )
    print("用户数: ", len(train_sequence))
    print("商品数: ", len(item_meta))
    print(
        "freq<=5的商品数: ",
        sum(
            1
            for item_id in range(1, len(item_meta) + 1)
            if item_id not in interaction_item_ids
            or item_id in interaction_item_ids
            and sum(item_id in seq for seq in train_sequence.values()) <= 5
        ),
    )
    print("item_meta 样例: ", next(iter(item_meta.values()))["text"])


def main():
    parser = argparse.ArgumentParser(description="Preprocess Amazon 5-core dataset")
    parser.add_argument("--input_path", type=str, default="data/raw/beauty")
    parser.add_argument("--output_path", type=str, default="data/processed/beauty")
    parser.add_argument("--max_desc_words", type=int, default=200)
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    max_desc_words = args.max_desc_words
    output_path.mkdir(parents=True, exist_ok=True)

    raw_user_sequences = sort_reviews(input_path / "reviews_Beauty_5.json.gz")
    user2id, item2id, id2item = build_id_maps(
        raw_user_sequences,
        output_path / "user2id.json",
        output_path / "item2id.json",
        output_path / "id2item.json",
    )
    user_sequences = encode_sequences(
        raw_user_sequences,
        user2id,
        item2id,
    )
    train_sequences, val_sequences, test_sequences = leave_one_out_split(user_sequences)
    item_freq = count_frequencies(
        train_sequences, len(item2id), output_path / "item_freq.json"
    )
    item_meta = build_item_meta(
        input_path / "meta_Beauty.json.gz",
        item2id,
        output_path / "item_meta.json",
        max_desc_words,
    )
    with open(output_path / "interactions.pkl", "wb") as f:
        pickle.dump(
            {"train": train_sequences, "val": val_sequences, "test": test_sequences},
            f,
        )
    sanity_check(train_sequences, val_sequences, test_sequences, item_meta)


if __name__ == "__main__":
    main()
