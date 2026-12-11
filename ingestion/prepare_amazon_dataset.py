from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw_external"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

MAX_REVIEWS = 50_000


def read_reviews() -> pd.DataFrame:
    rows: list[dict] = []

    with open(RAW_DIR / "All_Beauty.jsonl", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            review_text = record.get("text", "")
            parent_asin = record.get("parent_asin")

            if not review_text or not parent_asin:
                continue

            rows.append(
                {
                    "review_id": f"{record['user_id']}_{record['timestamp']}",
                    "product_id": parent_asin,
                    "reviewer_id": record["user_id"],
                    "rating": record["rating"],
                    "review_text": review_text,
                    "review_time": pd.to_datetime(
                        record["timestamp"], unit="ms", utc=True
                    ).strftime("%Y-%m-%d"),
                    "summary": record.get("title", ""),
                    "verified_purchase": record.get("verified_purchase", False),
                }
            )

            if len(rows) >= MAX_REVIEWS:
                break

    return pd.DataFrame(rows)


def read_products(product_ids: set[str]) -> pd.DataFrame:
    rows: list[dict] = []

    with open(RAW_DIR / "meta_All_Beauty.jsonl", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            product_id = record.get("parent_asin")

            if product_id not in product_ids:
                continue

            categories = record.get("categories") or []
            category = " > ".join(categories) if categories else "Unknown"

            rows.append(
                {
                    "product_id": product_id,
                    "title": record.get("title") or "unknown product",
                    "brand": record.get("store") or "unknown brand",
                    "category": category,
                    "price": record.get("price"),
                }
            )

    return pd.DataFrame(rows).drop_duplicates("product_id")


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    reviews = read_reviews()
    products = read_products(set(reviews["product_id"]))

    reviews.to_csv(SAMPLE_DIR / "reviews.csv", index=False)
    products.to_csv(SAMPLE_DIR / "products.csv", index=False)

    print(f"Created {len(reviews):,} review rows.")
    print(f"Created {len(products):,} product rows.")


if __name__ == "__main__":
    main()