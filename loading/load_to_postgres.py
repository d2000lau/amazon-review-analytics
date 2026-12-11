from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import psycopg2
import pyarrow.dataset as ds
from psycopg2.extras import execute_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SILVER_DIR = PROJECT_ROOT / "data" / "silver"


def get_connection():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        dbname=os.environ.get("POSTGRES_DB", "amazon_analytics"),
        user=os.environ.get("POSTGRES_USER", "analytics_user"),
        password=os.environ["POSTGRES_PASSWORD"],
    )


def read_parquet_dataset(path: Path) -> pd.DataFrame:
    return ds.dataset(path, format="parquet", partitioning="hive").to_table().to_pandas()


def main() -> None:
    reviews = read_parquet_dataset(SILVER_DIR / "reviews")
    products = read_parquet_dataset(SILVER_DIR / "products")

    reviews["review_date"] = pd.to_datetime(reviews["review_date"]).dt.date
    reviews["review_year"] = pd.to_datetime(reviews["review_date"]).dt.year
    reviews["review_month"] = pd.to_datetime(reviews["review_date"]).dt.month

    connection = get_connection()
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute("CREATE SCHEMA IF NOT EXISTS raw;")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS raw.products (
                    product_id TEXT PRIMARY KEY,
                    title TEXT,
                    brand TEXT,
                    category TEXT,
                    price NUMERIC
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS raw.reviews (
                    review_id TEXT PRIMARY KEY,
                    product_id TEXT,
                    reviewer_id TEXT,
                    rating INTEGER,
                    review_text TEXT,
                    review_time TEXT,
                    summary TEXT,
                    verified_purchase BOOLEAN,
                    review_date DATE,
                    sentiment_label TEXT,
                    review_length INTEGER,
                    review_year INTEGER,
                    review_month INTEGER
                );
            """)

            cursor.execute("TRUNCATE TABLE raw.reviews, raw.products;")

            product_rows = [
                (
                    row.product_id,
                    row.title,
                    row.brand,
                    row.category,
                    float(row.price) if pd.notna(row.price) else None,
                )
                for row in products.itertuples(index=False)
            ]

            review_rows = [
                (
                    row.review_id,
                    row.product_id,
                    row.reviewer_id,
                    int(row.rating),
                    row.review_text,
                    row.review_time,
                    row.summary,
                    str(row.verified_purchase).lower() == "true",
                    row.review_date,
                    row.sentiment_label,
                    int(row.review_length),
                    int(row.review_year),
                    int(row.review_month),
                )
                for row in reviews.itertuples(index=False)
            ]

            execute_values(
                cursor,
                """
                INSERT INTO raw.products (product_id, title, brand, category, price)
                VALUES %s
                """,
                product_rows,
            )

            execute_values(
                cursor,
                """
                INSERT INTO raw.reviews (
                    review_id, product_id, reviewer_id, rating, review_text,
                    review_time, summary, verified_purchase, review_date,
                    sentiment_label, review_length, review_year, review_month
                )
                VALUES %s
                """,
                review_rows,
            )
    finally:
        connection.close()

    print(f"loaded {len(products):,} products and {len(reviews):,} reviews")


if __name__ == "__main__":
    main()