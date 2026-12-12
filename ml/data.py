from __future__ import annotations

import os
import warnings

import pandas as pd
import psycopg2

REVIEWS_QUERY = """
    select
        f.review_id,
        f.product_id,
        f.reviewer_id,
        f.rating,
        f.summary,
        f.review_text,
        f.verified_purchase,
        f.review_date,
        f.review_length,
        f.sentiment_label,
        p.product_title,
        p.brand,
        p.category,
        p.price
    from analytics.fact_reviews f
    left join analytics.dim_products p
        on f.product_id = p.product_id
"""


def get_connection():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        dbname=os.environ.get("POSTGRES_DB", "amazon_analytics"),
        user=os.environ.get("POSTGRES_USER", "analytics_user"),
        password=os.environ["POSTGRES_PASSWORD"],
    )


def read_sql(query: str, params=None) -> pd.DataFrame:
    connection = get_connection()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*SQLAlchemy.*")
            return pd.read_sql(query, connection, params=params)
    finally:
        connection.close()


def load_reviews() -> pd.DataFrame:
    reviews = read_sql(REVIEWS_QUERY)
    reviews["review_date"] = pd.to_datetime(reviews["review_date"])
    reviews["verified_purchase"] = reviews["verified_purchase"].fillna(False).astype(bool)
    reviews["brand"] = reviews["brand"].fillna("Unknown brand")
    reviews["category"] = reviews["category"].fillna("Unknown")
    reviews["price"] = pd.to_numeric(reviews["price"], errors="coerce")
    return reviews