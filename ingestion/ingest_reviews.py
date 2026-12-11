from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "sample"
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"

REQUIRED_REVIEW_COLUMNS = {
    "review_id",
    "product_id",
    "reviewer_id",
    "rating",
    "review_text",
    "review_time",
    "summary",
    "verified_purchase",
}

REQUIRED_PRODUCT_COLUMNS = {
    "product_id",
    "title",
    "brand",
    "category",
    "price",
}


def validate_columns(file_path: Path, required_columns: set[str]) -> None:
    columns = set(pd.read_csv(file_path, nrows=0).columns)
    missing = required_columns - columns

    if missing:
        raise ValueError(f"{file_path.name} is missing: {sorted(missing)}")


def ingest_file(file_name: str, required_columns: set[str]) -> None:
    source_file = SOURCE_DIR / file_name
    validate_columns(source_file, required_columns)

    ingestion_date = datetime.now(UTC).date().isoformat()
    destination_dir = (
        BRONZE_DIR
        / file_name.removesuffix(".csv")
        / f"ingestion_date={ingestion_date}"
    )
    destination_dir.mkdir(parents=True, exist_ok=True)

    destination_file = destination_dir / file_name
    shutil.copy2(source_file, destination_file)

    row_count = len(pd.read_csv(destination_file))
    logging.info("Copied %s rows to %s", row_count, destination_file)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ingest_file("reviews.csv", REQUIRED_REVIEW_COLUMNS)
    ingest_file("products.csv", REQUIRED_PRODUCT_COLUMNS)

    logging.info("bronze ingestion done")


if __name__ == "__main__":
    main()