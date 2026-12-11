from pathlib import Path

import pytest

from ingestion.ingest_reviews import validate_columns


def test_validate_columns_accepts_valid_file():
    file_path = Path("data/sample/reviews.csv")
    validate_columns(file_path, {"review_id", "product_id", "rating"})


def test_validate_columns_rejects_missing_column(tmp_path):
    invalid_file = tmp_path / "invalid.csv"
    invalid_file.write_text("review_id,rating\nr1,5\n")

    with pytest.raises(ValueError):
        validate_columns(invalid_file, {"review_id", "product_id", "rating"})