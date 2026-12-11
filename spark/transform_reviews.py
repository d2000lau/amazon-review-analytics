from __future__ import annotations

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"
SILVER_DIR = PROJECT_ROOT / "data" / "silver"


def latest_bronze_file(dataset_name: str) -> str:
    files = sorted((BRONZE_DIR / dataset_name).glob("ingestion_date=*/*.csv"))

    if not files:
        raise FileNotFoundError(
            f"no Bronze files for {dataset_name}, need to run ingest_reviews.py first"
        )

    return str(files[-1])


def read_csv(spark: SparkSession, path: str):
    return (
        spark.read
        .option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .csv(path)
    )


def main() -> None:
    spark = (
        SparkSession.builder
        .appName("amazon-review-transform")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    reviews = read_csv(spark, latest_bronze_file("reviews"))
    products = read_csv(spark, latest_bronze_file("products"))

    cleaned_reviews = (
        reviews
        .dropDuplicates(["review_id"])
        .withColumn("rating", F.col("rating").cast("double").cast("int"))
        .withColumn("review_date", F.to_date("review_time"))
        .withColumn("review_text", F.trim("review_text"))
        .filter(F.col("review_id").isNotNull())
        .filter(F.col("product_id").isNotNull())
        .filter(F.col("review_text").isNotNull() & (F.length("review_text") > 0))
        .filter(F.col("rating").between(1, 5))
        .filter(F.col("review_date").isNotNull())
        .withColumn(
            "sentiment_label",
            F.when(F.col("rating") >= 4, "positive")
            .when(F.col("rating") == 3, "neutral")
            .otherwise("negative"),
        )
        .withColumn("review_length", F.length("review_text"))
        .withColumn("review_year", F.year("review_date"))
        .withColumn("review_month", F.month("review_date"))
    )

    cleaned_products = (
        products
        .dropDuplicates(["product_id"])
        .withColumn("price", F.regexp_replace("price", r"[$,]", "").cast("double"))
        .filter(F.col("product_id").isNotNull())
    )

    (
        cleaned_reviews.write
        .mode("overwrite")
        .partitionBy("review_year", "review_month")
        .parquet(str(SILVER_DIR / "reviews"))
    )

    cleaned_products.write.mode("overwrite").parquet(str(SILVER_DIR / "products"))

    print(f"silver reviews written: {cleaned_reviews.count():,}")
    print(f"silver products written: {cleaned_products.count():,}")

    spark.stop()


if __name__ == "__main__":
    main()