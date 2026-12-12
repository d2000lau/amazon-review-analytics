from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = "/opt/airflow/project"
DBT_DIR = f"{PROJECT_ROOT}/dbt/amazon_analytics"

with DAG(
    dag_id="amazon_reviews_pipeline",
    description="amazon review ingestion, transformation, analytics, forecasting and ml pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["portfolio", "data-engineering", "data-science", "amazon"],
) as dag:

    ingest_raw_reviews = BashOperator(
        task_id="ingest_raw_reviews",
        bash_command=f"cd {PROJECT_ROOT} && python ingestion/ingest_reviews.py",
    )

    transform_reviews_with_spark = BashOperator(
        task_id="transform_reviews_with_spark",
        bash_command=f"cd {PROJECT_ROOT} && python spark/transform_reviews.py",
    )

    load_silver_to_postgres = BashOperator(
        task_id="load_silver_to_postgres",
        bash_command=f"cd {PROJECT_ROOT} && python loading/load_to_postgres.py",
    )

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=f"cd {DBT_DIR} && dbt run --profiles-dir .",
    )

    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=f"cd {DBT_DIR} && dbt test --profiles-dir .",
    )

    forecast_review_volume = BashOperator(
        task_id="forecast_review_volume",
        bash_command=f"cd {PROJECT_ROOT} && python forecasting/forecast_review_volume.py",
    )

    train_negative_review_model = BashOperator(
        task_id="train_negative_review_model",
        bash_command=f"cd {PROJECT_ROOT} && python ml/train_negative_review_model.py",
    )

    (
        ingest_raw_reviews
        >> transform_reviews_with_spark
        >> load_silver_to_postgres
        >> dbt_run
        >> dbt_test
        >> [forecast_review_volume, train_negative_review_model]
    )