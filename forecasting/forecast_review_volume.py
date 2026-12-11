from __future__ import annotations

import os
import warnings
from datetime import UTC, datetime

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from statsmodels.tsa.holtwinters import ExponentialSmoothing

FORECAST_PERIODS = 3


def get_connection():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        dbname=os.environ.get("POSTGRES_DB", "amazon_analytics"),
        user=os.environ.get("POSTGRES_USER", "analytics_user"),
        password=os.environ["POSTGRES_PASSWORD"],
    )


def load_monthly_metrics(connection) -> pd.DataFrame:
    query = """
        select month_start, review_count, average_rating, positive_review_percentage
        from analytics.mart_monthly_review_metrics
        order by month_start
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*SQLAlchemy.*")
        metrics = pd.read_sql(query, connection)
    metrics["month_start"] = pd.to_datetime(metrics["month_start"])
    return metrics


def make_complete_monthly_series(metrics: pd.DataFrame) -> pd.Series:
    series = (
        metrics.set_index("month_start")["review_count"]
        .astype(float)
        .resample("MS")
        .sum()
    )
    complete_index = pd.date_range(start=series.index.min(), end=series.index.max(), freq="MS")
    return series.reindex(complete_index, fill_value=0.0)


def forecast_series(series: pd.Series, periods: int) -> tuple[pd.Series, str]:
    if len(series) >= 24:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        ).fit(optimized=True)
        forecast = model.forecast(periods)
        method = "holt-winters additive trend and seasonality"

    elif len(series) >= 6:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
        forecast = model.forecast(periods)
        method = "holt linear trend"

    else:
        forecast = pd.Series([series.mean()] * periods)
        method = "historical monthly average baseline"

    forecast_index = pd.date_range(
        start=series.index.max() + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS",
    )
    forecast = pd.Series(forecast.to_numpy(), index=forecast_index)
    return forecast.clip(lower=0), method


def calculate_validation_wape(series: pd.Series) -> float | None:
    if len(series) < 12:
        return None

    holdout_periods = min(3, len(series) // 4)
    training_data = series.iloc[:-holdout_periods]
    actuals = series.iloc[-holdout_periods:]

    predictions, _ = forecast_series(training_data, holdout_periods)

    denominator = actuals.abs().sum()
    if denominator == 0:
        return None

    errors = (actuals.to_numpy() - predictions.to_numpy())
    return round(float(abs(errors).sum() / denominator * 100), 2)


def create_tables(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute("create schema if not exists analytics;")
        cursor.execute("""
            create table if not exists analytics.forecast_review_volume (
                forecast_month date primary key,
                predicted_review_count integer not null,
                forecast_method text not null,
                generated_at timestamptz not null
            );
        """)
        cursor.execute("""
            create table if not exists analytics.forecast_model_metrics (
                generated_at timestamptz primary key,
                training_month_count integer not null,
                validation_wape_percentage numeric,
                forecast_method text not null
            );
        """)


def write_forecast(connection, forecast, method, validation_wape, training_month_count) -> None:
    generated_at = datetime.now(UTC)

    forecast_rows = [
        (month.date(), max(0, int(round(value))), method, generated_at)
        for month, value in forecast.items()
    ]

    with connection.cursor() as cursor:
        cursor.execute("truncate table analytics.forecast_review_volume;")
        execute_values(
            cursor,
            """
            insert into analytics.forecast_review_volume (
                forecast_month, predicted_review_count, forecast_method, generated_at
            )
            values %s
            """,
            forecast_rows,
        )
        cursor.execute(
            """
            insert into analytics.forecast_model_metrics (
                generated_at, training_month_count, validation_wape_percentage, forecast_method
            )
            values (%s, %s, %s, %s)
            """,
            (generated_at, training_month_count, validation_wape, method),
        )


def main() -> None:
    connection = get_connection()
    try:
        with connection:
            create_tables(connection)

            metrics = load_monthly_metrics(connection)
            if metrics.empty:
                raise ValueError("no monthly metrics found, need to run dbt first")

            series = make_complete_monthly_series(metrics)
            forecast, method = forecast_series(series, FORECAST_PERIODS)
            validation_wape = calculate_validation_wape(series)

            write_forecast(connection, forecast, method, validation_wape, len(series))
    finally:
        connection.close()

    print(f"forecast completed using: {method}")
    print(f"historicla months used: {len(series)}")
    print(f"validation wape: {validation_wape if validation_wape is not None else 'not available'}%")
    print(forecast.round().astype(int))


if __name__ == "__main__":
    main()