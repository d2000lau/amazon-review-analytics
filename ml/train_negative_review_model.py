"""train and evaluate a text classifier that flags negative (1–2 star) reviews"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.data import get_connection, load_reviews

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "negative_review_model.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "negative_review_model_metrics.json"

RANDOM_STATE = 42
THRESHOLD = 0.5


def build_text(df: pd.DataFrame) -> pd.Series:
    summary = df["summary"].fillna("").astype(str).str.strip()
    body = df["review_text"].fillna("").astype(str).str.strip()
    combined = np.where(summary != "", summary + ". " + body, body)
    return pd.Series(combined, index=df.index)


def make_target(ratings: pd.Series) -> pd.Series:
    return (ratings <= 2).astype(int)


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=3,
        max_features=50_000,
        sublinear_tf=True,
    )


def build_candidates() -> dict:
    candidates = {
        "baseline_majority_class": DummyClassifier(strategy="most_frequent"),
        "tfidf_naive_bayes": Pipeline([("tfidf", tfidf()), ("model", MultinomialNB())]),
    }
    for c in (0.1, 1.0, 10.0):
        candidates[f"tfidf_logreg_C{c:g}"] = Pipeline(
            [
                ("tfidf", tfidf()),
                ("model", LogisticRegression(C=c, class_weight="balanced", max_iter=1000)),
            ]
        )
    return candidates


def evaluate(y_true, probabilities, threshold: float = THRESHOLD) -> dict[str, float]:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    y_pred = (probabilities >= threshold).astype(int)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
    }


def bootstrap_f1_ci(y_true, y_pred, n_resamples: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_STATE)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


def write_to_postgres(run_at, model_name, split_sizes, test_metrics, f1_ci, test_ids, y_test, test_proba) -> None:
    prediction_rows = [
        (
            str(review_id),
            bool(actual),
            float(probability),
            bool(probability >= THRESHOLD),
            model_name,
            run_at,
        )
        for review_id, actual, probability in zip(test_ids, y_test, test_proba)
    ]

    connection = get_connection()
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute("create schema if not exists analytics;")
            cursor.execute("""
                create table if not exists analytics.review_negative_predictions (
                    review_id text primary key,
                    actual_is_negative boolean not null,
                    predicted_probability numeric not null,
                    predicted_is_negative boolean not null,
                    model_name text not null,
                    scored_at timestamptz not null
                );
            """)
            cursor.execute("""
                create table if not exists analytics.ml_model_runs (
                    run_at timestamptz primary key,
                    model_name text not null,
                    train_rows integer not null,
                    test_rows integer not null,
                    threshold numeric not null,
                    test_precision numeric,
                    test_recall numeric,
                    test_f1 numeric,
                    test_f1_ci_low numeric,
                    test_f1_ci_high numeric,
                    test_roc_auc numeric,
                    test_pr_auc numeric
                );
            """)
            cursor.execute("truncate table analytics.review_negative_predictions;")
            execute_values(
                cursor,
                """
                insert into analytics.review_negative_predictions (
                    review_id, actual_is_negative, predicted_probability,
                    predicted_is_negative, model_name, scored_at
                )
                values %s
                """,
                prediction_rows,
            )
            cursor.execute(
                """
                insert into analytics.ml_model_runs values
                (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    run_at,
                    model_name,
                    split_sizes["train_plus_validation"],
                    split_sizes["test"],
                    THRESHOLD,
                    test_metrics["precision"],
                    test_metrics["recall"],
                    test_metrics["f1"],
                    f1_ci[0],
                    f1_ci[1],
                    test_metrics["roc_auc"],
                    test_metrics["pr_auc"],
                ),
            )
    finally:
        connection.close()


def main() -> None:
    reviews = load_reviews()
    X = build_text(reviews)
    y = make_target(reviews["rating"])

    # 80% development / 20% test then development -> 75% train / 25% validation
    X_dev, X_test, y_dev, y_test, _, ids_test = train_test_split(
        X, y, reviews["review_id"], test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE
    )

    split_sizes = {
        "train": len(X_train),
        "validation": len(X_val),
        "test": len(X_test),
        "train_plus_validation": len(X_dev),
    }
    print(f"Split sizes: {split_sizes}")
    print(f"Negative share: {y.mean():.1%}")

    # model selection on the validation set
    candidates = build_candidates()
    validation_results = []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        scores = evaluate(y_val, model.predict_proba(X_val)[:, 1])
        validation_results.append({"model": name, **scores})
        print(f"{name:<26} validation F1 = {scores['f1']:.3f}  PR-AUC = {scores['pr_auc']:.3f}")

    validation = pd.DataFrame(validation_results).sort_values("f1", ascending=False)
    best_name = str(validation.iloc[0]["model"])
    print(f"\nSelected model: {best_name}")

    # refit the chosen model on train + validation, evaluate once on test
    final_model = clone(candidates[best_name]).fit(X_dev, y_dev)
    baseline = clone(candidates["baseline_majority_class"]).fit(X_dev, y_dev)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_proba)
    baseline_metrics = evaluate(y_test, baseline.predict_proba(X_test)[:, 1])
    f1_ci = bootstrap_f1_ci(y_test, (test_proba >= THRESHOLD).astype(int))

    run_at = datetime.now(UTC)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    report = {
        "run_at": run_at.isoformat(),
        "selected_model": best_name,
        "threshold": THRESHOLD,
        "negative_share": round(float(y.mean()), 4),
        "split_sizes": split_sizes,
        "validation_results": validation.to_dict(orient="records"),
        "test_metrics": test_metrics,
        "test_f1_95ci": list(f1_ci),
        "baseline_test_metrics": baseline_metrics,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    write_to_postgres(run_at, best_name, split_sizes, test_metrics, f1_ci, ids_test, y_test, test_proba)

    print("\ntest metrics (selected model):", test_metrics)
    print("test metrics (baseline):      ", baseline_metrics)
    print(f"test F1 95% bootstrap CI: {f1_ci}")


if __name__ == "__main__":
    main()