import pandas as pd

from ml.train_negative_review_model import build_text, evaluate, make_target


def test_make_target_marks_one_and_two_stars_as_negative():
    assert make_target(pd.Series([1, 2, 3, 4, 5])).tolist() == [1, 1, 0, 0, 0]


def test_build_text_handles_missing_summary():
    df = pd.DataFrame(
        {"summary": [None, "Great"], "review_text": ["Broke after a day", "Love it"]}
    )
    assert build_text(df).tolist() == ["Broke after a day", "Great. Love it"]


def test_evaluate_perfect_predictions():
    metrics = evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0