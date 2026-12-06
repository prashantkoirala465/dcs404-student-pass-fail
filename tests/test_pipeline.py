"""Unit tests for data cleaning, group-aware splitting, and model predictions."""

import pandas as pd
import pytest

from src.data import (
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    clean_dataset,
    load_raw_data,
    split_train_test,
)
from src.predict import MODEL_PATH, explain_student_risk, load_model, predict_student


def test_clean_dataset_creates_at_risk_target_and_drops_leakage():
    df = pd.DataFrame(
        [
            {
                "subject": "math", "G1": 7, "failures": 1, "absences": 12,
                "studytime": 1, "goout": 4, "schoolsup": "no", "internet": "yes",
                "higher": "no", "G2": 7, "G3": 8,
            },
            {
                "subject": "portuguese", "G1": 14, "failures": 0, "absences": 2,
                "studytime": 3, "goout": 2, "schoolsup": "no", "internet": "yes",
                "higher": "yes", "G2": 15, "G3": 15,
            },
        ]
    )
    cleaned = clean_dataset(df)
    assert list(cleaned[TARGET_COLUMN]) == [1, 0]
    assert "G2" not in cleaned.columns
    assert "G3" not in cleaned.columns
    assert GROUP_COLUMN not in FEATURE_COLUMNS
    assert list(cleaned.columns) == FEATURE_COLUMNS + [GROUP_COLUMN, TARGET_COLUMN]


def test_clean_dataset_caps_absences():
    df = pd.DataFrame(
        [
            {
                "subject": "math", "G1": 10, "failures": 0, "absences": 99,
                "studytime": 2, "goout": 3, "schoolsup": "no", "internet": "yes",
                "higher": "yes", "G3": 10,
            }
        ]
    )
    cleaned = clean_dataset(df)
    assert cleaned["absences"].iloc[0] == 40


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="Run `python scripts/download_data.py` first.")
def test_group_split_has_zero_student_overlap():
    cleaned = clean_dataset(load_raw_data())
    train_df, test_df = split_train_test(cleaned, n_splits=5, random_state=42)
    train_groups = set(train_df[GROUP_COLUMN])
    test_groups = set(test_df[GROUP_COLUMN])
    assert len(train_groups & test_groups) == 0
    assert len(train_df) + len(test_df) == len(cleaned)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run `python src/train.py` first.")
def test_prediction_returns_valid_probabilities():
    pipeline, _ = load_model()
    sample = {
        "subject": "math", "G1": 12, "failures": 0, "absences": 4,
        "studytime": 2, "goout": 3, "schoolsup": "no", "internet": "yes", "higher": "yes",
    }
    out = predict_student(sample, pipeline=pipeline)
    assert 0.0 <= out["fail_probability"] <= 1.0
    assert abs(out["fail_probability"] + out["pass_probability"] - 1.0) < 1e-3


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run `python src/train.py` first.")
def test_extreme_at_risk_beats_strong_student_probability():
    pipeline, _ = load_model()
    at_risk_student = {
        "subject": "math", "G1": 5, "failures": 3, "absences": 20,
        "studytime": 1, "goout": 5, "schoolsup": "no", "internet": "no", "higher": "no",
    }
    strong_student = {
        "subject": "portuguese", "G1": 16, "failures": 0, "absences": 1,
        "studytime": 4, "goout": 2, "schoolsup": "no", "internet": "yes", "higher": "yes",
    }
    risk_out = predict_student(at_risk_student, pipeline=pipeline)
    strong_out = predict_student(strong_student, pipeline=pipeline)
    assert risk_out["fail_probability"] > strong_out["fail_probability"]
    assert risk_out["is_at_risk"] is True
    assert strong_out["is_at_risk"] is False

    explanation = explain_student_risk(at_risk_student)
    assert len(explanation["risk_up"]) >= 3
