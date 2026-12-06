"""Load the saved pipeline, predict fail/pass probability, and explain risk factors."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

FEATURE_LABELS = {
    "G1": "Term-1 Grade (G1)",
    "failures": "Past Failures",
    "absences": "Absences",
    "studytime": "Weekly Study Time",
    "goout": "Going Out Frequency",
    "subject": "Subject",
    "schoolsup": "Extra School Support",
    "internet": "Home Internet",
    "higher": "Higher Education Goal",
}


def load_model(model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python src/train.py` first."
        )
    pipeline = joblib.load(model_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return pipeline, metrics


def _normalize_student(student_dict: dict) -> dict:
    row = {col: student_dict[col] for col in FEATURE_COLUMNS}
    for col in CATEGORICAL_FEATURES:
        row[col] = str(row[col]).strip().lower()
    return row


def predict_student(student_dict: dict, pipeline=None, threshold: float = 0.50) -> dict:
    """Return pass/at-risk prediction and probabilities for one student."""
    if pipeline is None:
        pipeline, _ = load_model()

    row = pd.DataFrame([_normalize_student(student_dict)])
    fail_prob = float(pipeline.predict_proba(row)[0, 1])
    pass_prob = 1.0 - fail_prob
    is_at_risk = fail_prob >= threshold

    return {
        "prediction": "At-Risk (Likely to Fail)" if is_at_risk else "On Track to Pass",
        "is_at_risk": is_at_risk,
        "fail_probability": round(fail_prob, 4),
        "pass_probability": round(pass_prob, 4),
    }


def get_feature_importances(pipeline) -> pd.DataFrame:
    """Aggregate model feature importances back to the 9 plain-English features."""
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    encoded_names = preprocess.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw_weights = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw_weights = np.abs(model.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    grouped = {col: 0.0 for col in FEATURE_COLUMNS}
    for enc_name, weight in zip(encoded_names, raw_weights):
        raw_part = enc_name.split("__", 1)[1]
        for col in FEATURE_COLUMNS:
            if raw_part == col or raw_part.startswith(f"{col}_"):
                grouped[col] += float(weight)
                break

    total = sum(grouped.values()) or 1.0
    rows = [
        {"Feature": FEATURE_LABELS[col], "Importance": round(val / total, 4)}
        for col, val in grouped.items()
    ]
    return pd.DataFrame(rows).sort_values("Importance", ascending=False).reset_index(drop=True)


def explain_student_risk(student_dict: dict) -> dict[str, list[str]]:
    """Return plain-English bullet flags showing what pushes risk up vs. down."""
    s = _normalize_student(student_dict)
    risk_up, risk_down = [], []

    g1 = float(s["G1"])
    if g1 < 10:
        risk_up.append(f"Low Term-1 grade (**G1 = {g1:g}/20**, below the 10/20 pass mark)")
    elif g1 < 12:
        risk_up.append(f"Borderline Term-1 grade (**G1 = {g1:g}/20**, close to pass cutoff)")
    else:
        risk_down.append(f"Solid Term-1 grade (**G1 = {g1:g}/20**)")

    failures = int(s["failures"])
    if failures > 0:
        risk_up.append(f"Prior class failures (**{failures}** past failure{'s' if failures > 1 else ''})")
    else:
        risk_down.append("No past class failures (**0**)")

    if s["subject"] == "math":
        risk_up.append("**Math** course (historically higher fail rate than Portuguese)")
    else:
        risk_down.append("**Portuguese** course (historically lower fail rate than Math)")

    absences = int(s["absences"])
    if absences >= 10:
        risk_up.append(f"High absences (**{absences}** days missed)")
    elif absences <= 4:
        risk_down.append(f"Low absences (**{absences}** days missed)")

    if s["higher"] == "no":
        risk_up.append("Not planning to pursue higher education")
    else:
        risk_down.append("Plans to pursue higher education")

    studytime = int(s["studytime"])
    if studytime == 1:
        risk_up.append("Low weekly study time (**< 2 hours/week**)")
    elif studytime >= 3:
        risk_down.append("Dedicated study time (**5+ hours/week**)")

    goout = int(s["goout"])
    if goout >= 4:
        risk_up.append(f"Frequently goes out with friends (**{goout}/5**)")

    if s["internet"] == "no":
        risk_up.append("No internet access at home")

    return {"risk_up": risk_up, "risk_down": risk_down}
