"""Train Baseline, Logistic Regression, and Random Forest with group-aware CV."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data import (
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    clean_dataset,
    count_subject_overlap,
    load_raw_data,
    split_train_test,
)
from src.features import build_preprocessor

MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
RANDOM_STATE = 42

CV_SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "accuracy": "accuracy",
}


def get_tuned_specs() -> dict:
    """Return estimators and hyperparameter grids for GridSearchCV."""
    return {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [4, 6, 8],
                "model__min_samples_leaf": [2, 4],
            },
        ),
    }


def _make_cv_row(name: str, scores: dict, prefix: str = "test_") -> dict:
    return {
        "Model": name,
        "CV F1": round(float(np.mean(scores[f"{prefix}f1"])), 4),
        "CV Recall": round(float(np.mean(scores[f"{prefix}recall"])), 4),
        "CV Precision": round(float(np.mean(scores[f"{prefix}precision"])), 4),
        "CV ROC-AUC": round(float(np.mean(scores[f"{prefix}roc_auc"])), 4),
        "CV PR-AUC": round(float(np.mean(scores[f"{prefix}pr_auc"])), 4),
        "CV Accuracy": round(float(np.mean(scores[f"{prefix}accuracy"])), 4),
    }


def train_and_evaluate(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    raw_df = load_raw_data(raw_path)
    df = clean_dataset(raw_df)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)

    train_df, test_df = split_train_test(df, n_splits=5, random_state=RANDOM_STATE)
    X_train, y_train, g_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN], train_df[GROUP_COLUMN]
    X_test, y_test, g_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN], test_df[GROUP_COLUMN]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Majority-class baseline
    baseline_pipe = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))]
    )
    baseline_scores = cross_validate(baseline_pipe, X_train, y_train, groups=g_train, cv=cv, scoring=CV_SCORING)
    cv_rows = [_make_cv_row("Baseline (Majority Class)", baseline_scores)]

    # 2. Tune Logistic Regression & Random Forest via 5-fold StratifiedGroupKFold
    fitted_models = {}
    best_params = {}
    for name, (estimator, param_grid) in get_tuned_specs().items():
        pipe = Pipeline(steps=[("preprocess", build_preprocessor()), ("model", estimator)])
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring=CV_SCORING,
            refit="f1",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train, groups=g_train)

        best_idx = search.best_index_
        mean_scores = {f"mean_{m}": [search.cv_results_[f"mean_test_{m}"][best_idx]] for m in CV_SCORING}
        cv_rows.append(_make_cv_row(name, mean_scores, prefix="mean_"))
        fitted_models[name] = search.best_estimator_
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    # 3. Pick best non-baseline model by CV F1-score
    best_row = max([r for r in cv_rows if "Baseline" not in r["Model"]], key=lambda r: r["CV F1"])
    best_name = best_row["Model"]
    best_pipe = fitted_models[best_name]

    # 4. Evaluate once on the untouched held-out test set
    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    test_metrics = {
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_path)

    subject_counts = df["subject"].value_counts().to_dict()
    results = {
        "selected_model": best_name,
        "best_params": best_params,
        "dataset_stats": {
            "total_rows": int(len(df)),
            "math_rows": int(subject_counts.get("math", 0)),
            "portuguese_rows": int(subject_counts.get("portuguese", 0)),
            "pairwise_subject_overlap": count_subject_overlap(raw_df),
            "unique_student_groups": int(df[GROUP_COLUMN].nunique()),
            "at_risk_count": int(y_train.sum() + y_test.sum()),
            "pass_count": int(len(df) - (y_train.sum() + y_test.sum())),
            "at_risk_rate": round(float(df[TARGET_COLUMN].mean()), 4),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_groups": int(g_train.nunique()),
            "test_groups": int(g_test.nunique()),
            "train_test_group_overlap": int(len(set(g_train) & set(g_test))),
        },
        "cv_results": cv_rows,
        "test_metrics": test_metrics,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== 5-Fold StratifiedGroupKFold CV Results ===")
    print(pd.DataFrame(cv_rows).to_string(index=False))
    print(f"\nBest Hyperparameters: {best_params}")
    print(f"Selected Model: {best_name}")
    print(f"Held-Out Test Metrics: {test_metrics}")
    print(f"Saved pipeline to {model_path}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
