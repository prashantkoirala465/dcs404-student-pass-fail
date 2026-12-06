"""Load and clean the UCI Student Performance dataset (9 features + binary target)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student_performance.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned.csv"

NUMERIC_FEATURES = [
    "G1",         # First-term grade (0-20)
    "failures",   # Number of past class failures (0-3)
    "absences",   # Number of school absences
    "studytime",  # Weekly study time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)
    "goout",      # Going out with friends (1: very low - 5: very high)
]

CATEGORICAL_FEATURES = [
    "subject",    # Course subject (math / portuguese)
    "schoolsup",  # Extra educational support (yes/no)
    "internet",   # Internet access at home (yes/no)
    "higher",     # Wants to take higher education (yes/no)
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "at_risk"       # 1 = Failing (G3 < 10), 0 = Passing (G3 >= 10)
GROUP_COLUMN = "student_group"  # Student ID shared across Math & Portuguese

# 13 demographic/school columns documented by UCI #320 to match overlapping students
GROUP_KEY_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the frozen CSV (supports both comma and semicolon delimiters)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    with open(path, "r", encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig")


def count_subject_overlap(raw_df: pd.DataFrame) -> int:
    """Count pairwise Math/Portuguese matches on UCI's 13 student-merge columns."""
    if "subject" not in raw_df.columns or not all(c in raw_df.columns for c in GROUP_KEY_COLUMNS):
        return 0
    mat = raw_df[raw_df["subject"].astype(str).str.lower() == "math"]
    por = raw_df[raw_df["subject"].astype(str).str.lower() == "portuguese"]
    return int(len(pd.merge(mat, por, on=GROUP_KEY_COLUMNS, how="inner")))


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Select 9 early-prediction features (no G2 leakage), group ID, and target."""
    df = df.copy()
    required = FEATURE_COLUMNS + ["G3"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    # Drop exact duplicates before assigning group IDs
    df = df.drop_duplicates().reset_index(drop=True)

    # Assign shared group ID so overlapping Math/Portuguese students stay together
    if all(col in df.columns for col in GROUP_KEY_COLUMNS):
        df[GROUP_COLUMN] = df.groupby(GROUP_KEY_COLUMNS, sort=False).ngroup()
    else:
        df[GROUP_COLUMN] = range(len(df))

    # Cap 3 extreme absence outliers (>40 days; 99th percentile is 25.6, max is 75)
    df["absences"] = df["absences"].clip(lower=0, upper=40)

    # Normalize categorical text values
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # Target: 1 if final grade G3 < 10 (At-Risk of Failing), else 0 (Pass)
    df[TARGET_COLUMN] = (df["G3"] < 10).astype(int)

    return df[FEATURE_COLUMNS + [GROUP_COLUMN, TARGET_COLUMN]].copy()


def split_train_test(
    df: pd.DataFrame, n_splits: int = 5, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a group-aware stratified 80/20 split with zero student overlap."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(
        splitter.split(df[FEATURE_COLUMNS], df[TARGET_COLUMN], df[GROUP_COLUMN])
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[GROUP_COLUMN]) & set(test_df[GROUP_COLUMN])
    if overlap:
        raise ValueError(f"Train/test student group overlap detected: {len(overlap)} groups")

    return train_df, test_df


def load_and_save_processed(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Clean raw data and save it to data/processed/cleaned.csv."""
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_dataset(raw_df)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False)
    return cleaned_df


if __name__ == "__main__":
    data = load_and_save_processed()
    print(f"Saved {len(data)} cleaned rows ({data[GROUP_COLUMN].nunique()} groups) to {PROCESSED_DATA_PATH}")
    print(data[TARGET_COLUMN].value_counts(normalize=True).round(3))
