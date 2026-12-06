# DCS 404 Viva Preparation Guide (1-Page Cheat Sheet)

**Project:** Student Exam Pass/Fail Early-Warning Predictor (UCI #320, `1,044` rows, `9` Term-1 features)  
**Key Result:** Tuned **Random Forest** (`n_estimators=200, max_depth=8, min_samples_leaf=4`) beats Baseline (`CV F1 = 0.0000`) and Logistic Regression (`CV F1 = 0.7262`) with **`CV F1 = 0.7363`** and held-out test **F1 = `0.7333`**, **Recall = `0.9565` (`44/46` caught)**, **ROC-AUC = `0.9399`**, **PR-AUC = `0.8358`**.

---

## 1. Prashant Koirala — Pipeline, Preprocessing, Training, Prediction, Tests & Docker
- **Files Owned:** `src/features.py`, `src/train.py`, `src/predict.py`, `tests/test_pipeline.py`, `Dockerfile`, `docker-compose.yml`
- **What Your Code Does:**
  - `src/features.py`: Builds a `ColumnTransformer` that imputes (`median`) + `StandardScaler` on 5 numeric columns and imputes (`most_frequent`) + `OneHotEncoder(handle_unknown="ignore")` on 4 categorical columns.
  - `src/train.py`: Benchmarks `DummyClassifier`, tunes `LogisticRegression` (`C`) and `RandomForestClassifier` (`n_estimators`, `max_depth`, `min_samples_leaf`) with 5-fold `StratifiedGroupKFold` `GridSearchCV` optimizing F1, evaluates once on the held-out test set, and saves the full `Pipeline` to `models/model.joblib` + exact stats to `models/metrics.json`.
  - `src/predict.py`: Loads `model.joblib`, returns `fail_probability` / `pass_probability`, computes plain-English risk flags, and aggregates feature importances back to the 9 inputs.
- **Likely Viva Questions:**
  - *Why wrap preprocessing and model inside one `Pipeline`?* Prevents train-test leakage (scaler/encoder fit only on training folds) and guarantees zero drift between training and the Streamlit app.
  - *Why remove `drop="if_binary"` from `OneHotEncoder`?* Keeping `handle_unknown="ignore"` without `drop="if_binary"` avoids scikit-learn unknown-category warnings and handles unseen categories safely at inference time.
  - *Why does `test_pipeline.py` check `train_groups & test_groups == 0`?* To guarantee zero student overlap between train and test splits.

## 2. Aaska Koirala — Dataset Freezing, Cleaning, Group Splitting & EDA
- **Files Owned:** `scripts/download_data.py`, `src/data.py`, `notebooks/01_eda.ipynb`, `data/README.md`
- **What Your Code Does:**
  - Downloads and freezes UCI #320 (`395` Math + `649` Portuguese = `1,044` rows, `0` missing, `0` exact duplicates) into `data/raw/student_performance.csv`.
  - `src/data.py`: Selects 9 Term-1 features (dropping `G2` and `G3` from inputs), caps 3 extreme absence outliers (`54, 56, 75`) at `40` (99th percentile `25.57`), computes `student_group` from the 13 UCI demographic columns (`662` unique groups, `382` pairwise subject matches), and creates `split_train_test` using `StratifiedGroupKFold`.
- **Likely Viva Questions:**
  - *Why drop `G2`?* `G2` is the Term-2 grade; including it would leak late-year information into a Term-1 early-warning tool.
  - *Why add `subject` and group by `student_group`?* Math has double the fail rate of Portuguese (`32.91%` vs. `15.41%`), and `382` pairwise matches represent students enrolled in both subjects—grouping keeps the same student strictly in train or test.
  - *Why cap absences at 40?* Only 3 rows exceed 40 (`max = 75`), so capping stabilizes linear scaling without altering 99.7% of records.

## 3. Aishmita Yonzan — Baseline, CV Tuning, Metrics & Error Analysis
- **Files Owned:** `notebooks/02_modeling.ipynb`
- **What Your Code Does:**
  - Compares Majority-Class Baseline vs. tuned Logistic Regression (`C=1.0`) vs. tuned Random Forest (`n_estimators=200, max_depth=8, min_samples_leaf=4`) across 5-fold `StratifiedGroupKFold`.
  - Plots ROC & Precision-Recall curves, builds the `0.30–0.70` threshold sensitivity table, plots the Confusion Matrix (`TN=133, FP=30, FN=2, TP=44`), and inspects actual False Negatives and False Positives.
- **Likely Viva Questions:**
  - *Why not pick the model by Accuracy?* Because `77.97%` of students pass, the baseline gets `77.96%` accuracy with `0.00` F1 and `0.00` Recall (missing every failing student). F1 and Recall measure how well we actually catch at-risk students.
  - *Why use `class_weight="balanced"`?* Since only `22.03%` of records are `at_risk`, balanced weights penalize missing failing students more heavily, lifting Recall to `95.65%` on the test set.
  - *What caused the 2 False Negatives?* One student (`G1=11`, `0` failures/absences) dropped unexpectedly after Term 1 (`fail_prob=0.140`), and one borderline student (`G1=9`, `fail_prob=0.451`) fell just below `0.50` and is caught at threshold `0.45`.

## 4. Ananta Khanal — Streamlit App, Slides & Final Report
- **Files Owned:** `app/app.py`, `docs/week4_idea_slides.md`, `docs/final_report.md`
- **What Your Code Does:**
  - Builds a clean 1-page Streamlit app loading `models/model.joblib` and `models/metrics.json`, with `st.session_state` callback-backed Demo Presets, 9 inputs, Pass/Fail probabilities, plain-English risk flags, global feature importance bar chart, and an evaluation metrics expander.
- **Likely Viva Questions:**
  - *How did you ensure the Demo Presets reliably update every slider/radio even after manual edits?* Each widget binds to a `st.session_state` key (`input_*`), and the sidebar dropdown triggers an `on_change=apply_preset` callback that overwrites all widget keys before the rerun.
  - *How should teachers use the alert threshold slider?* Lowering it (e.g., `0.45`) catches even more at-risk students (`97.83%` test recall, `1` FN) if tutoring slots allow; raising it (e.g., `0.60`) reduces false alarms (`23` FP) when tutoring capacity is tight.
  - *What is the main ethical limitation?* The model was trained on 2008 Portuguese data and must only guide supportive tutoring—never punitive grading.
