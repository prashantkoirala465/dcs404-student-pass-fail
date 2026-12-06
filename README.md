# Student Exam Pass/Fail Predictor (DCS 404)

A clean, end-to-end supervised machine learning project (**Track A: Binary Classification**) that predicts whether a high-school student is **At-Risk of Failing** (`G3 < 10/20` -> `1`) or **On Track to Pass** (`G3 >= 10/20` -> `0`) immediately after first-term exams (`G1`), so teachers can arrange early tutoring.

**Team Members & Ownership:**
- **Prashant Koirala** — Architecture, `src/features.py`, `src/train.py`, `src/predict.py`, Docker, `pytest`
- **Aaska Koirala** — Dataset download/freezing, `src/data.py`, `notebooks/01_eda.ipynb`
- **Aishmita Yonzan** — `notebooks/02_modeling.ipynb` (baseline vs. tuned models, CV, ROC/PR curves, confusion matrix, error analysis)
- **Ananta Khanal** — `app/app.py` (1-page Streamlit UI + risk explanation), presentation slides & final report

---

## Verified Dataset & Results Summary

- **Dataset:** UCI Student Performance (#320, Paulo Cortez 2008, CC BY 4.0) — `1,044` rows (`395` Math + `649` Portuguese), `0` missing values, `0` exact duplicates.
- **Class Balance:** `814` Passing (`77.97%`) vs. `230` At-Risk (`22.03%`). Math fail rate is `32.91%` vs. `15.41%` in Portuguese.
- **Zero-Leakage Design:** Second-term grade (`G2`) and final grade (`G3`) are excluded from features. Overlapping students across Math and Portuguese (`382` pairwise demographic matches across `662` unique `student_group` IDs) are kept strictly on one side of every split via `StratifiedGroupKFold` (`835` train / `209` test, **0** group overlap).
- **9 Early-Prediction Features:** `G1`, `failures`, `absences` (capped at `40`; 99th percentile `25.57`, max `75`), `studytime`, `goout`, `subject`, `schoolsup`, `internet`, `higher`.

### 5-Fold `StratifiedGroupKFold` Cross-Validation (Training Set, `n = 835`)

| Model | Tuned Hyperparameters | CV F1 | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | CV Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`DummyClassifier`) | `strategy="most_frequent"` | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2204 | 0.7796 |
| Logistic Regression | `C=1.0`, `class_weight="balanced"` | 0.7262 | 0.8694 | 0.6240 | 0.9401 | 0.8205 | 0.8551 |
| **Random Forest (Selected)** | `n_estimators=200, max_depth=8, min_samples_leaf=4, class_weight="balanced"` | **0.7363** | **0.9183** | 0.6146 | 0.9325 | 0.7624 | 0.8551 |

### Held-Out Test Set (`n = 209`, `46` At-Risk, `163` Pass, `0` Group Overlap)
- **Random Forest:** **F1 = `0.7333`** | **Recall = `0.9565` (`44/46` caught)** | **Precision = `0.5946`** | **ROC-AUC = `0.9399`** | **PR-AUC = `0.8358`** | **Accuracy = `0.8469`**
- **Confusion Matrix:** `TN = 133`, `FP = 30`, `FN = 2`, `TP = 44`

---

## Project Layout

```text
dcs404-student-pass-fail/
├── README.md
├── requirements.txt
├── pytest.ini
├── Dockerfile
├── docker-compose.yml
├── scripts/download_data.py     # Downloads & freezes UCI #320 dataset
├── data/
│   ├── raw/                     # student_performance.csv (1,044 rows)
│   └── processed/               # cleaned.csv (9 features + student_group + target)
├── notebooks/
│   ├── 01_eda.ipynb             # Executed EDA notebook & key insights
│   └── 02_modeling.ipynb        # Executed CV tuning, ROC/PR, threshold & error analysis
├── src/
│   ├── data.py                  # Load, clean 9 features, assign group IDs, split safely
│   ├── features.py              # ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── train.py                 # 5-fold StratifiedGroupKFold GridSearchCV -> model.joblib
│   └── predict.py               # Prediction, probability, and plain-English risk flags
├── models/
│   ├── model.joblib             # Saved full sklearn Pipeline (preprocessing + classifier)
│   └── metrics.json             # Exact dataset stats, CV results, and test metrics
├── app/
│   └── app.py                   # 1-page Streamlit app with demo presets & risk explanation
├── tests/
│   └── test_pipeline.py         # 5 pytest unit tests (leakage, overlap, bounds, sanity)
└── docs/
    ├── week4_problem_statement.md
    ├── week4_idea_slides.md
    ├── final_report_template.md
    ├── final_report.md          # Complete 4-6 page final report draft
    └── viva_guide.md            # Team viva cheat sheet & Q&A
```

---

## How to Run (Local)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download and freeze UCI Student Performance dataset
python scripts/download_data.py

# 2. Clean data, run group-aware CV tuning, and save models/model.joblib + models/metrics.json
python src/train.py

# 3. Run unit tests
pytest -v

# 4. Launch the Streamlit web app
streamlit run app/app.py
# Open http://localhost:8501
```

## How to Run (Docker)

```bash
docker compose up --build
# Open http://localhost:8501
```

## Data Source & License
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository (#320), licensed under **CC BY 4.0**.
