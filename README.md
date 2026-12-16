# Student Exam Pass/Fail Early-Warning Predictor

> **Course Project:** DCS 404 — Machine Learning & Artificial Intelligence (Track A: Supervised Learning — Binary Classification)

An end-to-end, leakage-free machine learning system and web application built for **high-school teachers and academic counselors** to identify students who are **At-Risk of Failing** (`G3 < 10/20`) immediately after first-term exams (`G1`), while there is still time to arrange tutoring and academic support.

---

## Team Members & Responsibilities

| Team Member | Role & Owned Components |
|---|---|
| **Prashant Koirala** | Project architecture, preprocessing pipeline (`src/features.py`), CV training & tuning (`src/train.py`), inference & explanations (`src/predict.py`), unit tests (`tests/test_pipeline.py`), Docker setup (`Dockerfile`, `docker-compose.yml`) |
| **Aaska Koirala** | Dataset download & freezing (`scripts/download_data.py`), data cleaning & group-aware splitting (`src/data.py`), Exploratory Data Analysis (`notebooks/01_eda.ipynb`), dataset documentation (`data/README.md`) |
| **Aishmita Yonzan** | Baseline vs. tuned model benchmarking, ROC & Precision-Recall curves, threshold sensitivity, confusion matrix & error analysis (`notebooks/02_modeling.ipynb`) |
| **Ananta Khanal** | 1-page interactive Streamlit web app (`app/app.py`), presentation slide outline (`docs/week4_idea_slides.md`), final report (`docs/final_report.md`). |

---

## 1. Problem Statement & Motivation

In traditional school workflows, failing students are often identified only after final exam grades (`G3`) are released—when intervention is too late. This project frames early academic warning as a **binary classification** problem evaluated at the end of Term 1:

- **Target (`at_risk`):**
  - `1` (**At-Risk / Likely to Fail**): Final grade `G3 < 10` on the 0–20 Portuguese grading scale (`230` records, `22.03%`).
  - `0` (**On Track to Pass**): Final grade `G3 >= 10` (`814` records, `77.97%`).
- **Why F1-Score & Recall Matter More Than Raw Accuracy:** Because `77.97%` of student records pass, a naive majority-class classifier reaches `77.96%` cross-validation accuracy while catching **0%** of failing students (`F1 = 0.0000`, `Recall = 0.0000`). Missing a failing student (**False Negative**) deprives them of early tutoring, whereas flagging a borderline passing student (**False Positive**) only triggers extra academic support. Therefore, models are selected by **5-fold CV F1-Score**, alongside **Recall**, **Precision**, **ROC-AUC**, and **PR-AUC**.

---

## 2. Dataset & Zero-Leakage Design

- **Source:** [UCI Machine Learning Repository #320 — *Student Performance*](https://archive.ics.uci.edu/dataset/320/student+performance) (Paulo Cortez, 2008, University of Minho, Portugal), licensed under **CC BY 4.0**.
- **Frozen Raw File:** `data/raw/student_performance.csv` (`119,435` bytes), combining:
  - Mathematics (`student-mat.csv`): `395` rows (`130` at-risk, **`32.91%`** fail rate)
  - Portuguese Language (`student-por.csv`): `649` rows (`100` at-risk, **`15.41%`** fail rate)
  - **Combined total:** `1,044` rows, `34` columns, **`0` missing values**, **`0` exact duplicate rows**.

### Two Layers of Leakage Control (`src/data.py`)
1. **Strict Term-1 Prediction Cutoff:** Second-term grade (`G2`) and final grade (`G3`) are excluded from `FEATURE_COLUMNS` so the model uses only information available right after Term 1.
2. **Group-Aware Splitting (`StratifiedGroupKFold`):** Many students appear in both the Math and Portuguese cohorts (`382` pairwise demographic matches across UCI's 13 student-merge columns: `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery`, `internet`). Grouping on those 13 attributes yields **`662` unique `student_group` IDs** (`366` groups shared across both subjects). Both the 80/20 train/test split and 5-fold cross-validation use `StratifiedGroupKFold` keyed on `student_group`, ensuring **`0` overlapping students** between training (`835` rows, `530` groups) and held-out test (`209` rows, `132` groups).

### 9 Early-Prediction Features

| Feature | Type | Description & Range | Cleaning / Preprocessing |
|---|---|---|---|
| `G1` | Numeric | First-term grade (`0`–`20`) | Median imputer + `StandardScaler` |
| `failures` | Numeric | Past class failures (`0`–`3`) | Median imputer + `StandardScaler` |
| `absences` | Numeric | School absences (raw max `75`, 99th pct `25.57`) | Clipped to `[0, 40]` (caps 3 extreme outliers: `54, 56, 75`) + `StandardScaler` |
| `studytime` | Numeric | Weekly study time (`1`: <2h, `2`: 2–5h, `3`: 5–10h, `4`: >10h) | Median imputer + `StandardScaler` |
| `goout` | Numeric | Going out with friends (`1`: very low to `5`: very high) | Median imputer + `StandardScaler` |
| `subject` | Categorical | Course subject (`math` / `portuguese`) | Mode imputer + `OneHotEncoder(handle_unknown="ignore")` |
| `schoolsup` | Categorical | Extra school educational support (`yes` / `no`) | Mode imputer + `OneHotEncoder(handle_unknown="ignore")` |
| `internet` | Categorical | Internet access at home (`yes` / `no`) | Mode imputer + `OneHotEncoder(handle_unknown="ignore")` |
| `higher` | Categorical | Plans to pursue higher education (`yes` / `no`) | Mode imputer + `OneHotEncoder(handle_unknown="ignore")` |

---

## 3. Exploratory Data Analysis Highlights (`notebooks/01_eda.ipynb`)

- **First-term grade (`G1`) separation:** Median `G1` is **`12.0`** for passing students vs. **`8.0`** for at-risk students.
- **Prior failures escalate risk:** Final fail rate rises from **`15.0%`** (`0` failures) to **`48.3%`** (`1`), **`66.7%`** (`2`), and **`70.0%`** (`3`).
- **Subject gap:** Math students fail at more than double the rate of Portuguese students (**`32.9%`** vs. **`15.4%`**).
- **Study habits & aspirations:** Students not planning higher education fail at **`51.7%`** vs. **`19.3%`** for those planning higher education; students studying `<2h/week` fail at **`27.4%`** vs. **`14.2%–14.5%`** for `5+ hours/week`.
- **Correlations with `at_risk`:** `G1` (**`-0.6139`**), `failures` (**`+0.3672`**), `absences` (**`+0.1149`**), `studytime` (**`-0.1086`**), and `goout` (**`+0.1065`**).

---

## 4. Pipeline Architecture, Tuning & Results

All preprocessing (`src/features.py`) and classification live inside a single `scikit-learn` `Pipeline` saved to `models/model.joblib`, eliminating training-serving skew between notebooks and the Streamlit app.

Using `src/train.py` (`RANDOM_STATE = 42`), models were tuned via `GridSearchCV` with **5-fold `StratifiedGroupKFold`** optimizing **F1-Score** on the `835` training records (`class_weight="balanced"`):

### 5-Fold `StratifiedGroupKFold` Cross-Validation (`n = 835`)

| Model | Tuned Hyperparameters | CV F1 | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | CV Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`DummyClassifier`) | `strategy="most_frequent"` | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2204 | 0.7796 |
| Logistic Regression | `C=1.0`, `class_weight="balanced"` | 0.7262 | 0.8694 | 0.6240 | 0.9401 | 0.8205 | 0.8551 |
| **Random Forest (Selected)** | `n_estimators=200, max_depth=8, min_samples_leaf=4` | **0.7363** | **0.9183** | 0.6146 | 0.9325 | 0.7624 | 0.8551 |

### Held-Out Test Set Evaluation (`n = 209`, `46` At-Risk, `163` Pass, `0` Group Overlap)

| Metric | Score |
|---|---:|
| **F1-Score** | **0.7333** |
| **Recall (Sensitivity)** | **0.9565** (`44 / 46` failing students caught) |
| **Precision** | **0.5946** (`44 / 74` flagged alerts failed) |
| **ROC-AUC** | **0.9399** |
| **PR-AUC** | **0.8358** |
| **Accuracy** | **0.8469** |

**Confusion Matrix (`threshold = 0.50`):**
- True Negatives (`TN`): **133** | False Positives (`FP`): **30**
- False Negatives (`FN`): **2** | True Positives (`TP`): **44**

### Global Feature Importance & Error Analysis (`notebooks/02_modeling.ipynb`)
- **Aggregated Random Forest Feature Importances:** `G1` (`0.6265`), `failures` (`0.1137`), `subject` (`0.0760`), `absences` (`0.0519`), `higher` (`0.0489`), `goout` (`0.0381`), `studytime` (`0.0193`), `internet` (`0.0143`), `schoolsup` (`0.0112`).
- **False Negatives (`2`):** Test row `32` (`math`, `G1=11`, `failures=0`, `absences=0`, `fail_prob=0.140`) had a strong Term-1 record before a late-year drop; test row `105` (`portuguese`, `G1=9`, `absences=12`, `studytime=1`, `goout=5`, `fail_prob=0.451`) fell just below `0.50` and is caught at threshold `0.45` (`Recall = 0.9783`, `F1 = 0.7377`).
- **False Positives (`30`):** Every false positive had `G1` between `0` and `10` (median `9.0`, max `10`), often paired with prior failures or high absences, before recovering to pass (`G3 >= 10`).

---

## 5. Interactive Web Application (`app/app.py`)

The 1-page Streamlit interface loads `models/model.joblib` and `models/metrics.json` directly:
- **9 Term-1 Student Inputs** (`subject`, `G1`, `failures`, `absences`, `studytime`, `goout`, `schoolsup`, `internet`, `higher`).
- **Quick Demo Profiles (`st.session_state` callbacks):** Switch cleanly between *Custom*, *At-Risk Student (Demo)* (`92.1%` fail risk), and *Strong Student (Demo)* (`1.6%` fail risk) even after manual edits.
- **Adjustable Alert Threshold Slider (`0.20`–`0.80`):** Lets teachers tune alert sensitivity to tutoring capacity.
- **In-App Risk Explanation:** Displays plain-English risk-increasing and protective flags for the entered student alongside a horizontal bar chart of global feature importances and an expandable CV/test metrics panel.

---

## 6. Repository Structure

```text
dcs404-student-pass-fail/
├── README.md
├── requirements.txt
├── pytest.ini
├── Dockerfile
├── docker-compose.yml
├── scripts/
│   └── download_data.py           # Downloads & freezes UCI #320 dataset
├── data/
│   ├── README.md                  # Dataset metadata & CC BY 4.0 license
│   ├── raw/
│   │   └── student_performance.csv
│   └── processed/
│       └── cleaned.csv
├── notebooks/
│   ├── 01_eda.ipynb               # Executed EDA plots & takeaways
│   └── 02_modeling.ipynb          # Executed CV, ROC/PR, threshold & error analysis
├── src/
│   ├── data.py                    # Cleaning, group IDs, StratifiedGroupKFold split
│   ├── features.py                # ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── train.py                   # 5-fold group CV GridSearchCV -> models/model.joblib
│   └── predict.py                 # Inference, feature importances & risk flags
├── models/
│   ├── model.joblib               # Saved sklearn Pipeline (preprocessing + Random Forest)
│   └── metrics.json               # Exact dataset stats, best params, CV & test metrics
├── app/
│   └── app.py                     # 1-page Streamlit app
├── tests/
│   └── test_pipeline.py           # 5 pytest unit tests
└── docs/
    ├── figures/                   # Exported EDA & evaluation PNG charts
    ├── week4_problem_statement.md # 1-page problem definition
    ├── week4_idea_slides.md       # 10-minute presentation outline
    ├── final_report_template.md   # Report rubric outline
    ├── final_report.md            # Complete 4-6 page final report draft
    └── viva_guide.md              # Team viva cheat sheet & Q&A
```

---

## 7. Quickstart & Reproducibility

### Local Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify or freeze the UCI #320 dataset
python scripts/download_data.py

# 2. Clean data, run 5-fold StratifiedGroupKFold tuning, and save model artifacts
python src/train.py

# 3. Run unit tests (5/5 passing)
pytest -v

# 4. Launch the Streamlit web app
streamlit run app/app.py
# Open http://localhost:8501
```

### Re-executing Notebooks
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_modeling.ipynb
```

### Docker Compose
```bash
docker compose up --build
# Open http://localhost:8501
```

---

## 8. Limitations & Responsible Use

- **Dataset Scope:** Records were collected from two Portuguese secondary schools in 2008; grading scales (`0–20`) and socioeconomic dynamics may differ elsewhere, so local validation and retraining are required before real-world deployment.
- **Supportive Use Only:** Risk predictions are intended strictly to prioritize early tutoring and teacher outreach—never for punitive grading, exclusion, or automated academic decisions.

## License & Attribution

- **Dataset:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository (#320), licensed under **CC BY 4.0**.
