# Student Exam Pass/Fail Early-Warning Predictor

**Course:** DCS 404 — Machine Learning and Artificial Intelligence (Track A: Supervised Learning)  
**Team Members:** Prashant Koirala, Aaska Koirala, Aishmita Yonzan, Ananta Khanal  
**Repository:** `dcs404-student-pass-fail/`

---

## 1. Problem Definition

High-school teachers often discover that a student is failing only when final exam marks (`G3`) are released—when it is already too late to arrange effective academic support. Our project addresses this gap by building an **early-warning binary classifier** for high-school teachers and academic counselors that predicts, immediately after first-term exams (`G1`), whether a student is **At-Risk of Failing** or **On Track to Pass**.

- **Target Variable (`at_risk`):** Derived from the final course grade `G3` (0–20 Portuguese grading scale):
  - `1` (**At-Risk / Fail**): `G3 < 10` (`230` records, `22.03%`)
  - `0` (**On Track to Pass**): `G3 >= 10` (`814` records, `77.97%`)
- **Metric Justification:** Because `77.97%` of student records pass, a naive majority-class classifier achieves `77.96%` cross-validation accuracy while catching **0%** of failing students (`F1 = 0.0000`, `Recall = 0.0000`). In an educational early-warning context, a **False Negative** (missing a student who will fail) means withholding timely tutoring, whereas a **False Positive** (flagging a borderline passing student) simply offers extra academic check-ins. We therefore optimize and select models using **F1-Score** as our primary metric, while closely tracking **Recall**, **Precision**, **ROC-AUC**, and **PR-AUC**.

---

## 2. Data

- **Source & License:** Paulo Cortez (2008), *Student Performance* [Dataset], UCI Machine Learning Repository (#320), University of Minho, Portugal, licensed under **CC BY 4.0**.
- **Frozen Raw File:** `data/raw/student_performance.csv` (`119,435` bytes, `<50 MB`), combining `395` Mathematics records (`student-mat.csv`) and `649` Portuguese Language records (`student-por.csv`) for **`1,044` total records** and `34` columns (`33` UCI attributes + `subject`).
- **Data Quality:** `0` missing values and `0` exact duplicate rows across all `34` columns.

### Leakage Prevention: Temporal Cutoff & Cross-Subject Student Overlap
1. **Strict Term-1 Prediction Cutoff:** Second-term grade (`G2`) and final grade (`G3`) are never included in feature inputs (`FEATURE_COLUMNS`). Only **9 interpretable features** available right after Term 1 are used:
   - **Numeric (5):** `G1` (first-term grade, `0–20`), `failures` (past class failures, `0–3`), `absences` (days missed), `studytime` (`1`: <2h to `4`: >10h/week), `goout` (`1`–`5` scale).
   - **Categorical (4):** `subject` (`math` / `portuguese`), `schoolsup` (extra educational support, `yes`/`no`), `internet` (home internet, `yes`/`no`), `higher` (plans higher education, `yes`/`no`).
2. **Resolving Student Overlap Across Subjects:** UCI #320 documents that many students appear in both the Math and Portuguese files. Matching on the 13 UCI `student-merge.R` demographic/school attributes (`school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery`, `internet`) yields **`382` pairwise demographic matches** and **`662` unique `student_group` IDs** (`366` groups appear in both subjects). To prevent the same student from appearing in both training and evaluation sets, all splitting—both the 80/20 train/test split and 5-fold cross-validation—uses **`StratifiedGroupKFold`** keyed on `student_group`. Programmatic verification confirms **`0` overlapping groups** between the `835` training records (`530` groups) and `209` test records (`132` groups).

---

## 3. Exploratory Data Analysis & Preprocessing

Exploratory analysis in `notebooks/01_eda.ipynb` revealed strong, interpretable patterns:
- **Subject Risk Gap:** Math has more than twice the failure rate of Portuguese (**`32.91%`**, `130/395` vs. **`15.41%`**, `100/649`), making `subject` a critical contextual feature.
- **Term-1 Grade (`G1`) & Past Failures:** Passing students have a median `G1` of **`12.0`** compared to **`8.0`** for at-risk students. Final fail rate escalates sharply with prior `failures`: **`15.0%`** (`0` failures), **`48.3%`** (`1`), **`66.7%`** (`2`), and **`70.0%`** (`3`).
- **Behavioral & Aspiration Signals:** Students who do not plan to pursue higher education fail at **`51.7%`** compared to **`19.3%`** for those planning higher education. Students studying `<2 hours/week` (`studytime = 1`) fail at **`27.4%`**, compared to **`14.2%–14.5%`** for those studying `5+ hours/week` (`studytime` 3 or 4).
- **Absence Outliers:** Absences have a 95th percentile of `16.0`, a 99th percentile of `25.57`, and a maximum of `75`, with only `3` extreme records above `40` (`54`, `56`, `75`). `src/data.py` clips `absences` to `[0, 40]` so extreme outliers do not distort linear scaling while preserving realistic high-absence variation.
- **Correlations with Target (`at_risk`):** Pearson correlation confirms `G1` (`-0.6139`) and `failures` (`+0.3672`) carry the strongest linear signal, followed by `absences` (`+0.1149`), `studytime` (`-0.1086`), and `goout` (`+0.1065`).

![Target Distribution & Subject Fail Rates](figures/eda_target_subject.png)
![First-Term Grade and Past Failures](figures/eda_g1_failures.png)
![Absences, Study Time, and Higher-Ed Goal](figures/eda_absences_study_higher.png)
![Pearson Correlation Matrix](figures/eda_correlations.png)

### Unified Preprocessing Pipeline (`src/features.py`)
All transformations live inside a single `scikit-learn` `ColumnTransformer` combined with the classifier into one saved `Pipeline` (`models/model.joblib`), ensuring zero notebook-to-app drift:
- **Numeric branch:** `SimpleImputer(strategy="median")` -> `StandardScaler()`
- **Categorical branch:** `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore")`

---

## 4. Modeling & Experimental Setup

Using `src/train.py` (`RANDOM_STATE = 42`), the `1,044` cleaned records were partitioned once via 5-fold `StratifiedGroupKFold` into **`835` training records** (`530` groups) and **`209` untouched held-out test records** (`132` groups; `163` Pass, `46` At-Risk).

Three model families were benchmarked on the `835` training records using **5-fold `StratifiedGroupKFold` `GridSearchCV`** optimizing **F1-Score**:
1. **Majority-Class Baseline:** `DummyClassifier(strategy="most_frequent")`
2. **Logistic Regression:** `LogisticRegression(class_weight="balanced", max_iter=1000)` tuned over `C in [0.1, 1.0, 10.0]` -> best **`C = 1.0`**.
3. **Random Forest:** `RandomForestClassifier(class_weight="balanced")` tuned over `n_estimators in [100, 200]`, `max_depth in [4, 6, 8]`, `min_samples_leaf in [2, 4]` -> best **`n_estimators = 200, max_depth = 8, min_samples_leaf = 4`**.

---

## 5. Results & Evaluation

### 5.1 Cross-Validation Comparison (5-Fold `StratifiedGroupKFold`, `n = 835`)

| Model | Tuned Hyperparameters | CV F1 | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | CV Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`DummyClassifier`) | `strategy="most_frequent"` | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2204 | 0.7796 |
| Logistic Regression | `C=1.0`, `class_weight="balanced"` | 0.7262 | 0.8694 | 0.6240 | 0.9401 | 0.8205 | 0.8551 |
| **Random Forest (Selected)** | `n_estimators=200, max_depth=8, min_samples_leaf=4` | **0.7363** | **0.9183** | 0.6146 | 0.9325 | 0.7624 | 0.8551 |

Both tuned models dramatically outperform the majority-class baseline (`CV F1 = 0.0000` -> `0.7262` / `0.7363`). Random Forest won model selection with the highest CV F1 (`0.7363`) and strongest CV Recall (`0.9183`).

### 5.2 Held-Out Test Set Performance (`n = 209`, `46` At-Risk, `163` Pass)

- **Selected Model (`Random Forest`):**
  - **F1-Score:** `0.7333`
  - **Recall:** `0.9565` (**`44` of `46`** failing students correctly flagged)
  - **Precision:** `0.5946` (`44` true alarms out of `74` total alerts)
  - **ROC-AUC:** `0.9399` | **PR-AUC:** `0.8358` | **Accuracy:** `0.8469`

| Actual \ Predicted | Predicted Pass (`0`) | Predicted At-Risk (`1`) |
|---|---:|---:|
| **Actual Pass (`0`, `n=163`)** | **133** (True Negative) | **30** (False Positive) |
| **Actual At-Risk (`1`, `n=46`)** | **2** (False Negative) | **44** (True Positive) |

![ROC and Precision-Recall Curves](figures/modeling_roc_pr.png)
![Held-Out Test Confusion Matrix](figures/modeling_confusion_matrix.png)

### 5.3 Threshold Sensitivity (`0.30` to `0.70`, Held-Out Test Set)

| Threshold | Precision | Recall | F1-Score | Accuracy | False Positives | False Negatives |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.5000 | 0.9783 | 0.6618 | 0.7799 | 45 | 1 |
| 0.40 | 0.5625 | 0.9783 | 0.7143 | 0.8278 | 35 | 1 |
| 0.45 | 0.5921 | 0.9783 | **0.7377** | 0.8469 | 31 | 1 |
| **0.50 (Default)** | **0.5946** | **0.9565** | **0.7333** | **0.8469** | **30** | **2** |
| 0.60 | 0.6290 | 0.8478 | 0.7222 | 0.8565 | 23 | 7 |
| 0.70 | 0.6531 | 0.6957 | 0.6737 | 0.8517 | 17 | 14 |

Teachers can adjust this alert threshold directly in the Streamlit sidebar depending on tutoring capacity.

### 5.4 Global Feature Importance & Real Error Analysis

Aggregating the Random Forest's feature importances across the 9 plain-English inputs confirms that early grades and academic history drive predictions: `G1` (`0.6265`), `failures` (`0.1137`), `subject` (`0.0760`), `absences` (`0.0519`), `higher` (`0.0489`), `goout` (`0.0381`), `studytime` (`0.0193`), `internet` (`0.0143`), and `schoolsup` (`0.0112`).

- **False Negatives (`2` missed failing students):**
  1. Test record `32` (`math`, `G1=11`, `failures=0`, `absences=0`, `studytime=3`, `goout=3`, `higher=yes`, predicted `fail_prob = 0.140`): a student with a solid Term-1 profile who suffered an unexpected late-year decline after Term 1.
  2. Test record `105` (`portuguese`, `G1=9`, `failures=0`, `absences=12`, `studytime=1`, `goout=5`, `schoolsup=yes`, predicted `fail_prob = 0.451`): just under the default `0.50` cutoff; lowering the alert threshold to `0.45` catches this student (`Recall = 0.9783`).
- **False Positives (`30` flagged passing students):** Every false positive had a low or borderline `G1` between `0` and `10` (median `9.0`, max `10`), frequently combined with prior `failures` or elevated `absences`. These students improved enough in Terms 2–3 to pass (`G3 >= 10`), so an early tutoring recommendation remains constructive rather than harmful.

---

## 6. Application & Reproducibility

The 1-page web application (`app/app.py`) loads the single saved pipeline (`models/model.joblib`) via `src/predict.py` and provides:
1. **9 Term-1 Student Inputs** (`subject`, `G1`, `failures`, `absences`, `studytime`, `goout`, `schoolsup`, `internet`, `higher`) plus **Quick Demo Profiles** (`Custom`, `At-Risk Student (Demo)`, `Strong Student (Demo)`) managed cleanly via `st.session_state` callbacks.
2. **Prediction & Probabilities:** Clear Pass / At-Risk banner, Pass % and Fail % metrics, progress bar, and an adjustable sidebar alert threshold (`0.20–0.80`).
3. **In-App Prediction Explanation:** Plain-English bullet flags showing which student attributes push risk up vs. down, paired with a global feature-importance bar chart and an expandable CV/test metrics panel.

> **[Insert Screenshot 1 here: Streamlit app showing `At-Risk Student (Demo)` — `92.1%` Risk of Failing, `7.9%` Chance of Passing, and risk-increasing factors]**
>
> **[Insert Screenshot 2 here: Streamlit app showing `Strong Student (Demo)` — `98.5%` Chance of Passing, `1.6%` Risk of Failing, and protective factors]**

### Running Locally & via Docker
- **Local:** `python scripts/download_data.py && python src/train.py && pytest -v && streamlit run app/app.py`
- **Docker:** `docker compose up --build` (exposes port `8501`). All `5` unit tests in `tests/test_pipeline.py` verify target creation, `G2`/`G3` exclusion, absence capping, zero train/test group overlap, probability bounds, and extreme-profile ordering.

---

## 7. Limitations, Ethics & AI-Usage Disclosure

- **Geographic & Temporal Scope:** UCI #320 was collected from two Portuguese secondary schools in 2008; grading scales (`0–20`) and socioeconomic relationships may differ in other school systems. Local validation and recalibration on current institutional records are required before real-world deployment.
- **Responsible Use:** Early-warning risk scores must only be used to trigger **supportive interventions** (tutoring, mentoring, counselor check-ins), never punitive grading or student tracking.
- **Unobserved Post-Term-1 Factors:** As shown by False Negative record `32`, sudden illness, personal events, or Term-2 disengagement cannot be observed from Term-1 data alone.
- **Honest AI-Usage Disclosure:** In accordance with DCS 404 Academic Integrity guidelines, our team used an AI coding assistant to help audit data leakage (implementing `StratifiedGroupKFold` for cross-subject student overlap), add `GridSearchCV` hyperparameter tuning, fix Streamlit `session_state` preset synchronization, execute the Jupyter notebooks, and verify test/documentation consistency against actual code outputs. All modeling choices, outputs, and explanations were reviewed, run, and verified by the 4 team members.
