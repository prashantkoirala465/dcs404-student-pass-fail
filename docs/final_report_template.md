# Student Exam Pass/Fail Predictor — Final Report Template

**Course:** DCS 404 — Machine Learning and Artificial Intelligence  
**Team:** Prashant Koirala, Aaska Koirala, Aishmita Yonzan, Ananta Khanal  

> Note: A complete, populated draft ready for PDF export (with exact verified metrics) is available in `docs/final_report.md`.

---

## 1. Problem Definition
- Target user (high-school teachers/counselors), Track A binary classification (`at_risk = 1` if `G3 < 10`), and why F1-Score + Recall beat raw accuracy (`77.97%` majority pass rate).

## 2. Data
- UCI Student Performance (#320), CC BY 4.0, `1,044` records (`395` Math + `649` Portuguese), frozen in `data/raw/student_performance.csv`.
- Why `G2` was dropped (prevents temporal leakage), why `subject` was included (`32.91%` Math fail rate vs. `15.41%` Portuguese), and how `StratifiedGroupKFold` prevents student overlap (`382` pairwise matches / `662` unique `student_group` IDs) between train (`835`) and test (`209`).

## 3. EDA and Preprocessing
- Charts from `notebooks/01_eda.ipynb`: class balance, subject fail rates, `G1` boxplot, failures bar chart, absences/studytime/higher-ed charts.
- Cleaning: `0` missing values, `0` exact duplicates, capping 3 extreme absences (`54, 56, 75`) at `40` (99th percentile `25.57`), `SimpleImputer` + `StandardScaler` for numeric features and `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical features inside a single saved `scikit-learn` `Pipeline` (`models/model.joblib`).

## 4. Modeling
- 80/20 group-stratified train/test split (`835` / `209`, **0** group overlap) + 5-fold `StratifiedGroupKFold` `GridSearchCV` optimizing F1-Score.
- Baseline (`DummyClassifier(strategy="most_frequent")`) vs. tuned `LogisticRegression(class_weight="balanced", C=1.0)` vs. tuned `RandomForestClassifier(class_weight="balanced", n_estimators=200, max_depth=8, min_samples_leaf=4)`.

## 5. Results and Evaluation
- Exact 5-fold CV table and held-out test metrics from `models/metrics.json`.
- ROC curve, Precision-Recall curve, threshold sensitivity table (`0.30`–`0.70`), and Confusion Matrix (`TN=133, FP=30, FN=2, TP=44`) from `notebooks/02_modeling.ipynb`.
- Real Error Analysis: 2 False Negatives (rows `32` and `105`) and 30 False Positives (all `G1 <= 10`, median `9.0`).

## 6. Application
- 1-page Streamlit app (`app/app.py`) with 9 inputs, `session_state`-backed Demo Presets, probability gauge, plain-English risk flags, global feature importance chart, and expandable evaluation metrics.
- How to run locally (`streamlit run app/app.py`) and via Docker (`docker compose up --build`).

## 7. Limitations, Ethics & AI-Usage Disclosure
- Data comes from two Portuguese schools (2008); local school calibration is needed before deployment.
- Predictions must guide supportive tutoring, never penalize students.
- Honest AI-usage disclosure per DCS 404 Academic Integrity rules.
