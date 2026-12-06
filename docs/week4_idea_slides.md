# Presentation Slide Deck Outline (10 Minutes)

**Team:** Prashant Koirala, Aaska Koirala, Aishmita Yonzan, Ananta Khanal  
**Course:** DCS 404 — Machine Learning & AI (Track A: Binary Classification)

---

## Slide 1 — Title & Team (~1 min, Prashant)
- **Student Exam Pass/Fail Early-Warning Predictor**
- Track A: Supervised Learning (Binary Classification)
- Goal: Flag students at risk of failing (`G3 < 10/20`) right after Term 1 (`G1`) so teachers can arrange early tutoring.

## Slide 2 — Problem, Target User & Leakage Control (~1.5 min, Aaska)
- **Target User:** High-school teachers & academic counselors.
- **Dataset:** UCI Student Performance (#320, CC BY 4.0) — `1,044` records (`395` Math, `649` Portuguese), `0` missing values, `0` exact duplicates.
- **Class Imbalance:** `814` Pass (`77.97%`) vs. `230` At-Risk (`22.03%`). Math fails at `32.91%` vs. `15.41%` for Portuguese.
- **Zero Leakage:** Exclude `G2` (Term 2) and `G3` (Final), and use `StratifiedGroupKFold` on `662` student group IDs (`382` pairwise Math/Portuguese matches) so train (`835`) and test (`209`) have **0** shared students.

## Slide 3 — 9 Features & Preprocessing Pipeline (~1.5 min, Aaska & Prashant)
- **5 Numeric Features:** `G1`, `failures`, `absences` (capped at 40; 99th percentile `25.57`, max `75`), `studytime`, `goout`.
- **4 Categorical Features:** `subject`, `schoolsup`, `internet`, `higher`.
- **Single Saved Pipeline (`models/model.joblib`):** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical) + winning classifier.

## Slide 4 — EDA Key Findings (~1.5 min, Aaska)
- Median `G1`: **12.0** (Pass) vs. **8.0** (At-Risk).
- Fail rate jumps with past `failures`: **15.0%** (`0`) -> **48.3%** (`1`) -> **66.7%** (`2`) -> **70.0%** (`3`).
- Fail rate drops for students planning higher ed (**19.3%** vs. **51.7%**) and studying 5+ hours/week (**14.2%–14.5%** vs. **27.4%**).

## Slide 5 — 5-Fold Group CV Model Comparison (~1.5 min, Aishmita)
- **Baseline (`DummyClassifier`):** Accuracy `77.96%`, F1 `0.0000`, Recall `0.0000` (catches 0 failing students).
- **Logistic Regression (`C=1.0`, balanced):** CV F1 `0.7262`, Recall `0.8694`, ROC-AUC `0.9401`, PR-AUC `0.8205`.
- **Random Forest (`n_estimators=200, max_depth=8, min_samples_leaf=4`, balanced):** **CV F1 `0.7363` (Best)**, **Recall `0.9183`**, ROC-AUC `0.9325`, Accuracy `85.51%`.

## Slide 6 — Held-Out Test Results & Error Analysis (~1.5 min, Aishmita)
- **Test Set (`n=209`, `46` At-Risk):** F1 `0.7333`, **Recall `0.9565` (`44/46` caught)**, Precision `0.5946`, ROC-AUC `0.9399`, PR-AUC `0.8358`, Accuracy `84.69%`.
- **Confusion Matrix:** `TN=133, FP=30, FN=2, TP=44`.
- **Error Analysis:** Only `2` False Negatives (one `G1=11` student who collapsed late; one `G1=9` borderline `0.451` probability caught at threshold `0.45`). All `30` False Positives had `G1 <= 10` (median `9.0`) and recovered to pass.

## Slide 7 — Live Streamlit Demo, Docker & Limitations (~1.5 min, Ananta)
- **1-Page Streamlit App (`app/app.py`):** 9 inputs, reliable Demo Presets (`At-Risk`, `Strong`, `Custom`), adjustable alert threshold, exact pass/fail probabilities, plain-English risk flags, feature importance chart, and model metrics expander.
- **Reproducibility & Bonus:** `pytest -v` (`5/5` passing), `Dockerfile` + `docker-compose.yml`.
- **Ethics & Limitations:** Built on 2008 Portuguese data; intended strictly for supportive tutoring, never punitive grading.
