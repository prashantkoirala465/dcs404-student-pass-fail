# Student Pass/Fail Early-Warning Predictor

## Detailed Project Report

**Course:** DCS 404 Machine Learning and Artificial Intelligence, Final Project
**Track:** Track A, Supervised Learning (Binary Classification)
**Team:** Aaska Koirala, Aishmita Yonzan, Ananta Khanal and Prashant Koirala
**Repository:** `dcs404-student-pass-fail`

---

## Table of Contents

1. Executive Summary
2. Team Members and Responsibilities
3. Problem Definition
4. Dataset
5. Leakage Control
6. Exploratory Data Analysis
7. Data Cleaning and Preprocessing
8. Modeling Approach
9. Results and Evaluation
10. Threshold Sensitivity Analysis
11. Feature Importance and Error Analysis
12. System Architecture
13. The Web Application
14. Code Structure, Reproducibility, Testing and Docker
15. Compliance with the DCS 404 Project Requirements
16. Limitations and Ethical Considerations
17. Future Work
18. AI Usage Disclosure
19. Project Timeline
20. Suggested Presentation Outline
21. Anticipated Viva Questions
22. References
23. Appendix: Glossary of Metrics and Commands

---

## 1. Executive Summary

We built a machine learning early-warning system that tells a teacher, right after first-term exams, which students are likely to fail the final exam of a course. On a held-out test set of 209 student records, our tuned Random Forest correctly flagged 44 of the 46 students who went on to fail (recall 0.9565), with an F1-score of 0.7333 and a ROC-AUC of 0.9399.

In most schools a struggling student is only noticed when final grades come out, and by then the school year is over. Our system moves that moment forward to the end of Term 1, when there is still a full term left for tutoring, mentoring and counselling.

### What we built

- A clean, leakage-free dataset of 1,044 student records drawn from the public UCI Student Performance dataset, covering Mathematics and Portuguese courses at two Portuguese secondary schools.
- A prediction setup that only uses the 9 pieces of information a teacher actually has after Term 1. The second-term grade (G2) and the final grade (G3) are never used as inputs.
- A group-aware train and test split. Many students appear in both the Math and the Portuguese files, so we kept each student entirely on one side of every split. The training and test sets share zero students.
- A fair comparison of three approaches: a majority-class baseline, a tuned Logistic Regression and a tuned Random Forest, all evaluated with 5-fold group-aware cross-validation.
- A single saved scikit-learn pipeline (preprocessing plus model) in `models/model.joblib`, produced by one command: `python src/train.py`.
- A one-page Streamlit web application where a teacher enters a student's Term-1 details and receives a pass or at-risk prediction, the probability behind it, an adjustable alert threshold and a plain-English explanation of the result.
- Five automated unit tests, a Dockerfile and a docker-compose file for one-command deployment.

### Headline results

| Measure | Majority-class baseline | Selected model (Random Forest) |
| --- | ---: | ---: |
| Cross-validation F1-score | 0.0000 | **0.7363** |
| Cross-validation recall | 0.0000 | **0.9183** |
| Cross-validation accuracy | 0.7796 | 0.8551 |
| Held-out test F1-score | not evaluated | **0.7333** |
| Held-out test recall | not evaluated | **0.9565** (44 of 46 caught) |
| Held-out test precision | not evaluated | 0.5946 |
| Held-out test ROC-AUC | not evaluated | 0.9399 |
| Held-out test accuracy | not evaluated | 0.8469 |

The baseline shows why accuracy alone is misleading for this problem. Because 78% of records pass, a model that predicts "pass" for every student scores 77.96% accuracy while catching not a single failing student. Our models are judged mainly on F1-score and recall, which measure how well they actually find the students who need help.

### Main conclusion

A first-term grade, a student's history of past failures and a handful of behavioural signals are enough to identify almost every student heading for failure, early enough to act. The tool is designed to trigger support, never punishment, and it would need to be re-validated on local data before being used in a real school.

---

## 2. Team Members and Responsibilities

The project was divided so that each of the four members owns a complete stage of the machine learning workflow and can explain it in detail during the viva.

| Member | Area of ownership | Files and artifacts owned |
| --- | --- | --- |
| **Aaska Koirala** | Data acquisition, cleaning, leakage-safe splitting and exploratory data analysis | `scripts/download_data.py`, `src/data.py`, `notebooks/01_eda.ipynb`, `data/README.md` |
| **Aishmita Yonzan** | Baseline, model comparison, cross-validation, threshold analysis and error analysis | `notebooks/02_modeling.ipynb`, ROC and precision-recall curves, confusion matrix, threshold table |
| **Ananta Khanal** | Web application, presentation and final report | `app/app.py`, `docs/week4_idea_slides.md`, `docs/final_report.md` |
| **Prashant Koirala** | Project architecture, preprocessing pipeline, training, inference, testing and containerisation | `src/features.py`, `src/train.py`, `src/predict.py`, `tests/test_pipeline.py`, `Dockerfile`, `docker-compose.yml` |

All four members reviewed the modelling decisions together. As the DCS 404 academic integrity rules require, every member is expected to be able to explain any line of code and any modelling decision in the project, not only their own part.

---

## 3. Problem Definition

We predict, at the end of Term 1, whether a secondary-school student will fail the final exam of a course, so that teachers can arrange support while there is still time to make a difference.

### 3.1 The real-world problem

In a typical school, the final grade (G3) is the first hard signal that a student has failed a course. By that point the year is over, and the only remaining options are repeating the course or sitting a remedial exam. Teachers often sense who is struggling, but with thirty or more students per class and several classes each, some students slip through unnoticed. A simple, consistent early-warning signal helps teachers decide where to spend their limited tutoring time.

### 3.2 Who the system is for and what decision it supports

- **Users:** secondary-school subject teachers, class coordinators and academic counsellors.
- **Decision supported:** which students should be offered extra tutoring, a counsellor check-in or a parent meeting before Term 2 exams.
- **Moment of use:** immediately after first-term grades (G1) are recorded.

### 3.3 Machine learning framing

| Element | Definition |
| --- | --- |
| Project track | Track A: Supervised Learning, binary classification |
| Unit of observation | One row is one student's enrolment in one course (Math or Portuguese) |
| Target variable | `at_risk` = 1 if the final grade G3 is below 10 out of 20 (fail), otherwise 0 (pass) |
| Class balance | 230 at-risk records (22.03%) and 814 passing records (77.97%) |
| Inputs | 9 features that are known at the end of Term 1 (see Section 4.4) |
| Excluded inputs | G2 (second-term grade) and G3 (final grade), because they are not known at prediction time |
| Primary metric | F1-score of the at-risk class |
| Supporting metrics | Recall, precision, ROC-AUC, PR-AUC and accuracy |

The pass mark of 10 out of 20 follows the Portuguese grading system the data comes from.

### 3.4 Why F1-score and recall, and not accuracy

Accuracy rewards a model for agreeing with the majority, and here the majority passes. A model that simply predicts "pass" for every student is right 77.96% of the time in cross-validation, yet it never identifies a single student who will fail. For an early-warning system that model is useless.

The two possible mistakes also carry very different costs:

- **False negative (a failing student predicted to pass):** the student receives no extra help and fails. This is the expensive mistake.
- **False positive (a passing student flagged as at risk):** the student is offered tutoring they did not strictly need. This costs some teacher time but does the student no harm, and it may even help.

Recall measures how many of the truly at-risk students we catch. Precision measures how many of our alerts turn out to be correct. F1-score is the harmonic mean of the two, so a model cannot score well simply by flagging everyone. We therefore select models by cross-validated F1-score and report recall right next to it.

### 3.5 Why this is a new question and not a copied tutorial

The UCI Student Performance dataset is well known, but most published work on it predicts the numeric final grade using all three grades, including G2. That makes the problem far easier and far less useful, because G2 is only known late in the year. Our version deliberately removes G2, combines both subjects into one model, handles students who appear twice, and turns the result into a working tool that a teacher can use. This fits the course rule that well-known datasets are acceptable as long as a new question is asked of them.

---

## 4. Dataset

We use the public Student Performance dataset (UCI Machine Learning Repository #320), which holds 1,044 student-course records with 34 columns, no missing values and no duplicate rows.

### 4.1 Source and licence

| Item | Detail |
| --- | --- |
| Name | Student Performance |
| Repository | UCI Machine Learning Repository, dataset #320 (https://archive.ics.uci.edu/dataset/320/student+performance) |
| Creator | Paulo Cortez, University of Minho, Portugal (2008) |
| Collection method | School reports and student questionnaires from two Portuguese secondary schools (Gabriel Pereira and Mousinho da Silveira) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), which permits reuse and redistribution with attribution |
| Original files | `student-mat.csv` (Mathematics) and `student-por.csv` (Portuguese language) |

Because the licence permits redistribution and the file is small, the frozen data is committed to the repository and cited in both `README.md` and `data/README.md`.

### 4.2 Freezing the data

The course asks teams to download data once and always work from that fixed copy. Our script `scripts/download_data.py` does exactly this:

1. It downloads the official UCI zip archive and also handles the nested `student.zip` file inside it.
2. It reads `student-mat.csv` and `student-por.csv`, which use semicolons as separators.
3. It adds a new `subject` column (`math` or `portuguese`) so the two files can be safely combined.
4. It saves one combined file at `data/raw/student_performance.csv` (119,435 bytes).
5. On later runs it detects the frozen file and skips the download. A `--force` flag re-downloads if ever needed, and a direct CSV fallback URL is tried if the zip download fails.

The frozen file is far below the 50 MB limit the course sets for committed data.

### 4.3 Size and key characteristics

| Characteristic | Value |
| --- | --- |
| Total records | 1,044 |
| Mathematics records | 395 (130 at risk, a 32.91% fail rate) |
| Portuguese records | 649 (100 at risk, a 15.41% fail rate) |
| Columns | 34 (33 original UCI attributes plus `subject`) |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Students appearing in both subjects | 382 pairwise matches, giving 662 unique students |
| Records with a final grade of exactly 0 | 53 |
| Overall at-risk rate | 22.03% |

The 53 records with G3 = 0 deserve a mention. A zero final grade usually means the student did not sit the final exam or dropped out. We keep them in the at-risk class on purpose: from a teacher's point of view, a student who disappears before the final exam is exactly the kind of student an early-warning system should flag.

### 4.4 The nine features used by the model

Out of 33 available attributes we chose 9 that are known at the end of Term 1, easy for a teacher to fill in, and supported by the exploratory analysis.

| Feature | Type | Meaning and range | Why it is included |
| --- | --- | --- | --- |
| `G1` | Numeric | First-term grade, 0 to 20 | The strongest single signal of later performance |
| `failures` | Numeric | Number of past class failures, 0 to 3 | Fail rate rises from 15.0% to 70.0% as this grows |
| `absences` | Numeric | Number of school absences, capped at 40 | A signal of disengagement |
| `studytime` | Numeric | Weekly study time: 1 (under 2 h), 2 (2 to 5 h), 3 (5 to 10 h), 4 (over 10 h) | A signal of effort |
| `goout` | Numeric | Going out with friends, 1 (very low) to 5 (very high) | A lifestyle signal |
| `subject` | Categorical | `math` or `portuguese` | Math fails at more than twice the rate of Portuguese |
| `schoolsup` | Categorical | Receives extra educational support: yes or no | Shows the school has already identified a need |
| `internet` | Categorical | Internet access at home: yes or no | Access to learning resources |
| `higher` | Categorical | Wants to pursue higher education: yes or no | A motivation signal (51.7% fail rate for "no" against 19.3% for "yes") |

We intentionally left out sensitive or hard-to-collect attributes such as family relationship quality, weekday and weekend alcohol consumption, romantic relationships and parents' jobs. They would make the tool more intrusive to use and raise fairness concerns, while the 9 chosen features already carry most of the predictive signal.

---

## 5. Leakage Control

We built safeguards so that our test scores reflect how the model would perform on genuinely new students at the end of Term 1: a strict time cutoff on inputs, a split that never puts the same student on both sides, and preprocessing that is fitted only on training data.

### 5.1 Time cutoff: no information from after Term 1

The dataset contains three grades: G1 (Term 1), G2 (Term 2) and G3 (final). G2 is very strongly correlated with G3, and including it would push our scores up sharply. However, G2 is only known halfway through the year, so a model that depends on it is no longer an early-warning system. We therefore excluded G2 and G3 from `FEATURE_COLUMNS` in `src/data.py`. G3 is used only to create the target label and is then dropped. A unit test checks that neither G2 nor G3 survives the cleaning step.

### 5.2 Students who appear in both subjects

Many students took both Math and Portuguese, so the same person appears twice with the same age, family background, school and home situation. If one record of a student lands in training and the other in testing, the model has effectively already met that student. That makes test results look better than they would be on truly new students.

The dataset has no student ID column. UCI's own documentation identifies shared students by matching 13 attributes: `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery` and `internet`. We used the same 13 attributes to give every record a `student_group` ID.

| Measure | Value |
| --- | --- |
| Pairwise Math and Portuguese matches | 382 |
| Unique student groups | 662 |
| Groups that appear in both subjects | 366 |
| Training set | 835 records from 530 groups |
| Test set | 209 records from 132 groups |
| Groups shared between training and test | **0** |

### 5.3 How the split is made

Both the 80/20 train and test split and the 5-fold cross-validation use scikit-learn's `StratifiedGroupKFold`, with `student_group` as the grouping key and a fixed random seed of 42. This achieves two goals at once:

- **Grouping** keeps every record of a student on one side of every split.
- **Stratification** keeps the at-risk share almost identical in each part: 22.04% in training (184 of 835) and 22.01% in testing (46 of 209).

The split function in `src/data.py` raises an error if any group overlap is ever detected, and a unit test confirms the overlap is zero.

### 5.4 Preprocessing inside the pipeline

The scaler and the encoder live inside the saved pipeline, so during cross-validation they are fitted only on the training folds of each split. Statistics from validation or test data never influence preprocessing. This is the third, quieter form of leakage control in the project.

---

## 6. Exploratory Data Analysis

The analysis in `notebooks/01_eda.ipynb` (owned by Aaska Koirala) shows that the first-term grade is by far the strongest warning sign, followed by past failures, the course subject and motivation for higher education.

### 6.1 Data quality checks

| Check | Result |
| --- | --- |
| Raw shape | 1,044 rows by 34 columns |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Absences: 95th percentile | 16.0 |
| Absences: 99th percentile | 25.57 |
| Absences: maximum | 75 |
| Records with more than 40 absences | 3 (54, 56 and 75) |

### 6.2 Descriptive statistics of the cleaned numeric features

| Statistic | G1 | failures | absences (capped) | studytime | goout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean | 11.21 | 0.26 | 4.37 | 1.97 | 3.16 |
| Standard deviation | 2.98 | 0.66 | 5.70 | 0.83 | 1.15 |
| Minimum | 0 | 0 | 0 | 1 | 1 |
| 25th percentile | 9 | 0 | 0 | 1 | 2 |
| Median | 11 | 0 | 2 | 2 | 3 |
| 75th percentile | 13 | 0 | 6 | 2 | 4 |
| Maximum | 19 | 3 | 40 | 4 | 5 |

Most students have no past failures, few absences and study between two and five hours a week. The distributions of `failures` and `absences` are strongly right-skewed: a small group of students accounts for most of the failures and absences.

### 6.3 Class balance and the subject gap

![Target distribution and fail rate by subject](figures/eda_target_subject.png)

- 814 records pass (77.97%) and 230 are at risk (22.03%). The classes are imbalanced, roughly 3.5 passing records for every at-risk record.
- Math students fail at **32.91%** (130 of 395), more than double the **15.41%** rate in Portuguese (100 of 649).

This gap is the reason `subject` is included as a feature. Without it, the model would treat a G1 of 10 in Math and in Portuguese as equally risky, which the data shows is not true.

### 6.4 First-term grade and past failures

![G1 by outcome and fail rate by past failures](figures/eda_g1_failures.png)

- The median first-term grade is **12.0** for passing students and **8.0** for at-risk students. The two boxes barely overlap, which already suggests G1 alone will separate the classes well.
- The fail rate climbs steeply with past failures:

| Past failures | Fail rate |
| ---: | ---: |
| 0 | 15.0% |
| 1 | 48.3% |
| 2 | 66.7% |
| 3 | 70.0% |

A single past failure more than triples a student's risk. This is one of the clearest and most explainable patterns in the data.

### 6.5 Absences, study time and higher-education plans

![Absences, study time and higher education goal](figures/eda_absences_study_higher.png)

| Weekly study time | Fail rate |
| --- | ---: |
| 1: under 2 hours | 27.4% |
| 2: 2 to 5 hours | 22.1% |
| 3: 5 to 10 hours | 14.2% |
| 4: over 10 hours | 14.5% |

| Plans higher education | Fail rate |
| --- | ---: |
| No | 51.7% |
| Yes | 19.3% |

- Students studying less than two hours a week fail almost twice as often as those studying five or more hours. Above five hours the benefit levels off.
- Students who do not plan to go on to higher education fail at **51.7%**, against **19.3%** for those who do. Motivation clearly matters, even after Term 1.
- At-risk students show more absences on average, with a longer tail of very high absence counts.

### 6.6 Correlations

![Pearson correlation matrix](figures/eda_correlations.png)

| Feature | Correlation with `at_risk` |
| --- | ---: |
| G1 | **-0.6139** |
| failures | **+0.3672** |
| absences | +0.1149 |
| goout | +0.1065 |
| studytime | -0.1086 |

G1 has a strong negative correlation with failing (higher first-term grades mean lower risk). Past failures have a moderate positive correlation. Absences, going out and study time each carry a weaker but consistent signal. None of the numeric features are so strongly correlated with each other that one would be redundant.

### 6.7 Key takeaways from EDA

1. The data is clean (no missing values or duplicates), but it has an imbalanced target, a few extreme absence outliers and hidden duplicate students across subjects. Each of these needs a deliberate decision.
2. G1 and past failures are the dominant signals, which is good news for an early-warning tool because both are known at the end of Term 1.
3. Subject, higher-education plans and study time add meaningful context on top of grades.
4. Because only 22% of records are at risk, we need class weighting and metrics such as F1 and recall instead of plain accuracy.

---

## 7. Data Cleaning and Preprocessing

Cleaning happens in `src/data.py` and preprocessing in `src/features.py`. Both are imported by the training script, the notebooks and the app, so the same logic is used everywhere.

### 7.1 Cleaning steps (`clean_dataset` in `src/data.py`)

| Step | What it does | Why |
| --- | --- | --- |
| 1. Column check | Confirms the 9 features and G3 are present, otherwise raises a clear error | Fails loudly instead of training on the wrong data |
| 2. Drop duplicates | Removes exact duplicate rows (none were found) | A safety net if the data is ever refreshed |
| 3. Assign `student_group` | Groups records by the 13 UCI matching attributes | Enables leakage-free splitting (Section 5) |
| 4. Cap absences | Clips `absences` to the range 0 to 40 | Stops 3 extreme values (54, 56, 75) from distorting scaling while keeping 99.7% of records unchanged |
| 5. Normalise text | Strips spaces and lower-cases categorical values | Makes app inputs such as "Math" and "math" identical |
| 6. Create target | `at_risk` = 1 if G3 < 10, else 0 | Defines the prediction task |
| 7. Select columns | Keeps the 9 features, the group ID and the target; drops G2, G3 and everything else | Enforces the Term-1 time cutoff |

The cleaned dataset (1,044 rows by 11 columns) is saved to `data/processed/cleaned.csv`.

**Why cap and not delete the outliers?** Deleting the three students would throw away genuine high-risk cases. Capping at 40 keeps them in the data as "very high absence" students while preventing a single value of 75 from stretching the scaled range for everyone else.

### 7.2 Preprocessing pipeline (`build_preprocessor` in `src/features.py`)

All transformations live in one scikit-learn `ColumnTransformer` with two branches:

| Branch | Columns | Step 1 | Step 2 |
| --- | --- | --- | --- |
| Numeric | G1, failures, absences, studytime, goout | `SimpleImputer(strategy="median")` | `StandardScaler()` |
| Categorical | subject, schoolsup, internet, higher | `SimpleImputer(strategy="most_frequent")` | `OneHotEncoder(handle_unknown="ignore")` |

After preprocessing, the 9 inputs become 13 model columns: 5 scaled numeric columns and 8 one-hot columns (two for each of the four yes/no or two-value categories).

Some design choices worth explaining:

- **Imputers despite no missing values.** The current dataset has no gaps, but a teacher using the app could, in future versions, leave a field empty. The imputers make the pipeline robust to that at no cost.
- **Scaling.** Logistic Regression is sensitive to feature scale, so standardising puts G1 (0 to 20) and failures (0 to 3) on a comparable footing. Random Forest does not need scaling, but keeping one shared preprocessor makes model comparison fair.
- **`handle_unknown="ignore"`.** If an unexpected category ever reaches the model, it is encoded as all zeros instead of crashing the app.
- **One saved object.** The preprocessor and the chosen model are saved together as one `Pipeline` in `models/model.joblib`. The app never re-implements preprocessing, which removes any risk of the training and serving code drifting apart.

---

## 8. Modeling Approach

We compared a majority-class baseline with two different model families, tuned each with grid search under 5-fold group-aware cross-validation, and selected the winner by cross-validated F1-score.

### 8.1 Experimental setup

| Setting | Value |
| --- | --- |
| Training data | 835 records (530 student groups), 184 at risk |
| Held-out test data | 209 records (132 student groups), 46 at risk, untouched until the very end |
| Cross-validation | 5-fold `StratifiedGroupKFold`, shuffled, `random_state = 42` |
| Tuning method | `GridSearchCV` over the full pipeline |
| Selection metric | Mean cross-validated F1-score (`refit="f1"`) |
| Also recorded | Recall, precision, ROC-AUC, PR-AUC (average precision), accuracy |
| Class imbalance handling | `class_weight="balanced"` for both real models |

### 8.2 The three models

**1. Baseline: `DummyClassifier(strategy="most_frequent")`**
This model always predicts the majority class, "pass". It sets the minimum bar any real model must clear and shows clearly why accuracy is misleading on this data.

**2. Logistic Regression**
A linear model that estimates the log-odds of failing as a weighted sum of the features. It is fast, stable on small datasets and easy to interpret, since each coefficient shows the direction and strength of a feature's effect. It is the natural first real model for a binary classification problem.

**3. Random Forest**
An ensemble of decision trees, each trained on a bootstrap sample of the data with a random subset of features at every split. The final probability is the average across trees. Random Forests can capture non-linear effects and interactions, for example that a G1 of 10 is far riskier for a student with two past failures than for one with none.

### 8.3 Hyperparameter grids

| Model | Hyperparameter | Values searched | Best value |
| --- | --- | --- | --- |
| Logistic Regression | `C` (inverse regularisation strength) | 0.1, 1.0, 10.0 | **1.0** |
| Random Forest | `n_estimators` (number of trees) | 100, 200 | **200** |
| Random Forest | `max_depth` (maximum tree depth) | 4, 6, 8 | **8** |
| Random Forest | `min_samples_leaf` (minimum records per leaf) | 2, 4 | **4** |

This gives 3 candidate settings for Logistic Regression (15 model fits across 5 folds) and 12 candidate settings for Random Forest (60 fits). The grids were kept deliberately small. With only 835 training records, a very large search risks over-fitting to the validation folds themselves.

Limiting `max_depth` and requiring at least 4 records per leaf stops individual trees from memorising specific students, which is a real risk on a dataset this size.

### 8.4 Why `class_weight="balanced"`

With only 22% at-risk records, an unweighted model is pulled towards predicting "pass". Balanced class weights make each at-risk record count roughly 3.5 times as much as a passing record during training. This trades some precision for a large gain in recall, which is exactly the trade-off an early-warning system should make.

---

## 9. Results and Evaluation

Both real models beat the baseline by a wide margin. The Random Forest had the best cross-validated F1-score and was selected, then evaluated once on the untouched test set.

### 9.1 Cross-validation comparison (5-fold `StratifiedGroupKFold`, n = 835)

| Model | Tuned settings | CV F1 | CV Recall | CV Precision | CV ROC-AUC | CV PR-AUC | CV Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (majority class) | `strategy="most_frequent"` | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2204 | 0.7796 |
| Logistic Regression | `C=1.0`, balanced | 0.7262 | 0.8694 | **0.6240** | **0.9401** | **0.8205** | 0.8551 |
| **Random Forest (selected)** | 200 trees, depth 8, leaf 4, balanced | **0.7363** | **0.9183** | 0.6146 | 0.9325 | 0.7624 | 0.8551 |

What this table tells us:

- **The baseline is beaten decisively.** F1 rises from 0.0000 to above 0.72 for both models, and accuracy rises from 77.96% to 85.51%.
- **Random Forest wins on the selection metric.** It has the highest F1 (0.7363) and, more importantly for teachers, the highest recall (0.9183): it catches about 5 percentage points more at-risk students than Logistic Regression in cross-validation.
- **Logistic Regression ranks slightly better.** It has a higher ROC-AUC and PR-AUC, meaning its probability ordering is marginally better, even though at the 0.50 threshold it catches fewer at-risk students.

### 9.2 Fold-to-fold variability

| Model | F1 in each of the 5 folds | Standard deviation |
| --- | --- | ---: |
| Logistic Regression | 0.764, 0.753, 0.698, 0.764, 0.652 | 0.044 |
| Random Forest | 0.731, 0.733, 0.719, 0.796, 0.702 | 0.032 |

The Random Forest is a little more stable across folds. The gap between the two models' mean F1 (0.010) is, however, smaller than the fold-to-fold variation. Honestly stated, **the two models perform at a very similar level**. Random Forest was chosen because it won on our pre-defined selection metric and gave clearly higher recall, not because it is dramatically better.

### 9.3 Held-out test set performance (Random Forest, n = 209, 46 at risk, 163 pass)

| Metric | Score | Meaning in plain words |
| --- | ---: | --- |
| **F1-score** | **0.7333** | Good balance between catching at-risk students and avoiding false alarms |
| **Recall** | **0.9565** | 44 of the 46 students who failed were flagged in Term 1 |
| Precision | 0.5946 | 44 of the 74 alerts were students who really failed |
| ROC-AUC | 0.9399 | A randomly chosen failing student gets a higher risk score than a randomly chosen passing student 94% of the time |
| PR-AUC | 0.8358 | Strong precision-recall trade-off, far above the 0.22 a random model would get |
| Accuracy | 0.8469 | 177 of 209 records classified correctly |

The test scores are very close to the cross-validation scores (F1 0.7333 against 0.7363). This is a good sign that the model was not over-fitted to the training folds and that the group-aware split gives an honest estimate.

### 9.4 Confusion matrix (threshold 0.50)

![Held-out test confusion matrix](figures/modeling_confusion_matrix.png)

| Actual \ Predicted | Predicted Pass | Predicted At-Risk | Total |
| --- | ---: | ---: | ---: |
| **Actual Pass** | 133 (true negative) | 30 (false positive) | 163 |
| **Actual At-Risk** | 2 (false negative) | 44 (true positive) | 46 |
| **Total** | 135 | 74 | 209 |

### 9.5 Per-class performance

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Pass (0) | 0.99 | 0.82 | 0.89 | 163 |
| At-Risk (1) | 0.59 | 0.96 | 0.73 | 46 |
| Macro average | 0.79 | 0.89 | 0.81 | 209 |
| Weighted average | 0.90 | 0.85 | 0.86 | 209 |

When the model says a student will pass, it is right 99% of the time (133 of 135). A teacher can therefore trust a "pass" prediction strongly, and treat an "at-risk" prediction as "worth checking on".

### 9.6 Performance by subject

| Subject | Test records | At risk | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math | 81 | 25 | 0.9600 | 0.6316 | 0.7619 |
| Portuguese | 128 | 21 | 0.9524 | 0.5556 | 0.7018 |

Recall is almost the same in both subjects, so the model does not neglect students in either course. Precision is lower in Portuguese, meaning slightly more false alarms there. This makes sense, because failure is rarer in Portuguese and so a borderline G1 is more often followed by a pass.

### 9.7 ROC and precision-recall curves

![ROC and precision-recall curves](figures/modeling_roc_pr.png)

Both real models produce curves far above the baseline's diagonal. Their curves sit close together, which supports the finding in Section 9.2 that the two models are similarly strong.

### 9.8 An honest note on model selection

For completeness, we also scored the tuned Logistic Regression on the test set after the fact. It reached F1 0.7458, recall 0.9565, precision 0.6111 and ROC-AUC 0.9499, which is slightly higher than the Random Forest on this particular test set. We did **not** switch models on the basis of this result. The test set is meant to be used once, as a final check. Choosing a model by looking at test scores would turn the test set into another validation set and make our reported performance optimistic. Our selection rule (best mean cross-validated F1) was fixed before testing, and we followed it. The small difference between the two models is well within the variation seen across folds.

---

## 10. Threshold Sensitivity Analysis

The model outputs a probability of failing, and a student is flagged when that probability reaches the alert threshold. Moving the threshold lets a school trade more alerts for fewer missed students, depending on how much tutoring capacity it has.

### 10.1 Threshold table (held-out test set, Random Forest)

| Threshold | Precision | Recall | F1 | Accuracy | False positives | False negatives |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.5000 | 0.9783 | 0.6618 | 0.7799 | 45 | 1 |
| 0.35 | 0.5357 | 0.9783 | 0.6923 | 0.8086 | 39 | 1 |
| 0.40 | 0.5625 | 0.9783 | 0.7143 | 0.8278 | 35 | 1 |
| 0.45 | 0.5921 | 0.9783 | **0.7377** | 0.8469 | 31 | 1 |
| **0.50 (default)** | 0.5946 | 0.9565 | 0.7333 | 0.8469 | 30 | 2 |
| 0.55 | 0.6119 | 0.8913 | 0.7257 | 0.8517 | 26 | 5 |
| 0.60 | 0.6290 | 0.8478 | 0.7222 | 0.8565 | 23 | 7 |
| 0.65 | 0.6207 | 0.7826 | 0.6923 | 0.8469 | 22 | 10 |
| 0.70 | 0.6531 | 0.6957 | 0.6737 | 0.8517 | 17 | 14 |

### 10.2 How to read it

- **Lowering the threshold to 0.45** catches one more failing student (45 of 46) at the cost of only one extra false alarm. It gives the best F1 on the test set (0.7377).
- **Going down to 0.30** adds 15 more false alarms but no extra caught students compared with 0.45, so it is not worth it.
- **Raising the threshold to 0.60** cuts false alarms from 30 to 23 but misses 7 failing students instead of 2. This only makes sense if tutoring capacity is very limited.
- **At 0.70** the model misses 14 failing students, almost a third, which defeats the purpose of an early-warning system.

We kept 0.50 as the default because it was decided before looking at the test set, and it already gives 95.65% recall. Choosing 0.45 because it scores best on the test set would be a form of tuning on the test data. Instead, the app gives teachers a threshold slider from 0.20 to 0.80, so each school can pick the trade-off that fits its own capacity.

---

## 11. Feature Importance and Error Analysis

The model relies mostly on the first-term grade and past failures, and its few mistakes are understandable cases rather than random errors.

### 11.1 Global feature importance

The Random Forest's impurity-based importances were added up across the one-hot columns of each original feature (in `get_feature_importances` in `src/predict.py`), so they can be shown in terms a teacher understands.

| Rank | Feature | Importance | Share |
| ---: | --- | ---: | --- |
| 1 | Term-1 grade (G1) | 0.6265 | About 63% |
| 2 | Past failures | 0.1137 | About 11% |
| 3 | Subject | 0.0760 | About 8% |
| 4 | Absences | 0.0519 | About 5% |
| 5 | Higher education goal | 0.0489 | About 5% |
| 6 | Going out frequency | 0.0381 | About 4% |
| 7 | Weekly study time | 0.0193 | About 2% |
| 8 | Home internet | 0.0143 | About 1% |
| 9 | Extra school support | 0.0112 | About 1% |

This ranking matches the EDA almost exactly, which is reassuring. The model is not relying on some strange artefact of the data; it is using the same signals a sensible teacher would. G1 alone accounts for nearly two thirds of the importance, while the remaining features fine-tune the decision for borderline students.

One caution: impurity-based importance shows how much the model uses a feature, not whether that feature causes failure. For example, `schoolsup` ranks low partly because extra support is usually given to students who already have low grades, so it overlaps with G1.

### 11.2 False negatives: the 2 failing students we missed

| Test row | Subject | G1 | Past failures | Absences | Study time | Go out | School support | Predicted fail probability |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 32 | Math | 11 | 0 | 0 | 3 | 3 | no | 0.140 |
| 105 | Portuguese | 9 | 0 | 12 | 1 | 5 | yes | 0.451 |

- **Row 32** looked like a solid student at the end of Term 1: a passing grade, no past failures, no absences and good study time. Something happened later in the year that Term-1 data could not show, such as illness, a family event or loss of motivation. No model based only on Term-1 information can be expected to catch this kind of case.
- **Row 105** was a genuine near miss. Their probability of 0.451 was just below the 0.50 cutoff, and the warning signs were there: a below-pass G1, 12 absences, minimal study and frequent going out. Lowering the threshold to 0.45 catches this student.

### 11.3 False positives: the 30 passing students we flagged

- Every one of the 30 false positives had a first-term grade between 0 and 10, with a median of 9.0 and a maximum of 10. In other words, all of them were failing or right on the borderline after Term 1.
- Many also had past failures, raised absences or no plans for higher education.
- These students improved enough during Terms 2 and 3 to pass in the end.

The ten highest-scoring false positives all had a predicted fail probability between 0.73 and 0.85. For example, one Math student had a G1 of 8, three past failures and low study time, yet still passed.

From a school's point of view, these are not harmful errors. A student with a G1 of 9 is genuinely at risk after Term 1, and offering them tutoring is a reasonable decision even if they would have passed anyway. Some of them may well have passed because they received support.

### 11.4 What the model gets wrong, in summary

1. It cannot see events that happen after Term 1, so a strong Term-1 student who later collapses will be missed.
2. It flags almost every student whose G1 is below 10, including some who recover. This makes it cautious, which suits an early-warning purpose but means about 4 in 10 alerts are students who would have passed.
3. It is slightly less precise in Portuguese, where failure is rarer.

---

## 12. System Architecture

The system is a straight pipeline from raw data to a teacher-facing web page, with one saved model artifact shared by training, testing and the app.

```mermaid
flowchart LR
    A[UCI #320 archive] -->|scripts/download_data.py| B[data/raw/student_performance.csv]
    B -->|src/data.py: clean, group IDs, cap absences, target| C[data/processed/cleaned.csv]
    C -->|StratifiedGroupKFold split| D[Train 835 rows]
    C --> E[Test 209 rows]
    D -->|src/train.py: GridSearchCV with group CV| F[Best pipeline: preprocessor + Random Forest]
    F --> G[models/model.joblib]
    F --> H[models/metrics.json]
    E -->|evaluated once| H
    G --> I[src/predict.py]
    H --> I
    I --> J[app/app.py Streamlit]
    J --> K[Teacher in the browser]
    G --> L[tests/test_pipeline.py]
```

### 12.1 Components and their roles

| Layer | File | Responsibility |
| --- | --- | --- |
| Data acquisition | `scripts/download_data.py` | Download, combine and freeze the raw data |
| Data | `src/data.py` | Load, clean, assign student groups, create target, split |
| Features | `src/features.py` | Build the scaling and encoding `ColumnTransformer` |
| Training | `src/train.py` | Baseline, grid search, model selection, test evaluation, save artifacts |
| Inference | `src/predict.py` | Load the model, predict probabilities, explain risk, compute feature importance |
| Application | `app/app.py` | Teacher-facing one-page web interface |
| Exploration | `notebooks/01_eda.ipynb`, `notebooks/02_modeling.ipynb` | Analysis and visual evidence, importing logic from `src/` |
| Quality | `tests/test_pipeline.py` | Automated checks on cleaning, splitting and predictions |
| Deployment | `Dockerfile`, `docker-compose.yml` | Build and run the full system in a container |

The key design rule, taken from the course guidelines, is that anything the app depends on lives in `src/`. The notebooks and the app import from `src/` and never copy preprocessing code. That is why the same cleaning and preprocessing logic runs during exploration, training, testing and prediction.

---

## 13. The Web Application

The Streamlit app (`app/app.py`, owned by Ananta Khanal) lets a teacher enter one student's Term-1 information and immediately see whether that student is at risk, how confident the model is, and why.

### 13.1 Layout

**Sidebar**
- **Quick Demo Profile** selector: Custom, At-Risk Student (Demo) and Strong Student (Demo).
- **At-Risk Alert Threshold** slider from 0.20 to 0.80 in steps of 0.05 (default 0.50).
- The name of the loaded model and its tuned hyperparameters, read from `models/metrics.json`.

**Left column: student details**
- Course subject (Math or Portuguese)
- First-term grade G1 (slider, 0 to 20)
- Past class failures (0 to 3)
- Number of absences (0 to 40)
- Weekly study time (four plain-English bands)
- Going out with friends (1 to 5)
- Extra school support, internet at home and plans for higher education (yes or no)

**Right column: result**
- A red "At-Risk (Likely to Fail)" or green "On Track to Pass" banner, with a recommended action for at-risk students ("Schedule extra tutoring and teacher check-in before Term 2 exams").
- "Chance of Passing" and "Risk of Failing" as percentages, plus a progress bar.
- **Why This Prediction?** Two lists: factors increasing risk and protective factors.
- A horizontal bar chart of global feature importance.
- An expandable panel with the full cross-validation table, test metrics and confusion matrix.

### 13.2 Demo profiles and their predictions

| Profile | Subject | G1 | Failures | Absences | Study time | Go out | Support | Internet | Higher ed | Fail probability | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| At-Risk Student (Demo) | Math | 6 | 2 | 16 | 1 | 5 | no | no | no | **92.1%** | At-Risk |
| Custom (default) | Math | 11 | 0 | 4 | 2 | 3 | no | yes | yes | 10.9% | On Track |
| Strong Student (Demo) | Portuguese | 15 | 0 | 2 | 3 | 2 | no | yes | yes | **1.6%** | On Track |

These profiles make the live demo quick and reliable. Choosing a profile fills every input at once, and the teacher can then change any single value to see how the risk moves.

### 13.3 How the explanation works

The "Why This Prediction?" lists come from `explain_student_risk` in `src/predict.py`. They are transparent, rule-based flags grounded in the EDA findings, so a teacher can understand them without any machine learning knowledge.

| Feature | Raises risk when | Counts as protective when |
| --- | --- | --- |
| G1 | Below 10 (failing) or 10 to 11 (borderline) | 12 or above |
| Past failures | 1 or more | 0 |
| Subject | Math | Portuguese |
| Absences | 10 or more | 4 or fewer |
| Higher education | Not planned | Planned |
| Study time | Under 2 hours a week | 5 or more hours a week |
| Going out | 4 or 5 out of 5 | (not used) |
| Internet at home | No | (not used) |

These flags describe the student's profile in light of the patterns in the data. They are not a mathematical breakdown of the Random Forest's internal decision. That is a deliberate choice for clarity, and Section 17 suggests SHAP values as a more exact alternative.

### 13.4 Engineering details

- **Model caching.** The model and metrics are loaded once with `@st.cache_resource`, so the page stays fast as inputs change.
- **Reliable presets.** Every input widget is bound to a `st.session_state` key. When a demo profile is chosen, an `on_change` callback overwrites every key before the page re-runs. This fixed an earlier bug where presets stopped working after a manual edit.
- **Graceful failure.** If the model file is missing, the app shows a clear message telling the user to run `python src/train.py`, instead of crashing.

### 13.5 How a teacher would use it

1. After Term 1 grades are recorded, the teacher opens the app.
2. For each student, they enter the 9 values, most of which are already in the school's records.
3. Students flagged at risk are added to a tutoring or counselling list, ordered by their risk percentage.
4. If the school has more tutoring places, the teacher lowers the threshold to catch more borderline students. If places are scarce, they raise it.

**Screenshots for the final submission:** the course requires screenshots in the report. Capture two from the running app: one with the At-Risk demo profile (92.1% risk with risk-increasing factors) and one with the Strong Student profile (1.6% risk with protective factors). Save them to `docs/figures/` and reference them here.

---

## 14. Code Structure, Reproducibility, Testing and Docker

The repository follows the layout recommended in the DCS 404 project guide, and the whole system can be rebuilt from a clean clone with a handful of commands.

### 14.1 Repository layout

```text
dcs404-student-pass-fail/
├── README.md                    Project overview, results and how to run
├── requirements.txt             Python dependencies
├── pytest.ini                   Test configuration
├── Dockerfile                   Container build (data, training, app)
├── docker-compose.yml           One-command run on port 8501
├── scripts/
│   └── download_data.py         Download and freeze UCI #320
├── data/
│   ├── README.md                Source, licence and download instructions
│   ├── raw/student_performance.csv
│   └── processed/cleaned.csv
├── notebooks/
│   ├── 01_eda.ipynb             Exploratory analysis (executed)
│   └── 02_modeling.ipynb        Model comparison and evaluation (executed)
├── src/
│   ├── data.py                  Loading, cleaning, grouping, splitting
│   ├── features.py              Preprocessing pipeline
│   ├── train.py                 Training, tuning, selection, saving
│   └── predict.py               Prediction, explanation, importance
├── models/
│   ├── model.joblib             Saved pipeline (preprocessing + Random Forest)
│   └── metrics.json             Dataset statistics, parameters and scores
├── app/
│   └── app.py                   Streamlit application
├── tests/
│   └── test_pipeline.py         Five unit tests
└── docs/
    ├── figures/                 EDA and evaluation charts
    ├── week4_problem_statement.md
    ├── week4_idea_slides.md
    ├── final_report.md
    ├── viva_guide.md
    └── detailed_project_report.md
```

This layout is the one given in the DCS 404 project guide, which itself follows the spirit of Cookiecutter Data Science: data, exploration, source code, models and the application are kept in separate folders.

### 14.2 Reproducibility

- **Fixed data.** Training always reads the frozen CSV, never a live download.
- **Fixed randomness.** `RANDOM_STATE = 42` is used for the split, the cross-validation folds and both models.
- **One command to train.** `python src/train.py` cleans the data, splits it, runs the baseline and both grid searches, picks the best model, evaluates it on the test set and saves `models/model.joblib` and `models/metrics.json`.
- **Verified.** Re-running `python src/train.py` reproduced exactly the same metrics (test F1 0.7333, confusion matrix 133, 30, 2, 44), and the saved model file came out byte-for-byte identical.
- **Single source of truth.** All numbers shown in the app come from `models/metrics.json`, which is written by the training script, so the app can never display stale or hand-typed results.

### 14.3 Unit tests (`tests/test_pipeline.py`)

| Test | What it checks |
| --- | --- |
| `test_clean_dataset_creates_at_risk_target_and_drops_leakage` | G3 < 10 becomes 1 and G3 ≥ 10 becomes 0; G2 and G3 are removed; output columns are exactly the 9 features, the group and the target |
| `test_clean_dataset_caps_absences` | An absence value of 99 is capped to 40 |
| `test_group_split_has_zero_student_overlap` | No student group appears in both training and test, and no rows are lost |
| `test_prediction_returns_valid_probabilities` | Probabilities lie between 0 and 1 and the pass and fail probabilities add up to 1 |
| `test_extreme_at_risk_beats_strong_student_probability` | A clearly at-risk profile scores higher than a clearly strong one, is flagged at risk, and gets at least three risk flags |

All 5 tests pass (`pytest -q`: 5 passed in about 3 seconds).

### 14.4 Docker

The `Dockerfile` starts from `python:3.11-slim`, installs the requirements, copies the code and data, runs the download script (which reuses the frozen file, so it also works offline) and trains the model during the build. It then starts Streamlit on port 8501. `docker-compose.yml` maps that port, so the whole system starts with:

```bash
docker compose up --build
```

and is then available at http://localhost:8501.

### 14.5 Running locally without Docker

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python src/train.py
pytest -v
streamlit run app/app.py
```

---

## 15. Compliance with the DCS 404 Project Requirements

We checked the project against every requirement on the course project page. The technical requirements are fully met; the remaining items are presentation materials still to finish.

### 15.1 Core requirements

| Requirement | Status | Evidence |
| --- | --- | --- |
| One track chosen | Met | Track A, binary classification |
| Python and scikit-learn | Met | Entire project in Python with scikit-learn |
| Public dataset with source and licence documented | Met | UCI #320, CC BY 4.0, cited in README and `data/README.md` |
| Data frozen | Met | `data/raw/student_performance.csv`, `scripts/download_data.py` |
| Repository under 50 MB per file | Met | Raw data is 119 KB |
| Organised repository, not one notebook | Met | Layout in Section 14.1 |
| Notebooks import from `src/`, no copied preprocessing | Met | Both notebooks and the app import from `src/` |
| Whole pipeline saved with joblib | Met | `models/model.joblib` holds preprocessing and model |
| Application loads the model and predicts | Met | `app/app.py` |
| Dockerfile and docker-compose.yml (recommended) | Met | Both present |
| Not a copied tutorial | Met | New question: early warning without G2, with group-aware splitting |

### 15.2 Weekly deliverables

| Week | Required | Status |
| --- | --- | --- |
| Week 4 | 1-page problem statement with unit of observation, target, prediction-time features and justified metric | Met: `docs/week4_problem_statement.md` |
| Week 4 | Idea presentation of 3 to 5 slides | To finish: the current file is a text outline of the final talk |
| Week 5 | EDA notebook with visuals and written insights, cleaned dataset | Met: `notebooks/01_eda.ipynb`, `data/processed/cleaned.csv` |
| Week 6 | Baseline plus at least two model families with cross-validation, results table | Met: Sections 8 and 9 |
| Week 7 | `python src/train.py` runs end to end and saves the model | Met and verified |
| Week 7 | Confusion matrix, per-class performance and error analysis | Met: Sections 9 and 11 |
| Week 7 | App returns a prediction with its probability | Met |
| Week 8 | Final report of 4 to 6 pages with screenshots | Mostly met: `docs/final_report.md` still needs the two app screenshots |
| Week 8 | 10-minute presentation with a live demo | To prepare: see Section 20 |
| Week 8 | Peer evaluation of at least two other projects | Done in class |
| Week 8 | GitHub repository link | Met |

### 15.3 Grading rubric self-assessment

| Component | Weight | How the project addresses it |
| --- | ---: | --- |
| Problem definition and dataset | 10% | Clear user, decision, target and metric, with documented source and licence |
| EDA and preprocessing | 20% | Quality checks, 4 figure panels, written insights, outlier capping, encoding inside a pipeline |
| Modeling and evaluation | 30% | Baseline beaten, 2 tuned model families, group-aware cross-validation, 6 metrics, threshold and error analysis |
| Code structure and reproducibility | 10% | Course layout, working `train.py`, deterministic results |
| Application and demo | 20% | Working app with probabilities, explanations, threshold control and demo presets |
| Report and presentation | 10% | Final report, this detailed report and an honest limitations section |
| Bonus (up to 5%) | Extra | Docker, explainability in the app and unit tests are all present; a public deployment would add one more |

### 15.4 Items to finish before submission

1. Add two app screenshots to `docs/final_report.md` (Section 6).
2. Build real slide decks: a 3 to 5 slide idea deck and the final 10-minute deck (Section 20 gives a slide-by-slide plan).
3. Run `docker compose up --build` once from a fresh clone to confirm the Docker bonus.
4. State in the README that the repository follows the course's recommended layout.
5. Make sure every member commits their own remaining work (screenshots, slides, report edits), so the commit history reflects the whole team's contribution.
6. Optionally deploy the app publicly (for example on Streamlit Community Cloud) for an extra bonus point.

---

## 16. Limitations and Ethical Considerations

The model works well on the data it was built from, but there are real limits on where and how it should be used.

### 16.1 Technical limitations

- **Old and local data.** The data comes from two Portuguese schools in 2005 to 2006 (published in 2008). Grading practices, teaching methods and student life have changed since, and a Nepali or other school system may behave very differently. The model must be re-trained or at least re-validated on local records before any real use.
- **Small dataset.** With 662 unique students and 230 at-risk records, every percentage point of performance is based on only a few students. The test set contains just 46 at-risk records, so one more or one fewer correct prediction moves recall by about 2 points.
- **Inferred student identity.** Shared students were identified by matching 13 attributes, because the data has no student ID. Two different students with identical profiles would be merged into one group, and a student whose details were recorded inconsistently would be split. This method follows UCI's own documentation, but it is not perfect.
- **Models are statistically tied.** As shown in Section 9.2, Random Forest and Logistic Regression perform within each other's fold-to-fold variation. The choice between them matters much less than the leakage control and feature choices.
- **Probabilities are not calibrated.** Class weighting pushes predicted probabilities upwards for the at-risk class. A "60% risk" should be read as a ranking score, not as a precise chance of failing.
- **Events after Term 1 are invisible.** Illness, family problems or sudden disengagement in Term 2 cannot be predicted from Term-1 data (as false negative row 32 shows).
- **Rule-based explanations.** The in-app "why" flags summarise the student's profile using EDA thresholds. They are not an exact decomposition of the model's internal reasoning.

### 16.2 Ethical considerations

- **Support, never punishment.** Risk scores must only be used to offer help: tutoring, mentoring, counsellor check-ins and parent communication. They must never be used to lower grades, change class placement, restrict opportunities or label students.
- **Self-fulfilling prophecy.** A student who learns they have been labelled "likely to fail" may lose motivation, and a teacher may unconsciously expect less of them. Results should be shared with care and framed as "you have been offered extra support", not "you are predicted to fail".
- **Fairness.** We deliberately excluded sex, age, family background and parents' jobs from the inputs. Even so, the remaining features (such as home internet access) can reflect socio-economic status. Before deployment, error rates should be checked across student groups to make sure no group is systematically over-flagged or missed.
- **Human in the loop.** The model advises; the teacher decides. A teacher who knows a student's situation should always be able to override the prediction.
- **Privacy.** Student data is sensitive. A real deployment would need consent, secure storage, access limited to the relevant staff and compliance with local data protection rules.

---

## 17. Future Work

1. **Validate on local data.** Partner with a school in Nepal to test whether the same features predict failure there, and re-train on local records.
2. **Calibrate probabilities.** Apply Platt scaling or isotonic calibration so the displayed risk percentage matches the real failure rate.
3. **Exact explanations.** Add SHAP values to show precisely how much each feature pushed an individual prediction up or down.
4. **A second checkpoint.** Build a companion model that runs after Term 2 using G2, giving a second, more accurate warning for students the first model missed.
5. **More model families.** Try gradient boosting (for example `HistGradientBoostingClassifier`) and a simple ensemble of Logistic Regression and Random Forest.
6. **Fairness audit.** Report recall and precision separately for each school, sex and address type, and adjust if gaps appear.
7. **Batch mode.** Let teachers upload a whole class as a CSV and download a ranked list of at-risk students, instead of entering students one at a time.
8. **Public deployment.** Host the app on Streamlit Community Cloud or a similar service so it can be demonstrated without a local setup.
9. **Monitoring.** In a real deployment, log predictions and outcomes each year to detect when the model's performance drifts.

---

## 18. AI Usage Disclosure

In line with the DCS 404 academic integrity guidelines, our team used an AI coding assistant during the project. It helped us audit the pipeline for data leakage (which led to the group-aware `StratifiedGroupKFold` design for students who appear in both subjects), add `GridSearchCV` hyperparameter tuning, fix the Streamlit `session_state` preset synchronisation, execute the Jupyter notebooks, check that the documentation matched the actual code outputs, and draft parts of the written reports.

Every modelling choice, result and explanation was reviewed, run and verified by the four team members. Each member can explain the code and the decisions in their own area of ownership as well as the project as a whole.

---

## 19. Project Timeline

| Week | Focus | Main outputs | Lead |
| --- | --- | --- | --- |
| Week 4 | Group formation, topic and problem formulation | Track A chosen, dataset secured, problem statement, idea presentation outline | All members |
| Week 5 | Data understanding and preparation | Frozen dataset, cleaning logic, student grouping, EDA notebook, cleaned dataset | Aaska Koirala |
| Week 6 | Baseline and modeling | Baseline, Logistic Regression and Random Forest, cross-validation results table | Aishmita Yonzan, Prashant Koirala |
| Week 7 | Evaluation, code structuring and application | `src/` modules, reproducible `train.py`, saved pipeline, Streamlit app, tests, Docker, error analysis, report draft | Prashant Koirala, Ananta Khanal, Aishmita Yonzan |
| Week 8 | Final presentation and submission | Final report, slides, live demo, peer evaluation, GitHub link | Ananta Khanal and all members |

---

## 20. Suggested Presentation Outline

A 10-minute talk with 12 slides, about 50 seconds each, with every member presenting the part they own. The live demo is the centrepiece and gets the most time.

| # | Slide title | Key content | Visual | Speaker | Time |
| ---: | --- | --- | --- | --- | ---: |
| 1 | Student Pass/Fail Early-Warning Predictor | Title, course, track, four team members | Title slide | Prashant Koirala | 0:30 |
| 2 | The Problem | Failing students are noticed too late; goal is a warning right after Term 1 for teachers and counsellors | Simple timeline: Term 1 (we predict here) to Term 2 to Final | Prashant Koirala | 0:45 |
| 3 | Dataset | UCI #320, CC BY 4.0, 1,044 records, 395 Math and 649 Portuguese, no missing values | Small facts table | Aaska Koirala | 0:45 |
| 4 | Avoiding Leakage | G2 and G3 excluded; 382 shared students grouped; 0 overlap between 835 training and 209 test records | Diagram of one student's two records kept on the same side | Aaska Koirala | 0:50 |
| 5 | What the Data Shows | Median G1 12 vs 8; fail rate 15% to 70% with past failures; Math 32.9% vs Portuguese 15.4%; higher-ed 19.3% vs 51.7% | `eda_g1_failures.png` and `eda_target_subject.png` | Aaska Koirala | 0:50 |
| 6 | Features and Pipeline | 9 Term-1 features; impute, scale, one-hot encode; one saved pipeline | Pipeline diagram | Prashant Koirala | 0:40 |
| 7 | Why Not Accuracy | Baseline gets 77.96% accuracy but catches 0 failing students; we use F1 and recall | Baseline vs model bar | Aishmita Yonzan | 0:40 |
| 8 | Model Comparison | Cross-validation table: baseline 0.00, Logistic Regression 0.726, Random Forest 0.736 F1; Random Forest recall 0.918 | Results table | Aishmita Yonzan | 0:50 |
| 9 | Test Results | F1 0.733, recall 0.957 (44 of 46 caught), ROC-AUC 0.940; confusion matrix 133, 30, 2, 44 | `modeling_confusion_matrix.png`, `modeling_roc_pr.png` | Aishmita Yonzan | 0:50 |
| 10 | Errors and Thresholds | The 2 missed students explained; false positives all had G1 of 10 or below; threshold table 0.45 to 0.60 | Threshold table excerpt | Aishmita Yonzan | 0:50 |
| 11 | Live Demo | At-Risk demo (92.1%), Strong demo (1.6%), change G1 live, move the threshold slider | The running app | Ananta Khanal | 2:00 |
| 12 | Limitations, Ethics and Next Steps | 2008 Portuguese data; support not punishment; fairness and privacy; next: local validation, SHAP, calibration, deployment | Bullet slide | Ananta Khanal | 0:50 |

Total: about 10 minutes, leaving the questions for the viva.

### Tips for the live demo

1. Start the app before the talk (`streamlit run app/app.py`) and keep the browser tab ready. Have a screen recording as a backup in case of technical problems.
2. Begin with the **At-Risk Student (Demo)** profile: point out the 92.1% risk, the red banner and the list of risk factors.
3. Switch to **Strong Student (Demo)**: 1.6% risk and the protective factors.
4. Switch to **Custom** and slowly lower G1 from 11 to 8 so the audience watches the risk climb and the banner flip.
5. Move the threshold slider to show how a school with more tutoring capacity can catch more borderline students.
6. Finish by opening the metrics panel to show that the numbers in the app match the report.

---

## 21. Anticipated Viva Questions

**Why did you remove G2?**
G2 is the second-term grade, which is only known halfway through the year. Using it would make the model look much better but would make it useless as an early warning after Term 1.

**Why did you group students, and how did you find shared students without an ID?**
Many students appear in both the Math and Portuguese files. If one record is in training and the other in testing, the test score is inflated. We matched students on the 13 attributes that UCI's own documentation uses, then used `StratifiedGroupKFold` so each student stays on one side of every split.

**Why F1 and not accuracy?**
Because 78% of records pass, predicting "pass" for everyone gives 77.96% accuracy while catching no failing students. F1 and recall measure how well we find the students who need help.

**Why choose Random Forest if Logistic Regression did slightly better on the test set?**
We fixed our rule in advance: choose the model with the best cross-validated F1. Random Forest won on that, with clearly higher recall. Switching after seeing test scores would mean tuning on the test set and reporting an optimistic number. Honestly, the two models are statistically very close.

**What does `class_weight="balanced"` do?**
It makes each at-risk record count about 3.5 times as much as a passing record during training, so the model does not simply favour the majority class. This raises recall.

**Why cap absences at 40 instead of removing the outliers?**
Only 3 records exceed 40. Removing them would discard real high-risk students; capping keeps them as "very high absence" while preventing one extreme value from distorting scaling.

**Why save the whole pipeline and not just the model?**
The scaler and encoder are part of the model. Saving them together guarantees the app transforms inputs exactly as during training, so there is no mismatch between training and serving.

**How does the app explain a prediction?**
It shows rule-based flags drawn from the EDA findings (for example a G1 below 10, past failures or more than 10 absences), plus the model's global feature importance chart.

**What would you change with more time?**
Validate on local Nepali school data, calibrate the probabilities, add SHAP explanations, run a fairness audit and deploy the app publicly.

**Could this harm students?**
Yes, if misused. That is why it must only trigger support, keep a teacher in the loop, avoid labelling students and protect their privacy.

---

## 22. References

1. Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/320/student+performance (CC BY 4.0).
2. Cortez, P. and Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. In *Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008)*, pp. 5 to 12, Porto, Portugal.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825 to 2830.
4. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5 to 32.
5. Streamlit documentation. https://docs.streamlit.io
6. DCS 404 Final Project guidelines. https://dcs.regmiaayush.com.np/DCS404/project/00_final_project/

---

## 23. Appendix: Glossary of Metrics and Commands

### Metrics

| Term | Definition | Our test value |
| --- | --- | ---: |
| True positive (TP) | At-risk student correctly flagged | 44 |
| False positive (FP) | Passing student wrongly flagged | 30 |
| False negative (FN) | At-risk student missed | 2 |
| True negative (TN) | Passing student correctly left alone | 133 |
| Accuracy | (TP + TN) / all records | 0.8469 |
| Precision | TP / (TP + FP): how many alerts are correct | 0.5946 |
| Recall | TP / (TP + FN): how many at-risk students are caught | 0.9565 |
| F1-score | Harmonic mean of precision and recall | 0.7333 |
| ROC-AUC | Probability that a random at-risk student is ranked above a random passing student | 0.9399 |
| PR-AUC | Area under the precision-recall curve; random guessing gives about 0.22 here | 0.8358 |

### Commands

| Task | Command |
| --- | --- |
| Install dependencies | `pip install -r requirements.txt` |
| Download and freeze data | `python scripts/download_data.py` |
| Clean data only | `python src/data.py` |
| Train, evaluate and save the model | `python src/train.py` |
| Run the tests | `pytest -v` |
| Start the app | `streamlit run app/app.py` |
| Run everything in Docker | `docker compose up --build` |
