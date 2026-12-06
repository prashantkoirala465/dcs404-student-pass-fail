# Week 4 Deliverable: Problem Statement (1 Page)

**Project Title:** Student Exam Pass/Fail Early-Warning Predictor  
**Course:** DCS 404 — Machine Learning and Artificial Intelligence (Track A: Supervised Learning)  
**Team:** Prashant Koirala, Aaska Koirala, Aishmita Yonzan, Ananta Khanal  

---

## 1. Problem & Target User
High-school teachers often realize a student is going to fail only when final exam results arrive—too late to intervene. This project builds a simple early-warning tool for teachers and academic coordinators that predicts whether a student is **At-Risk of Failing** (`Final Grade < 10/20`) immediately after first-term exams (`G1`), so extra tutoring can be arranged in time.

## 2. Unit of Observation & Target Variable
- **Unit of observation:** One row equals one student's course enrollment record (`Math` or `Portuguese`), keyed by a shared `student_group` ID across subjects so the same student never appears in both training and test splits.
- **Target variable:** Binary `at_risk` derived from the final grade `G3` (0–20 scale):
  - `1` = At-Risk / Failing (`G3 < 10`) — `230` records (`22.03%`)
  - `0` = On Track to Pass (`G3 >= 10`) — `814` records (`77.97%`)

## 3. Prediction-Time Features (Zero Leakage)
To keep predictions realistic right after Term 1, second-term grade (`G2`) and final grade (`G3`) are excluded. The model uses **9 everyday features** available after Term 1:
1. `G1` — First-term grade (0–20)
2. `failures` — Number of past class failures (0–3)
3. `absences` — Number of school absences (capped at 40; 99th percentile `25.57`, max `75`)
4. `studytime` — Weekly study time (`1` = <2h to `4` = >10h)
5. `goout` — Frequency of going out with friends (`1`–`5`)
6. `subject` — Course subject (`math` or `portuguese`, capturing the `32.91%` vs. `15.41%` fail-rate gap)
7. `schoolsup` — Extra school educational support (`yes`/`no`)
8. `internet` — Internet access at home (`yes`/`no`)
9. `higher` — Plans to pursue higher education (`yes`/`no`)

## 4. Evaluation Metric & Justification
Because `77.97%` of student records pass, a naive majority-class `DummyClassifier` baseline achieves `77.96%` CV accuracy while catching **0%** of failing students (`F1 = 0.0000`, `Recall = 0.0000`). Because missing a failing student (False Negative) is more costly than offering optional tutoring to a borderline passing student (False Positive), we evaluate models using **F1-Score** as our primary selection metric, alongside **Recall**, **Precision**, **ROC-AUC**, and **PR-AUC**.

## 5. Dataset Source & License
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository (#320), `1,044` combined student records (`395` Math + `649` Portuguese, `382` pairwise demographic matches across `662` unique `student_group` IDs), licensed under **CC BY 4.0**. Frozen locally in `data/raw/student_performance.csv` (`119,435` bytes).
