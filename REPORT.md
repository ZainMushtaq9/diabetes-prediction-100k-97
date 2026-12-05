# Diabetes Prediction — 100,000 Patients

## 1. Title

Diabetes Prediction on 100,000 Patients: Honest Metrics for an Imbalanced Clinical Dataset

## 2. Abstract

This project predicts whether a patient has diabetes from age, BMI, blood sugar, HbA1c, smoking history, hypertension and heart disease, on 100,000 patient records. Only 8.5% of the raw data have diabetes, so accuracy alone is a misleading headline: a model that predicts "no diabetes" for everyone scores 91.18% accuracy and catches zero diabetics. The work therefore reports average precision and recall on diabetics next to accuracy, includes a dummy majority classifier in every comparison table, adds three features of its own design, and tunes the decision threshold for F1 on training out-of-fold predictions only. The best model, XGBoost, scores **0.9720 accuracy and 0.9771 ROC-AUC** on the held-out test set of 19,226 patients, with average precision **0.8812** — and, reported just as honestly, diabetic recall of **0.6922**, meaning about 31 in every 100 diabetics are still missed. Two-fold cross-validation on a 15,000-row stratified subsample of the training data agrees closely with the held-out test results, showing no sign of overfitting. This is a statistical pattern-finding exercise on one dataset with no time information; the model spots patterns, it does not diagnose anyone. All numbers come from the executed notebook and `results_summary.csv`.

## 3. Gap

Only 8.5% of these patients have diabetes. That breaks the usual headline number: a model that predicts "no diabetes" for everyone scores 91.5% accuracy and catches zero diabetics. Most work on this dataset still reports accuracy first, and never tunes the decision threshold for the minority class — so the reported score says almost nothing about finding real diabetics. The gap is a report that keeps the accuracy trap visible in plain numbers: a dummy classifier in every table, recall on diabetics next to accuracy, and a threshold tuned for the minority class instead of the default 0.50.

## 4. Innovation

- **Honest headline metrics:** average precision (AUC-PR) and recall on diabetics, reported next to accuracy — with a dummy majority classifier in the table so the accuracy trap stays visible in plain numbers.
- **Three features of my own:** a metabolic risk count (how many of 5 clinical risk flags are raised), HbA1c × glucose, and age × BMI. The risk count alone separates the data sharply: diabetes rate 0.007 at count 0, rising to 0.795 at count 5. All three land in the top features of every tree model.
- **Threshold tuned for F1** on training out-of-fold predictions only (tuned threshold 0.42), then applied to the untouched test set — and both the default and tuned results are reported, so the tuning gain (or lack of it) is visible.

## 5. Methodology

1. **Load** the local file `diabetes_prediction_dataset.csv` (100,000 rows, 9 columns).
2. **Explore** the data: descriptive statistics, target distribution, diabetes rate by smoking history, hypertension and heart disease, missing-value and duplicate checks.
3. **Clean:** drop 3,854 exact duplicate rows and the 18 rows with gender "Other" — 100,000 rows become 96,128. "No Info" smoking history is kept as its own category: not knowing is information too.
4. **Build three features of my own:** `metabolic_risk_count` (hypertension + heart disease + HbA1c ≥ 6.5 + glucose ≥ 140 + BMI ≥ 30), `hba1c_x_glucose` (HbA1c × glucose / 100) and `age_x_bmi` (age × BMI / 100).
5. **Split** 80/20, stratified, seed 42: train 76,902, test 19,226 (1,696 diabetics, 8.82%).
6. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, most-frequent imputation + one-hot encoding for gender and smoking history.
7. **Baseline:** a dummy majority classifier (test accuracy 0.9118, recall 0.0000).
8. **Train** four models: Logistic Regression, Random Forest (300 trees), XGBoost (200 trees, depth 4, learning rate 0.05) and LightGBM (300 trees, learning rate 0.05) — all seed 42.
9. **Validate** with 2-fold stratified cross-validation on a 15,000-row stratified subsample of the training data (accuracy, ROC-AUC, average precision, recall).
10. **Evaluate** on the test set: accuracy, precision, recall on diabetics, F1, ROC-AUC, average precision, classification report, confusion matrices, precision–recall curves, feature importances.
11. **Tune the threshold** for F1 on training out-of-fold predictions only, then apply it to the test set and report both thresholds.
12. **Save** the comparison to `results_summary.csv`.

## 6. Dataset

| Item | Value |
|---|---|
| File | `diabetes_prediction_dataset.csv` — 100,000 rows, 9 columns |
| Columns | gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level, diabetes |
| Target | diabetes (1 = has diabetes, 0 = does not): 8,500 / 91,500 raw (8.5%) |
| Missing values | 0 in every column |
| Exact duplicate rows | 3,854 (removed) |
| Gender | Female 58,552, Male 41,430, Other 18 (dropped) |
| Rows after cleaning | 96,128 (diabetes rate 8.82%) |
| Age | mean 41.89, range 0.08–80 |
| BMI | mean 27.32, range 10.01–95.69 |
| HbA1c | mean 5.53, range 3.5–9.0 |
| Blood glucose | mean 138.06, range 80–300 |
| Smoking history | never 34,395; No Info 32,881; former 9,299; current 9,197; not current 6,359; ever 3,997 |
| Train / test | 76,902 / 19,226 (stratified, seed 42); test diabetics 1,696 |

Diabetes rate by smoking history: former 0.171, ever 0.118, not current 0.109, current 0.103, never 0.097, No Info 0.044. By hypertension: 0.280 with, 0.072 without. By heart disease: 0.323 with, 0.078 without.

![Distributions of age, BMI, HbA1c and glucose by diabetes status](figures/fig-01-distributions-by-diabetes.png)

### Diabetes rate by metabolic risk count (my own feature)

| Risk flags raised | Patients | Diabetes rate |
|---|---|---|
| 0 | 24,466 | 0.007 |
| 1 | 43,014 | 0.033 |
| 2 | 21,219 | 0.153 |
| 3 | 6,044 | 0.435 |
| 4 | 1,273 | 0.719 |
| 5 | 112 | 0.795 |

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Held-out test results (n = 19,226; 1,696 diabetics)

| Model | Accuracy | Precision | Recall (diabetic) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.9720** | **0.9857** | 0.6922 | **0.8133** | **0.9771** | **0.8812** |
| LightGBM | 0.9142 | 0.5078 | **0.8974** | 0.6486 | 0.9767 | 0.8801 |
| Random Forest | 0.9685 | 0.9361 | 0.6904 | 0.7947 | 0.9594 | 0.8540 |
| Logistic Regression | 0.8884 | 0.4341 | 0.8738 | 0.5800 | 0.9608 | 0.8155 |
| Dummy (majority) | 0.9118 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0882 |

**Headline result: XGBoost — accuracy 0.9720, ROC-AUC 0.9771, average precision 0.8812, diabetic recall 0.6922.** The dummy majority classifier scores 0.9118 accuracy — higher than logistic regression's 0.8884 — while catching zero diabetics (recall 0.0000, precision 0.0000, average precision 0.0882, which is exactly the test-set diabetic rate). That row is the whole point of this project: 91% accuracy is free, and it finds nobody.

The trade-off between the top two models is real and worth stating plainly. XGBoost is the best on average precision (0.8812 vs 0.8801) and by far the best on precision (0.9857 — when it says diabetes, it is almost always right), but it catches only 69.22% of diabetics. LightGBM catches 89.74% of diabetics, the highest recall in the table, but at the cost of precision 0.5078 — about half of its diabetes predictions are false alarms — and its overall accuracy falls to 0.9142. Which model is "better" depends on whether a missed diabetic or a false alarm is the more expensive error; on the combined F1 and average-precision measures, XGBoost wins.

### Best model in detail — XGBoost classification report (test set)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No diabetes (0) | 0.9711 | 0.9990 | 0.9848 | 17,530 |
| Diabetes (1) | 0.9857 | 0.6922 | 0.8133 | 1,696 |
| **Accuracy** | | | **0.9720** | **19,226** |
| Macro avg | 0.9784 | 0.8456 | 0.8991 | 19,226 |
| Weighted avg | 0.9724 | 0.9720 | 0.9697 | 19,226 |

XGBoost is near-perfect on the majority class (recall 0.9990 on non-diabetics) and extremely precise on the minority class (precision 0.9857), but its diabetic recall of 0.6922 means 522 of the 1,696 test-set diabetics are missed. That miss rate is the main limitation of the result and is stated here, not hidden behind the 0.972 accuracy.

### Threshold tuning for F1

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Default 0.50 | 0.9720 | 0.9857 | 0.6922 | 0.8133 |
| Tuned 0.42 | 0.9709 | 0.9537 | 0.7046 | 0.8104 |

Tuning on training out-of-fold predictions moves recall from 0.6922 to 0.7046 but costs precision (0.9857 → 0.9537) and F1 (0.8133 → 0.8104) — so the tuned threshold is reported but the default 0.50 remains the better operating point on F1. Confusion matrix at the tuned threshold (rows actual, cols predicted): [[17,472, 58], [501, 1,195]].

![Precision–recall curves, test set](figures/fig-02-precision-recall-curves.png)

![Confusion matrices, all four real models](figures/fig-03-confusion-matrices.png)

### What the models rely on

**Random Forest — top 10 features:** hba1c_x_glucose 0.242, HbA1c_level 0.184, age_x_bmi 0.138, blood_glucose_level 0.119, metabolic_risk_count 0.118, age 0.087, bmi 0.058, hypertension 0.012, smoking_history No Info 0.007, smoking_history never 0.006.

**XGBoost — top 10 features:** metabolic_risk_count 0.274, hba1c_x_glucose 0.253, HbA1c_level 0.198, blood_glucose_level 0.101, age_x_bmi 0.071, hypertension 0.026, smoking_history No Info 0.018, age 0.016, heart_disease 0.015, gender_Female 0.008.

**LightGBM — top 10 features (split counts):** age_x_bmi 2006, bmi 1530, hba1c_x_glucose 1274, age 1114, HbA1c_level 920, blood_glucose_level 750, metabolic_risk_count 221, hypertension 212, gender_Female 188, smoking_history No Info 148.

All three of my own features sit in the top 5 of the Random Forest and XGBoost rankings — the engineered features earn their place.

![Random Forest feature importance (top 10)](figures/fig-04-feature-importance-random-forest.png)

![XGBoost feature importance (top 10)](figures/fig-05-feature-importance-xgboost.png)

![LightGBM feature importance (top 10)](figures/fig-06-feature-importance-lightgbm.png)

## 8. Validation

- **Cross-validation (2-fold, 15,000-row stratified subsample of training data):**

| Model | CV accuracy | CV ROC-AUC | CV avg precision | CV recall (diabetic) |
|---|---|---|---|---|
| XGBoost | 0.9671 | 0.9764 | 0.8765 | 0.6625 |
| LightGBM | 0.9499 | 0.9709 | 0.8593 | 0.7570 |
| Random Forest | 0.9672 | 0.9645 | 0.8553 | 0.6633 |
| Logistic Regression | 0.8871 | 0.9627 | 0.8189 | 0.8836 |
| Dummy (majority) | 0.9089 | 0.5000 | 0.0911 | 0.0000 |

CV and test agree closely for the headline model (XGBoost CV accuracy 0.9671 vs test 0.9720; CV ROC-AUC 0.9764 vs test 0.9771; CV average precision 0.8765 vs test 0.8812), so the test result is not a lucky split. Note the CV ran on a 15,000-row subsample with 2 folds — a deliberately light check; the test set of 19,226 is the real check.

- **Train/test gap:** XGBoost train 0.9712, test 0.9720, gap −0.0008. Logistic Regression gap +0.0024, LightGBM +0.0147, Random Forest +0.0306 (train 0.9992, test 0.9685 — the forest memorises more, and its test score is lower for it). Dummy gap −0.0000.
- **Overfit / underfit verdict:** no overfitting for the headline model. XGBoost's train and test accuracy are within 0.001 of each other, CV agrees with test on all four metrics, and the tuned threshold was chosen on training out-of-fold predictions only, never on the test set. Random Forest shows mild memorisation (train 0.9992) but its test score stays honest at 0.9685.
- **Data quality:** 0 missing values; 3,854 exact duplicate rows removed before the split (duplicates straddling a random split would have inflated scores); the 18 "Other" gender rows dropped as too few to model.

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost, tuned threshold 0.42) live on 3 held-out test rows, chosen by a fixed rule — the first diabetic row and the first two non-diabetic rows in test order:

| # | Predicted | True | P(diabetes) | Verdict |
|---|---|---|---|---|
| 1 (first diabetic test row) | no diabetes (0) | diabetes (1) | 0.045 | WRONG |
| 2 (first non-diabetic test row) | no diabetes (0) | no diabetes (0) | 0.000 | CORRECT |
| 3 (second non-diabetic test row) | no diabetes (0) | no diabetes (0) | 0.077 | CORRECT |

**Correct: 2 / 3.** The miss is the point, not an embarrassment: the first diabetic in test order is missed with a predicted probability of only 0.045, which is exactly what a diabetic recall of 0.6922 looks like on a single row. The demo shows the model's real weakness, not a curated success.

## 10. Future plan

1. **Raise diabetic recall without wrecking precision:** cost-sensitive XGBoost (scale_pos_weight), or a recall floor enforced during threshold selection instead of pure F1.
2. **More folds, full training data for CV:** the 2-fold CV on a 15,000-row subsample was a light check; repeat with 5 folds on the full training set and report fold spreads.
3. **Calibration:** check whether predicted probabilities match observed diabetes rates per decile before anyone uses a probability as a risk score.
4. **Temporal validation:** this data has no time information; with dates, a forward-in-time split would be the honest test.
5. **More features from the same columns:** HbA1c bands (normal / prediabetes / diabetes cut-offs at 5.7 and 6.5), glucose bands, and interactions of smoking history with age.
6. **Fairness checks:** performance by gender and age band, since the model will otherwise be quoted as a single number for everyone.

## 11. References

- Diabetes prediction dataset — 100,000 patient records with age, BMI, HbA1c, blood glucose, smoking history, hypertension, heart disease and diabetes status; shipped here as the local file `diabetes_prediction_dataset.csv`.
- Scikit-learn — LogisticRegression, RandomForestClassifier, DummyClassifier, StratifiedKFold cross-validation, cross_val_predict, classification metrics, precision–recall curves.
- XGBoost — gradient-boosted trees (XGBClassifier).
- LightGBM — gradient-boosted trees (LGBMClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `03-diabetes-100k-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the local CSV file.
- **Files needed in the same folder:** `diabetes_prediction_dataset.csv` (100,000 rows, 9 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, LightGBM. Random seeds are fixed (`random_state=42`) for the split, the models and cross-validation, so a rerun gives the same numbers.
- **Split rule (exact):** after dropping 3,854 duplicate rows and 18 "Other" gender rows (96,128 rows), an 80/20 stratified split, seed 42 — train 76,902, test 19,226 (1,696 diabetics). CV is 2-fold stratified on a 15,000-row stratified subsample of the training data.
- **Expected outputs:** XGBoost test accuracy 0.9720, ROC-AUC 0.9771, average precision 0.8812, diabetic recall 0.6922; dummy baseline 0.9118 accuracy with 0 recall; tuned threshold 0.42 (test F1 0.8104 vs 0.8133 at 0.50); final demo 2/3 correct.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
