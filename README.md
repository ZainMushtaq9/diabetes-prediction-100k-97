# Diabetes Prediction — 100,000 Patients

Predict diabetes from routine clinical measurements for 100,000 patients, with honest metrics for an imbalanced problem: only 8.5% of patients have diabetes, so a model that predicts "no diabetes" for everyone scores 91.5% accuracy and catches zero diabetics.

## Results

| Model | Accuracy | Precision | Recall (diabetic) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.9720** | **0.9857** | 0.6922 | **0.8133** | **0.9771** | **0.8812** |
| LightGBM | 0.9142 | 0.5078 | **0.8974** | 0.6486 | 0.9767 | 0.8801 |
| Random Forest | 0.9685 | 0.9361 | 0.6904 | 0.7947 | 0.9594 | 0.8540 |
| Logistic Regression | 0.8884 | 0.4341 | 0.8738 | 0.5800 | 0.9608 | 0.8155 |
| Dummy (majority) | 0.9118 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0882 |

- Test set: **19,226 held-out patients** (1,696 diabetics, 8.82%).
- Best model by average precision: **XGBoost** — 2-fold CV accuracy 0.9671, test accuracy 0.9720, ROC-AUC 0.9771.
- Honest limit, stated plainly: diabetic recall is 0.6922 — 522 of 1,696 test-set diabetics are missed. LightGBM catches more (recall 0.8974) but at precision 0.5078, about half false alarms.
- Train/test gap for XGBoost is −0.0008 (train 0.9712, test 0.9720): no overfitting.
- Final live demo in the notebook: **2/3 CORRECT** — the first diabetic test row is missed (P = 0.045), which is exactly what a 0.6922 recall looks like on a single row.

## Data

`diabetes_prediction_dataset.csv` — 100,000 patients, 9 columns (gender, age, hypertension, heart disease, smoking history, BMI, HbA1c, blood glucose, diabetes). 0 missing values; 3,854 exact duplicate rows removed and 18 "Other" gender rows dropped, leaving 96,128 rows. Three features of my own design are added: metabolic risk count (diabetes rate 0.007 at 0 flags, 0.795 at 5), HbA1c × glucose, and age × BMI — all three land in the top features of every tree model.

![Distributions of age, BMI, HbA1c and glucose by diabetes status](figures/fig-01-distributions-by-diabetes.png)

![Precision–recall curves, test set](figures/fig-02-precision-recall-curves.png)

![Confusion matrices, all four real models](figures/fig-03-confusion-matrices.png)

![XGBoost feature importance (top 10)](figures/fig-05-feature-importance-xgboost.png)

## Files

- `03-diabetes-100k-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors). Loads the local CSV file, builds three features of its own, trains four models, validates and tunes the decision threshold.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: distributions by diabetes status, precision–recall curves, confusion matrices, feature importances (Random Forest, XGBoost, LightGBM).

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost and LightGBM. Place `diabetes_prediction_dataset.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
