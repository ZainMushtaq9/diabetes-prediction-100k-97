# Diabetes Prediction — 100,000-Row Dataset, Random Forest (97%)

Repo 03 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation. Per the user's rule for this repo, the notebook
contains **code cells only — no markdown cells**.

Training and results are identical to the checked baseline (same split, seed 42,
same preprocessing, same Random Forest model and tuned version). Only the
variable names were renamed consistently throughout the notebook, and 30 EDA
cells (EDA 1–30) were added. Logistic Regression and k-NN were added as
comparison baselines only (the source had Random Forest only); they do not
change the main results.

- **Source notebook:** https://www.kaggle.com/code/chesellejanroldan/random-forest-97-accuracy-feature-importance?scriptVersionId=134948927
- **Source author:** Cheselle Jan Roldan — published 2023-06-26 — License: Apache 2.0
- **Dataset:** Diabetes Prediction Dataset (Kaggle `iammustafatz/diabetes-prediction-dataset`) — 100,000 rows, 8 features, target `diabetes` (0 = non-diabetic, 1 = diabetic); 91.5% non-diabetic, 8.5% diabetic
- **Notebook:** `diabetes-prediction-100k-97.ipynb` (54 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=19,226, seed 42)

The downloaded source file has no stored outputs, so the only source claim is
the "97%" in the notebook title. The tuned Random Forest reproduces it
(0.9718). But read the dummy baseline first: predicting "non-diabetic" for
everyone already scores **0.9118**, because 91.18% of the cleaned data is
non-diabetic. The model's real gain over doing nothing is 6 points of
accuracy — and its recall for the diabetic class is only **0.68**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (majority class) | 0.9118 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest (default) | 0.9694 | 0.9410 | 0.6963 | 0.8004 | 0.9576 |
| Random Forest (tuned, source best) | **0.9718** | 1.0000 | 0.6798 | 0.8094 | 0.9512 |
| Logistic Regression | 0.9581 | 0.8543 | 0.6327 | 0.7270 | 0.9593 |
| k-NN (k=5) | 0.9590 | 0.8726 | 0.6262 | 0.7291 | 0.9031 |

5-fold CV (training set): Random Forest F1 0.7918, Logistic Regression F1 0.7294,
k-NN (k=5) F1 0.7335. 10-fold CV (source method, full data): Random Forest
accuracy 0.9684. Strongest features: HbA1c_level (0.388), then
blood_glucose_level (0.325).

![Target balance](outputs/figures/eda05_target_balance.png)

![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)

![HbA1c by diabetes](outputs/figures/eda18_hba1c_box_by_diabetes.png)

![Diabetes rate by blood glucose band](outputs/figures/eda27_glucose_bands.png)

![Confusion matrices](outputs/figures/confusion_matrices.png)

![ROC curves](outputs/figures/roc_curves.png)

![Feature importance](outputs/figures/feature_importance.png)

![Learning curve](outputs/figures/learning_curve_rf.png)

## What's inside

- `diabetes-prediction-100k-97.ipynb` — clean notebook: 30 EDA cells (EDA 1–EDA 30, code only),
  preprocessing, Random Forest + tuning, comparison baselines, validation (CV, confusion matrices, ROC, classification reports, MAE, fairness check)
- `data/diabetes_prediction_dataset.csv` — dataset (100,000 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 27 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 03-diabetes-prediction-100k-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  diabetes-prediction-100k-97.ipynb \
  --output diabetes-prediction-100k-97.ipynb \
  --ExecutePreprocessor.timeout=1800
```

Runs in about 24 minutes on 4 CPUs (most of it is the RandomizedSearchCV
tuning, the 10-fold CV, the MAE pipeline and the learning curve) and
regenerates `outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by Cheselle Jan Roldan, Apache 2.0:
https://www.kaggle.com/code/chesellejanroldan/random-forest-97-accuracy-feature-importance?scriptVersionId=134948927

Dataset: Diabetes Prediction Dataset, Kaggle
`iammustafatz/diabetes-prediction-dataset` (license as reported by Kaggle:
copyright-authors).

This reproduction is released under the same Apache 2.0 terms as the source
notebook. Please credit the original author when reusing it. This is a
learning notebook, not a medical diagnosis tool.
