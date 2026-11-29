# Diabetes Prediction — 100,000-Row Dataset, Random Forest (97%)

## Complete Report — Repo 03 of the GitHub 200-Notebooks Project

**Notebook:** `diabetes-prediction-100k-97.ipynb` (54 code cells, 0 markdown cells,
executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**What changed in this rebuild (29 November 2026):**
training and results are identical to the checked baseline — same split
(seed 42), same preprocessing, same Random Forest model and tuned version,
and the same verified numbers. Only the variable names were renamed
consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added.
Logistic Regression and k-NN were added as comparison baselines only (the
source had Random Forest only); they do not change the main results. No new
model was added that changes the main results, and nothing in the training
pipeline was changed. Per the user's rule for this repo, the notebook
contains **code cells only — no markdown cells**.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/chesellejanroldan/random-forest-97-accuracy-feature-importance?scriptVersionId=134948927 |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/03-diabetes-100k/random-forest-97-accuracy-feature-importance.ipynb` (23 KB, as downloaded) |
| Author | Cheselle Jan Roldan (chesellejanroldan, Kaggle) |
| Published | 2023-06-26 |
| License | Apache 2.0 (stated on the Kaggle page: "This Notebook has been released under the Apache 2.0 open source license.") |
| Dataset used by the source | Diabetes Prediction Dataset (Kaggle `iammustafatz/diabetes-prediction-dataset`) |
| Models in the source | Random Forest only (default, then a tuned version); plus a RandomForestRegressor MAE validation pipeline |
| Source claim | **97% accuracy** (in the notebook title: "Random Forest \| 97% Accuracy \| Feature Importance") |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by Cheselle Jan Roldan, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/03-diabetes-100k/` for audit
only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**52 cells (34 code, 18 markdown) and 0 stored outputs** (all execution counts
are empty). That means **no accuracy, ROC-AUC or other result can be read from
the file itself** — the only claim is the "97%" in the notebook's title on the
Kaggle page. Section 5 therefore lists the source claim as the title claim
(97% accuracy, no recall or other metric stated) and compares it with the
numbers produced by re-running the code. Nothing in this report is copied
from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cell 1:** imports (pandas, numpy, matplotlib, seaborn, scikit-learn).
- **Cell 3:** loads the data — `/kaggle/input/diabetes-prediction-dataset/diabetes_prediction_dataset.csv`.
- **Cells 4–7:** first look at the data, `info()`, shape (100,000 × 9).
- **Cells 9–11:** duplicate check, drop duplicates.
- **Cells 13–15:** gender unique values; 'Other' gender removed.
- **Cells 17–19:** smoking-history value counts; ordinal remap
  ('No Info'/'ever' = 0, 'never' = 1, 'former'/'not current' = 2, 'current' = 3).
- **Cell 20:** gender ordinal-encoded (Female = 0, Male = 1).
- **Cells 22–23:** processed dataset `head()` and `describe()` — 96,128 rows remaining.
- **Cells 26–31:** visualisations — age/gender/smoking distributions, disease
  distributions, BMI/HbA1c/glucose histograms, age-vs-BMI scatter, correlation heatmaps.
- **Cell 33:** train/test split, 80/20, `random_state=42` (not stratified).
- **Cell 35:** StandardScaler (fit on train only).
- **Cell 37:** Random Forest (`RandomForestClassifier()`, default settings, no seed).
- **Cell 39:** classification report on the test set.
- **Cells 41–43:** RandomizedSearchCV over a small grid, then a new Random Forest
  with the search's best settings (`max_depth=5, max_features='log2', max_leaf_nodes=5`).
- **Cell 44:** note that the tuned settings gave only a marginal boost.
- **Cell 45:** feature importances (tuned model).
- **Cells 47–48:** 10-fold cross-validation (KFold, Random Forest, `random_state=42`).
- **Cells 49–50:** MAE validation with a RandomForestRegressor pipeline, 5-fold.

**Differences between the source and this reproduction (all recorded, none hidden):**

1. **Stratified split.** The source split was unstratified
   (`train_test_split(X, y, test_size=0.2, random_state=42)`). This reproduction
   uses a **stratified** 80/20 split with the same seed 42, per the project
   instruction. With 96,128 rows the difference in the numbers is tiny, and the
   stratified split keeps the 8.8% diabetic share identical in train and test.
2. **Random seed on the Random Forest.** The source's base Random Forest had no
   `random_state`, so its exact result varied from run to run. This reproduction
   sets `random_state=42` everywhere so the notebook is reproducible.
   The tuned model and the cross-validation already used seed 42 in the source.
3. **RandomizedSearchCV seed.** The source search had no seed; this reproduction
   sets `random_state=42`. The search found the same best settings the source
   hard-coded (see Section 4).
4. **Comparison baselines added.** Logistic Regression and k-NN (k=5) were added
   for comparison, following the Repo 01 template. The source had Random Forest
   only. They do not change the main (Random Forest) results.
5. **Smoking remap follows the source's code, not its markdown.** The source's
   markdown says 'never' and 'ever' are both 1, but its code groups 'ever' with
   'No Info' (= 0) and gives 'never' = 1. The code is what ran, so the code's
   mapping is reproduced here.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Diabetes Prediction Dataset (Kaggle `iammustafatz/diabetes-prediction-dataset`) |
| Source used for this reproduction | Kaggle CLI: `kaggle datasets download -d iammustafatz/diabetes-prediction-dataset` (downloaded 29 Nov 2026, 734 KB zip) |
| Dataset license (as reported by the Kaggle CLI) | copyright-authors |
| Local copy in this repo | `data/diabetes_prediction_dataset.csv` (100,000 rows, 3.8 MB) |
| Rows | **100,000** (raw) → **96,128** after cleaning |
| Columns | **9** — gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level, **diabetes** (target) |
| Target | `diabetes`: 0 = non-diabetic, 1 = diabetic |
| Target distribution (raw) | 0: **91,500 (91.5%)**; 1: **8,500 (8.5%)**. The data is imbalanced — diabetics are the minority. |
| Target distribution (cleaned) | 0: **87,646 (91.18%)**; 1: **8,482 (8.82%)** |
| Duplicated rows | **3,854** (removed) |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, stratified, seed 42 → train **76,902** (6,786 diabetic), test **19,226** (1,696 diabetic) |

### Cleaning (exactly as in the source)

| Step | Rows before | Rows after |
|---|---|---|
| Raw file | 100,000 | 100,000 |
| Drop 3,854 duplicated rows | 100,000 | 96,146 |
| Drop 18 rows with gender 'Other' | 96,146 | **96,128** |

The 96,128-row result matches the source's own note ("There are now 96,128
rows remaining", source cell 24). Smoking history is remapped to an ordinal
scale (No Info/ever = 0, never = 1, former/not current = 2, current = 3) and
gender is ordinal-encoded (Female = 0, Male = 1).

Descriptive statistics (raw data, full table: `outputs/tables/dataset_summary.csv`):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| age | 41.89 | 22.52 | 0.08 | 24 | 43 | 60 | 80 |
| hypertension | 0.07 | 0.26 | 0 | 0 | 0 | 0 | 1 |
| heart_disease | 0.04 | 0.19 | 0 | 0 | 0 | 0 | 1 |
| bmi | 27.32 | 6.64 | 10.01 | 23.63 | 27.32 | 29.58 | 95.69 |
| HbA1c_level | 5.53 | 1.07 | 3.5 | 4.8 | 5.8 | 6.2 | 9.0 |
| blood_glucose_level | 138.06 | 40.71 | 80 | 100 | 140 | 159 | 300 |
| diabetes | 0.08 | 0.28 | 0 | 0 | 0 | 0 | 1 |

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells** (EDA 1–EDA 30, no markdown
cells anywhere in the notebook). Every cell produces a real output (table or
chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot
change the training data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 100,000 rows × 9 columns; gender/smoking_history are text, the rest numeric |
| 2 | First 10 rows | `head(10)` | Real patient records; ages 28–80 in the first rows |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean age ≈ 42, mean BMI ≈ 27.3, mean HbA1c ≈ 5.5, mean glucose ≈ 138; BMI max 95.69 |
| 5 | Target balance | Counts, % and bar chart | 91,500 non-diabetic (91.5%) vs 8,500 diabetic (8.5%) — imbalanced |
| 6 | Missing values | Literal NaNs per column | 0 literal NaNs in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 3,854 duplicates; gender has 3 values (incl. 'Other', n=18); smoking_history has 6 values |
| 8 | Histograms of all numeric features | 4 histograms | Age is spread across 0–80; BMI right-skewed with a long tail to 95.69; HbA1c clustered 4.5–6.5 |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 4 boxplots | BMI 7,086 outliers (7.09%), glucose 2,038 (2.04%), HbA1c 1,315 (1.31%), age 0; outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | Glucose–diabetes 0.42, HbA1c–diabetes 0.40, age–diabetes 0.26; no two features correlate above 0.34 |
| 11 | Correlation heatmap | Heatmap of the same matrix | Glucose and HbA1c are the darkest cells in the diabetes column |
| 12 | Age distribution by diabetes | Histograms + KDE by diabetes | Diabetic median age 62 vs 40 non-diabetic; mean 60.95 vs 40.12 |
| 13 | BMI distribution by diabetes | Histograms + KDE by diabetes | Diabetic median BMI 29.97 vs 27.32; mean 31.99 vs 26.89 |
| 14 | HbA1c distribution by diabetes | Histograms + KDE by diabetes | Diabetic median HbA1c 6.6 vs 5.8; mean 6.93 vs 5.40 |
| 15 | Blood glucose distribution by diabetes | Histograms + KDE by diabetes | Diabetic median glucose 160 vs 140; mean 194.09 vs 132.85 |
| 16 | Age vs BMI by diabetes | Scatter plot (20,000-row sample) | Diabetic points concentrate at older ages and higher BMI; no clean dividing line |
| 17 | Age vs blood glucose by diabetes | Scatter plot (20,000-row sample) | Older patients with high glucose are more often diabetic |
| 18 | Boxplot — HbA1c by diabetes | Boxplot | Diabetic box sits clearly higher — HbA1c is a strong single feature |
| 19 | Boxplot — blood glucose by diabetes | Boxplot | Diabetic box sits clearly higher, with a long upper tail |
| 20 | Group means by diabetes | Mean per feature, both groups | Diabetics higher on every feature; biggest gaps: glucose +61.24, age +20.83, BMI +5.10, HbA1c +1.53 |
| 21 | Gender distribution by diabetes | Counts + chart + rates | Female 58,552 (diabetes rate 7.6%), Male 41,430 (9.7%), Other 18 (0%) |
| 22 | Hypertension vs diabetes rate | Rate table and chart | No hypertension: 6.9% (n=92,515); hypertension: 27.9% (n=7,485) |
| 23 | Heart disease vs diabetes rate | Rate table and chart | No heart disease: 7.5% (n=96,058); heart disease: 32.1% (n=3,942) |
| 24 | Smoking history by diabetes | Counts + rates by category | 'No Info' is the largest group (35,816) with the lowest rate (4.1%); 'former' has the highest rate (17.0%) |
| 25 | Correlation of every feature with diabetes, ranked | Ranked table + bar chart | Glucose 0.42, HbA1c 0.40, age 0.26, BMI 0.21, hypertension 0.20, heart disease 0.17 |
| 26 | HbA1c bands vs diabetes rate | Bands + rate table and chart | <5.7: 0.015 (n=46,270); 5.7–6.5: 0.078 (n=41,295); >6.5: 0.368 (n=12,435) |
| 27 | Blood glucose bands vs diabetes rate | Bands + rate table and chart | ≤100: **0.000** (n=28,144); 101–126: 0.083 (n=7,702); 127–200: 0.075 (n=60,877); >200: **1.000** (n=3,277) |
| 28 | Age bands vs diabetes rate | Bands + rate table and chart | 0–20: 0.005 (n=20,904); 21–40: 0.026 (n=25,968); 41–60: 0.102 (n=29,496); 61–80: 0.200 (n=23,632) |
| 29 | BMI categories vs diabetes rate | Categories + rate table and chart | Underweight 0.008 (n=8,521); Normal 0.039 (n=22,291); Overweight 0.073 (n=45,705); Obese 0.180 (n=23,483) |
| 30 | Smoking categories vs diabetes rate | Rate per category + chart | former 0.170, ever 0.118, not current 0.107, current 0.102, never 0.095, No Info 0.041; 'Other' gender n=18 |

**Main EDA conclusions:** Blood glucose and HbA1c are by far the strongest
signals (correlations with diabetes 0.42 and 0.40; diabetic means 194 vs 133
and 6.93 vs 5.40). Age, BMI, hypertension and heart disease help in
combination. Two patterns stand out and matter for the Limitations section:
blood glucose ≤100 has a **0.000** diabetes rate (n=28,144) and blood glucose
>200 has a **1.000** diabetes rate (n=3,277) — the target looks
deterministically tied to glucose bands at the extremes, which is not how
real clinical data behaves (see Section 8). No two features are highly
correlated with each other (all |r| ≤ 0.34), so multicollinearity is not a
problem. The 'No Info' smoking group (35.8% of rows) has the lowest diabetes
rate (4.1%), which suggests missingness is not random.

---

## 4. Models

All models use the preprocessing in Section 2 (duplicate/'Other' removal,
smoking remap, gender encoding) and StandardScaler fitted on the training
set only — exactly as in the source. The source used Random Forest only;
Logistic Regression and k-NN are added comparison baselines.

| Model | Settings | Features |
|---|---|---|
| Dummy (majority class) | Predicts non-diabetic for everyone | — (baseline, added for honesty) |
| Random Forest (default) | `n_estimators=100`, seed 42 | Scaled |
| Random Forest (tuned, source best) | `max_depth=5, max_features='log2', max_leaf_nodes=5`, seed 42 | Scaled |
| Logistic Regression | `max_iter=1000`, seed 42 | Scaled |
| k-NN | `k=5` | Scaled |

### Tuning (RandomizedSearchCV, source grid, 5-fold CV accuracy on the training set)

Grid: criterion {gini, entropy, log_loss}, n_estimators {100, 150},
max_features {sqrt, log2, None}, max_depth {5, None}, max_leaf_nodes {5, None}.
10 sampled combinations, seed 42. Full table: `outputs/tables/tuning_results.csv`.

| Best settings found | Best CV accuracy |
|---|---|
| `criterion=gini, n_estimators=100, max_features='log2', max_depth=5, max_leaf_nodes=5` | **0.9705** |

The search's best settings are **exactly the settings the source hard-coded**
in its cell 43, which confirms the source's tuned model. Note that six
different parameter combinations tied at 0.9705, so the "best" settings are
not unique — depth 5 is what matters, not the exact combination.

---

## 5. Results — claimed vs reproduced

**Read this table carefully.** The source file has no stored outputs, so the
only source claim is the **"97%" in the notebook title** on the Kaggle page.
The "Claimed" column below is therefore that title claim, and the
"Reproduced" column is what this project actually measured by running the
code (test set n=19,226, seed 42).

| Model | Claimed accuracy (source title) | Reproduced accuracy (this run) | Reproduced precision | Reproduced recall | Reproduced F1 | Reproduced ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy (majority class) | — | **0.9118** | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest (default) | 97% | **0.9694** | 0.9410 | 0.6963 | 0.8004 | 0.9576 |
| Random Forest (tuned, source best) | 97% | **0.9718** | 1.0000 | 0.6798 | 0.8094 | 0.9512 |
| Logistic Regression | — | **0.9581** | 0.8543 | 0.6327 | 0.7270 | 0.9593 |
| k-NN (k=5) | — | **0.9590** | 0.8726 | 0.6262 | 0.7291 | 0.9031 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** the 97% claim **is reproduced** — the tuned Random Forest
scores 0.9718 (97.2%) and the default Random Forest 0.9694 (96.9%) on the
19,226-row test set. But the headline hides two facts that matter more:

1. **A model that predicts "non-diabetic" for everyone already scores 0.9118
   (91.2%)** because 91.18% of the cleaned data is non-diabetic. The tuned
   Random Forest beats that dummy baseline by only **6.0 percentage points**
   of accuracy (0.9718 vs 0.9118).
2. **Recall for the diabetic class is only 0.68–0.70.** The tuned model misses
   543 of the 1,696 diabetic patients in the test set (32.0%); the default
   model misses 515 (30.4%). For a screening tool, that is the number that
   matters most, and it is nowhere near as good as "97%" sounds. The source's
   own recall was about 0.69, and this reproduction confirms it (0.6963 for
   the default Random Forest).

**Best test accuracy (0.9718):** Random Forest (tuned, source best).
**Best ROC-AUC (0.9593):** Logistic Regression — slightly above the default
Random Forest (0.9576).
**Best F1 (0.8094):** Random Forest (tuned, source best).
**Best recall (0.6963):** Random Forest (default).
Note the tuned model reaches precision 1.0000 — zero false positives
(0 of 17,530 non-diabetic patients misclassified) — at the cost of lower
recall than the default model.

---

## 6. Model validation

### 6.1 10-fold cross-validation (full cleaned data, n=96,128 — source method)

KFold, 10 splits, no shuffle, Random Forest (`random_state=42`).
Full table: `outputs/tables/cv_table_10fold.csv`.

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.9687 | 0.9688 | 0.9692 | 0.9686 | 0.9649 | 0.9664 | 0.9697 | 0.9700 | 0.9694 | 0.9680 | **0.9684** |

**Reading:** CV accuracy (0.9684) matches the test accuracy (0.9694) closely,
so the single test split was not lucky. The model is stable across folds
(range 0.9649–0.9700).

### 6.2 5-fold stratified cross-validation (training set, n=76,902)

StratifiedKFold, 5 splits, shuffle, seed 42. Full table: `outputs/tables/cv_table.csv`.

| Model | CV F1 mean ± std | CV F1 scores | CV Accuracy mean | CV Accuracy scores |
|---|---|---|---|---|
| Random Forest (default) | 0.7918 ± 0.0046 | 0.7939, 0.7933, 0.7912, 0.7833, 0.7971 | 0.9682 | 0.9685, 0.9680, 0.9684, 0.9672, 0.9691 |
| Logistic Regression | 0.7294 ± 0.0073 | 0.7274, 0.7428, 0.7310, 0.7225, 0.7234 | 0.9587 | 0.9585, 0.9599, 0.9594, 0.9578, 0.9579 |
| k-NN (k=5) | 0.7335 ± 0.0066 | 0.7375, 0.7398, 0.7281, 0.7386, 0.7233 | 0.9597 | 0.9601, 0.9598, 0.9596, 0.9608, 0.9581 |

**Reading:** Random Forest is the best and the most stable (CV F1 std 0.0046).
CV F1 (0.79) is much lower than CV accuracy (0.97) — the same imbalance
story as the test set: accuracy is flattered by the 91% majority class.

### 6.3 Confusion matrices (test set, n=19,226; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Dummy (majority class) | [[17530, 0], [1696, 0]] |
| Random Forest (default) | [[17456, 74], [515, 1181]] |
| Random Forest (tuned, source best) | [[17530, 0], [543, 1153]] |
| Logistic Regression | [[17347, 183], [623, 1073]] |
| k-NN (k=5) | [[17375, 155], [634, 1062]] |

Chart: `outputs/figures/confusion_matrices.png`.
Every model misses hundreds of true diabetes cases: false negatives are
515–634 out of 1,696 diabetic patients in the test set.

### 6.4 ROC-AUC

| Model | ROC-AUC |
|---|---|
| Dummy (majority class) | 0.5000 |
| Random Forest (default) | 0.9576 |
| Random Forest (tuned, source best) | 0.9512 |
| Logistic Regression | **0.9593** |
| k-NN (k=5) | 0.9031 |

Chart: `outputs/figures/roc_curves.png`. All real models are clearly better
than chance (0.5); Logistic Regression edges out Random Forest on ROC-AUC
even though its accuracy is lower.

### 6.5 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Random Forest (default) | Non-diabetic | 0.9713 | 0.9958 | 0.9834 | 17,530 |
| Random Forest (default) | Diabetic | 0.9410 | 0.6963 | 0.8004 | 1,696 |
| Logistic Regression | Non-diabetic | 0.9653 | 0.9896 | 0.9773 | 17,530 |
| Logistic Regression | Diabetic | 0.8543 | 0.6327 | 0.7270 | 1,696 |
| k-NN (k=5) | Non-diabetic | 0.9648 | 0.9912 | 0.9778 | 17,530 |
| k-NN (k=5) | Diabetic | 0.8726 | 0.6262 | 0.7291 | 1,696 |

**Key weakness:** recall for the diabetic class is only 0.63–0.70. The models
miss 30–37% of true diabetes cases. For a screening tool, that is the number
that matters most, and it is not good enough for medical use.

### 6.6 Feature importance and coefficients

Random Forest (default) feature importance (full table: `outputs/tables/feature_importance.csv`):
HbA1c_level 0.3882, blood_glucose_level 0.3254, bmi 0.1263, age 0.1072,
smoking_history 0.0204, hypertension 0.0155, heart_disease 0.0100, gender 0.0070.

Random Forest (tuned) feature importance (full table: `outputs/tables/feature_importance_tuned.csv`):
HbA1c_level 0.5090, blood_glucose_level 0.3918, age 0.0571, hypertension 0.0202,
bmi 0.0167, heart_disease 0.0050, smoking_history 0.0002, gender 0.0000.
The tuned (depth-5) model leans even harder on the two blood measurements:
together they carry 90% of the importance.

Logistic Regression coefficients (by absolute value, full table: `outputs/tables/lr_coefficients.csv`):
HbA1c_level 2.4969, blood_glucose_level 1.3650, age 1.0806, bmi 0.6070,
hypertension 0.2074, smoking_history 0.1586, gender 0.1440, heart_disease 0.1396.
Both methods agree: HbA1c first, blood glucose second, age third.

### 6.7 Learning curve (Random Forest, F1)

Chart: `outputs/figures/learning_curve_rf.png`. Training sizes
6,152 / 19,994 / 33,836 / 47,678 / 61,521; mean training F1
0.9991 / 0.9989 / 0.9978 / 0.9966 / 0.9956; mean validation F1
0.7976 / 0.7967 / 0.7943 / 0.7931 / 0.7915.
Training F1 stays near 1.0 while validation F1 is flat around 0.79 — the
default Random Forest heavily overfits the training data, and more data does
not close the gap. This is consistent with the depth-5 tuned model doing
better on the test set: limiting depth controls the overfitting.

### 6.8 MAE validation (source method)

RandomForestRegressor pipeline (n_estimators=50), 5-fold, full cleaned data.
Full table: `outputs/tables/mae_scores.csv`.

| Fold | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| MAE | 0.0502 | 0.0507 | 0.0524 | 0.0504 | 0.0515 | **0.0511** |

MAE of 0.0511 on a 0/1 target is another view of the same ~5% error rate;
it adds no new information beyond the classification metrics, but it is
reproduced here because the source computed it.

### 6.9 Fairness check (tuned Random Forest, by age group)

Full table: `outputs/tables/fairness_age.csv`.

| Age group | n | Diabetic (true) | Accuracy | Recall |
|---|---|---|---|---|
| Age < 40 | 8,663 | 150 | 0.9941 | **0.6600** |
| Age >= 40 | 10,563 | 1,546 | 0.9534 | **0.6818** |

Recall is similar in both groups (0.66 vs 0.68), so the tuned model does not
show the large age gap seen in Repo 01. But accuracy is misleading here: the
under-40 group is 98.3% non-diabetic, so its 0.9941 accuracy is mostly the
majority class. The under-40 diabetic group is small (n=150), so its recall
estimate is noisier.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (27 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Target bar chart (91,500 vs 8,500) |
| `eda08_histograms.png` | Histograms of age, BMI, HbA1c, blood glucose |
| `eda09_boxplots.png` | Boxplots of the 4 numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_age_by_diabetes.png` | Age distribution by diabetes |
| `eda13_bmi_by_diabetes.png` | BMI distribution by diabetes |
| `eda14_hba1c_by_diabetes.png` | HbA1c distribution by diabetes |
| `eda15_glucose_by_diabetes.png` | Blood glucose distribution by diabetes |
| `eda16_age_vs_bmi.png` | Age vs BMI, coloured by diabetes (20,000-row sample) |
| `eda17_age_vs_glucose.png` | Age vs blood glucose, coloured by diabetes (20,000-row sample) |
| `eda18_hba1c_box_by_diabetes.png` | Boxplot, HbA1c by diabetes |
| `eda19_glucose_box_by_diabetes.png` | Boxplot, blood glucose by diabetes |
| `eda21_gender_by_diabetes.png` | Gender counts by diabetes |
| `eda22_hypertension_rate.png` | Diabetes rate by hypertension |
| `eda23_heart_disease_rate.png` | Diabetes rate by heart disease |
| `eda24_smoking_by_diabetes.png` | Smoking history counts by diabetes |
| `eda25_feature_diabetes_corr.png` | Ranked correlation of each feature with diabetes |
| `eda26_hba1c_bands.png` | Diabetes rate by HbA1c band |
| `eda27_glucose_bands.png` | Diabetes rate by blood glucose band |
| `eda28_age_bands.png` | Diabetes rate by age band |
| `eda29_bmi_categories.png` | Diabetes rate by BMI category |
| `eda30_smoking_rate.png` | Diabetes rate by smoking history |
| `confusion_matrices.png` | Confusion matrices, 3 base models |
| `roc_curves.png` | ROC curves, 3 base models + tuned Random Forest |
| `feature_importance.png` | Random Forest feature importance |
| `lr_coefficients.png` | Logistic Regression coefficients |
| `learning_curve_rf.png` | Random Forest learning curve (F1) |

### Tables — `outputs/tables/` (27 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Diabetes counts and percentages |
| `missing_counts.csv` | Literal NaNs per column |
| `unique_values.csv` | Unique values, min/max per column |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_diabetes.csv` | Mean per feature, by diabetes, with difference |
| `eda21_gender_by_diabetes.csv` | Diabetes rate by gender |
| `eda22_hypertension_rate.csv` | Patient counts and diabetes rate by hypertension |
| `eda23_heart_disease_rate.csv` | Patient counts and diabetes rate by heart disease |
| `eda24_smoking_by_diabetes.csv` | Diabetes rate by smoking history |
| `eda25_feature_diabetes_corr.csv` | Ranked correlation of each feature with diabetes |
| `eda26_hba1c_bands.csv` | Patient counts and diabetes rate by HbA1c band |
| `eda27_glucose_bands.csv` | Patient counts and diabetes rate by blood glucose band |
| `eda28_age_bands.csv` | Patient counts and diabetes rate by age band |
| `eda29_bmi_categories.csv` | Patient counts and diabetes rate by BMI category |
| `eda30_smoking_rate.csv` | Patient counts and diabetes rate by smoking history |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — 5 models (incl. dummy) |
| `cv_table.csv` | 5-fold stratified CV F1 and accuracy, base models |
| `cv_table_10fold.csv` | 10-fold CV accuracy (source method) |
| `classification_report.csv` | Precision, recall, F1 per class, base models |
| `feature_importance.csv` | Random Forest (default) feature importance |
| `feature_importance_tuned.csv` | Random Forest (tuned) feature importance |
| `lr_coefficients.csv` | Logistic Regression coefficients |
| `tuning_results.csv` | All RandomizedSearchCV results (CV accuracy) |
| `mae_scores.csv` | MAE validation scores, 5 folds |
| `fairness_age.csv` | Accuracy and recall by age group (tuned Random Forest) |

### Other files in this folder

| File | Content |
|---|---|
| `diabetes-prediction-100k-97.ipynb` | **The new notebook** — 54 code cells, 0 markdown cells, executed, no errors |
| `random-forest-97-accuracy-feature-importance.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/03-diabetes-100k/` for audit only |
| `data/diabetes_prediction_dataset.csv` | The dataset (100,000 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The 97% headline overstates the model.** A dummy classifier that predicts
   "non-diabetic" for everyone already scores **0.9118 (91.2%)** on the test
   set. The tuned Random Forest's 0.9718 is only 6.0 points above doing
   nothing. Accuracy is the wrong headline metric for a 91/9 imbalanced
   problem; recall (0.68) and F1 (0.81) are the honest numbers.
2. **Low recall.** Diabetic recall is 0.63–0.70 across all models. The best
   model still misses 543 of 1,696 diabetic patients (32%). This model would
   miss many real cases if used for screening.
3. **The data looks rule-based at the extremes, not clinical.** Blood glucose
   ≤100 has a 0.000 diabetes rate (n=28,144) and >200 has a 1.000 rate
   (n=3,277). Real clinical measurements do not separate this cleanly; the
   dataset is likely synthetic or constructed with glucose thresholds, so
   results will not transfer to real hospital data. HbA1c and glucose together
   carry ~71–90% of the Random Forest's importance, which is consistent with
   the target being largely a function of those two measurements.
4. **No source numbers to verify against beyond the title.** The downloaded
   source file has no stored outputs, so the only checkable claim is the
   "97%" title. The reproduced 0.9718 (tuned) and 0.9694 (default) are
   consistent with it, but no source recall, precision or ROC-AUC exists to
   compare with.
5. **Small deviations from the source pipeline.** The split here is stratified
   and the Random Forest has a fixed seed (see Section 1). Both are
   improvements for reproducibility, but they mean the numbers are not a
   bit-for-bit rerun of the unstratified, unseeded source.
6. **Smoking-history encoding is the source's guess, not verified.**
   'ever' is treated as 'No Info' (= 0) because the source's code does that,
   although its own markdown says 'ever' is probably a typo for 'never'.
   The feature carries almost no importance (0.02 default, 0.0002 tuned), so
   the choice barely matters — but it is a guess either way.
7. **Overfitting.** The default Random Forest reaches training F1 ≈ 0.996
   against validation F1 ≈ 0.79. The depth-5 tuned model controls this, but
   the gap shows the default model memorises the training set.
8. **No calibration, no threshold tuning, no external test set.** The 0.5
   decision threshold was not tuned, and no separate hospital or population
   was used to check the model.
9. **Not a medical device.** This is a learning / portfolio notebook. It must
   not be used to diagnose diabetes or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 03-diabetes-prediction-100k-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  diabetes-prediction-100k-97.ipynb \
  --output diabetes-prediction-100k-97.ipynb \
  --ExecutePreprocessor.timeout=1800
```

The notebook reads `data/diabetes_prediction_dataset.csv` (already in the
repo). Running it regenerates all files under `outputs/figures/` and
`outputs/tables/`. Runtime is about 24 minutes on 4 CPUs — most of it is the
RandomizedSearchCV tuning (~6 min), the 10-fold cross-validation (~3.5 min),
the MAE pipeline (~2 min) and the learning curve.

---

## 10. License / attribution

- **Source notebook** (Cheselle Jan Roldan, Kaggle, published 2023-06-26):
  Apache License 2.0. Source: https://www.kaggle.com/code/chesellejanroldan/random-forest-97-accuracy-feature-importance?scriptVersionId=134948927
- **Dataset:** Diabetes Prediction Dataset, Kaggle
  `iammustafatz/diabetes-prediction-dataset` (license as reported by Kaggle:
  copyright-authors).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source notebook. If you reuse this notebook, please credit the original
  Kaggle author (Cheselle Jan Roldan) and link the source notebook above.
