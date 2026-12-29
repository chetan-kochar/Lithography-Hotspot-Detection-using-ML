# Lithography Hotspot Detection using Machine Learning

This project explores whether handcrafted image features and classical machine-learning models can identify lithography hotspots in the ICCAD-2012 benchmark. A **hotspot (HS)** is a layout pattern likely to print incorrectly; a **non-hotspot (NHS)** is a safe pattern.

The goal is to catch as many hotspots as possible. Missing one can be very costly, while a false alarm generally requires only an engineering review. That makes **recall** the first priority, while improving **precision** is the main open challenge.

> **Research status:** this is an in-progress experiment, not a production-ready detector. In particular, the current evaluation scripts select decision thresholds using the test labels. Their test metrics are therefore optimistic and must not be presented as final, unbiased results.

## What is in this repository

The code currently checked in is organized around the `New/` scripts, with older experiments in `Old/` and `Sanity Check/`. The script names differ from some earlier project notes; use the names in this README and in the repository.

| Path | Purpose |
| --- | --- |
| `New/new_feature_extraction.py` | Extracts six features from ICCAD PNG patches and writes `Train.csv` and `Test.csv` in the current working directory. |
| `New/new_preprocessing.py` | Intended to fit a `StandardScaler` on training features and transform train and test. Its paths and output locations need correction before use. |
| `New/new_feature_selection.py` | Compares candidate features with Cohen's d using small random samples from both train and test images. Exploratory only; it examines test data. |
| `New/new_cohend.py` | Calculates Cohen's d from the saved scaled CSVs and creates comparison plots. It also uses test labels and is exploratory. |
| `New/new_train.py` | Balances the training data, cross-validates and trains a Random Forest, saves it to `models/rf_model.pkl`, and creates training plots. |
| `New/new_test.py` | Evaluates the Random Forest and creates test plots. Its current scaling and threshold-selection logic should be fixed before its scores are trusted. |
| `New/compare_model.py` | Compares SVM, XGBoost, and LightGBM with the saved Random Forest. It has path, scaling, and test-threshold issues described below. |
| `New/Dataset new/` | Six-feature training and test CSVs, plus scaled copies. The directory name contains a space. |
| `Dataset/` | A separate, larger set of feature CSVs with a different schema. Do not substitute these CSVs into the `New/` pipeline without reconciling features and labels. |
| `models/` | Previously saved model pickle files. These are artifacts, not proof that the current scripts generated them from the current data. |
| `New/new plots/`, `plots/`, `Old/` | Saved plots, older experiments, and intermediate outputs. |

There is currently **no CNN implementation** in this checkout. A CNN is a possible future stage, not a runnable part of the project.

## Dataset

The main six-feature experiment is in `New/Dataset new/`:

| Split | HS (label `1`) | NHS (label `0`) | Total |
| --- | ---: | ---: | ---: |
| Train (`new_Train.csv`) | 99 | 340 | 439 |
| Test (`new_Test.csv`) | 226 | 4,679 | 4,905 |

The test set is much more imbalanced than the training set. A model or threshold that looks good on balanced training data can produce many false alarms on this test distribution.

`new_Train.csv` and `new_Test.csv` contain the following columns:

| Feature | Meaning |
| --- | --- |
| `num_components` | Number of connected foreground components in the thresholded patch. |
| `avg_component_size` | Mean area of those connected components. |
| `edge_density` | Fraction of pixels identified as edges. |
| `std_regional_intensity` | Standard deviation of foreground intensity ratios across 256 × 256 regions. |
| `mean_intensity` | Mean grayscale pixel intensity. |
| `white_pixel_ratio` | Fraction of pixels above the binary threshold. |
| `Label` | Target: `1` for HS, `0` for NHS. |

`Dataset/Train.csv` and `Dataset/Test.csv` are a different dataset variant: they have 18,739 and 146,277 rows respectively, and include `avg_regional_intensity` and `std_intensity` instead of `std_regional_intensity`. Their schemas and class distributions differ, so first establish their provenance and intended use before combining or comparing results.

The image source directory `iccad-official/` is not included in the repository; it is excluded by `.gitignore`. Feature extraction expects files under:

```text
iccad-official/
└── iccad1/
    ├── train/
    │   ├── train_hs/*.png
    │   └── train_nhs/*.png
    └── test/
        ├── test_hs/*.png
        └── test_nhs/*.png
```

Obtain the benchmark images from an authorized source and preserve the official train/test separation. Do not redistribute benchmark data unless its terms allow it.

## Setup

Use Python 3 and run commands from the repository root. No dependency lock file or `requirements.txt` is currently provided.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn tqdm joblib opencv-python xgboost lightgbm
```

The feature extraction scripts need OpenCV (`opencv-python`). The training and test scripts use scikit-learn, imbalanced-learn, pandas, NumPy, matplotlib, seaborn, tqdm, and joblib. `compare_model.py` additionally needs XGBoost and LightGBM.

## Running the current experiments

From the repository root:

```bash
python New/new_train.py
```

This trains on `New/Dataset new/new_Train.csv` and writes the Random Forest to `models/rf_model.pkl`, with plots under `New/new plots/training/`. The script applies SMOTE and random undersampling before its cross-validation loop; consequently, synthetic/selected samples can be shared across folds and the CV scores can be optimistic.

The remaining scripts should **not** be treated as a clean end-to-end evaluation pipeline yet:

- `New/new_test.py` reads the raw test CSV, but computes test scaling statistics from `z_train.csv`, which is already scaled. It also selects the best threshold on the test labels.
- `New/compare_model.py` has Windows-style backslash paths that are not portable to POSIX, uses the same problematic scaling approach, and selects thresholds using test labels.
- `New/new_preprocessing.py` has a malformed Windows-style input path for the training CSV and writes scaled outputs into the current directory, while other scripts expect them under `New/Dataset new/`.

Fix these issues before running evaluation or comparing model scores. In particular, keep preprocessing identical between training and inference. Fit a scaler on raw training features only, then reuse that fitted scaler for validation and test data; persist the scaler with the model or place it in a scikit-learn pipeline. If the Random Forest is trained on raw features, pass raw features to it at evaluation time as well.

## Current approach and results

The current Random Forest experiment uses 300 trees, maximum depth 10, minimum leaf size 2, balanced class weights, and a fixed random seed. Training data is augmented with SMOTE (HS:NHS target ratio 0.5) and then undersampled (target ratio 0.67).

Project notes report a test-set Random Forest result at threshold `0.17` of approximately:

| Metric | Reported value |
| --- | ---: |
| Recall | 0.903 (204 of 226 hotspots) |
| Precision | 0.096 |
| F1 | 0.173 |
| False positives | 1,930 |
| False negatives | 22 |
| ROC AUC | about 0.79 |

These are historical, exploratory figures: the threshold was selected on the test set, and the current scripts have inconsistent scaling behavior. Reproduce them only as a debugging comparison, not as final performance claims. In practical terms, the low precision means most flagged patches are false alarms.

The model-comparison script also contains hard-coded Random Forest CV scores. Treat those as an old reference, not scores recomputed from the current run. CV performed on balanced data is not directly comparable to performance on the naturally imbalanced test set.

## How to evaluate models correctly

Before publishing metrics or deciding which model is best:

1. Use a stratified validation split from the training set. Keep the official test set untouched during feature selection, preprocessing decisions, threshold selection, and model tuning.
2. Put preprocessing and resampling inside the cross-validation training folds. Never SMOTE or undersample before splitting folds.
3. Select an operating threshold using validation predictions only. For example, among thresholds meeting a chosen recall target, select the one with the best validation precision.
4. Freeze the model and threshold, then evaluate once on the test set. Report precision, recall, F1, confusion-matrix counts, and ROC AUC; include the test class distribution and the chosen threshold.
5. Use the same split, features, preprocessing, and threshold-selection procedure when comparing models.

For this problem, precision-recall curves and average precision are useful alongside ROC AUC because positive cases are rare. Always report the threshold and false-positive count: recall by itself can hide an operationally impractical number of alarms.

## Suggested next tasks

1. **Repair paths and preprocessing.** Use `pathlib.Path` or paths relative to the repository root. Ensure the scaler is fit to raw training features and reused unchanged on validation and test features. Save it alongside the model if needed.
2. **Create a validation workflow.** Split the 439 training examples stratified by `Label`; keep resampling inside each fold. With only 99 training hotspots, report variation across folds and avoid overinterpreting one split.
3. **Move threshold selection off the test set.** Add validation-based threshold selection and update both test and comparison scripts to apply a fixed threshold.
4. **Investigate precision.** Inspect false positives and false negatives, check feature correlations (especially `num_components` and `avg_component_size`), and compare precision-recall performance across models.
5. **Improve reproducibility.** Record package versions, random seeds, split indices, feature order, scaler parameters, model settings, and threshold in saved artifacts or experiment logs.
6. **Consider a CNN only after establishing a reliable baseline.** There is no CNN code yet. Any future image-based model needs a validation split, train-only augmentation, and a threshold selected without test data.

## Metric glossary

- **Recall (sensitivity):** `TP / (TP + FN)`, the fraction of actual hotspots detected.
- **Precision:** `TP / (TP + FP)`, the fraction of hotspot alarms that are correct.
- **F1:** harmonic mean of precision and recall.
- **Threshold:** probability cutoff used to predict HS. Lowering it generally increases recall and false positives.
- **ROC AUC:** ranking ability across thresholds; it does not tell you whether a useful operating point exists at the highly imbalanced test prevalence.
- **Cohen's d:** standardized difference between the HS and NHS feature means. It is useful for exploration, but selecting features based on test-set d leaks information from the test set.

## Team conventions

- Keep the test set out of all training, feature selection, preprocessing fitting, and threshold tuning.
- Prefer small functions, explicit paths, and plain terminal output.
- Label and save plots clearly under the existing structured plot folders.
- Preserve the official data split and document any new split or experiment.
- Do not interpret an experiment's metrics as production readiness; this is a small-data research baseline.
