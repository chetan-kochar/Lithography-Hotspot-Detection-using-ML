# Lithography Hotspot Detection with ML

Welcome to the team. This document covers what we are building, what is done, what is broken, and where you can help. Read it fully before touching any code.

---

## 1. The problem

Chips are manufactured by projecting a layout pattern onto silicon using light (lithography). At small process nodes, some layout patterns print incorrectly: wires break, bridge together or pinch off. These risky patterns are called **hotspots (HS)**. Safe patterns are **non-hotspots (NHS)**.

Finding hotspots with full lithography simulation is slow and expensive. Our goal is to train a classifier that looks at a layout patch and predicts HS or NHS quickly.

The costs are lopsided, which shapes everything we do:

- Missing a real hotspot can mean a chip re-spin, which is extremely expensive.
- A false alarm only costs an engineer a short review.

So we care most about **recall** (catching nearly all hotspots) and then try to raise **precision** (fewer false alarms). Rough industry targets are recall of 90% or more and precision of 70% or more.

---

## 2. Dataset

We use the **ICCAD-2012 benchmark**, focusing on the first set (32nm process).

| Split | Hotspots (HS) | Non-hotspots (NHS) | Ratio |
|-------|---------------|--------------------|-------|
| Train | 99 | 340 | about 1:3.4 |
| Test | 226 | 4679 | about 1:20.7 |

Two things make this hard:

1. **Very few hotspot training samples** (99).
2. **The test set is far more imbalanced than the train set**, so a model tuned on one behaves differently on the other.

---

## 3. Approach

The project has two stages.

**Stage A: classical ML on handcrafted features.** Turn each patch into a small row of numbers, then train standard classifiers.

**Stage B: CNN on raw patches.** Let a neural network learn its own features from the image, then compare it against the best Stage A model.

The idea is to squeeze the most out of the handcrafted features first, so we know exactly what the CNN has to beat.

---

## 4. Features

We engineered 11 candidate features (global intensity, edges, connected components, spatial statistics) and validated them on a sample of 50 HS and 50 NHS patches.

Selection used **Cohen's d** (effect size, i.e. how well a feature separates HS from NHS):

- Features with d = 0 on the test set were dropped.
- Features with d below 0.6 were dropped.
- Train features were z-score normalised (StandardScaler) and Cohen's d was recomputed and compared with the test set. The two were close, which is a good sign.

**Final 6 features:**

1. `num_components`
2. `avg_component_size`
3. `edge_density`
4. `std_regional_intensity`
5. `mean_intensity`
6. `white_pixel_ratio`

`num_components` was the strongest early on (fragmentation is a key hotspot indicator). In the Random Forest, `avg_component_size` ranks above it. The two are probably correlated, which is worth checking.

---

## 5. Handling class imbalance

Training data is balanced with a hybrid approach:

1. **SMOTE** creates synthetic hotspot samples (HS:NHS ratio 0.5).
2. **Random undersampling** trims NHS (ratio 0.67).

Each model also gets a **decision threshold sweep**. The default 0.5 is far too conservative on imbalanced data, so we search for the threshold that reaches the target recall with the best precision.

---

## 6. Results so far

### Random Forest (our current best)

Settings: 300 trees, max depth 10, min samples per leaf 2, balanced class weights.

At threshold 0.17 on the test set:

| Metric | Value |
|--------|-------|
| Recall | 0.903 (204 of 226 hotspots caught) |
| Precision | 0.096 |
| F1 | 0.173 |
| False alarms (FP) | 1930 |
| Missed hotspots (FN) | 22 |
| ROC AUC | about 0.79 |

**Reading this honestly:** recall is where we want it, but precision is very low. Roughly 9 out of 10 flagged patches are false alarms. Closing this gap is the main open problem.

### Other classical models

We also tried Logistic Regression, SVM, XGBoost and LightGBM. They have **not** given usable results yet:

- Logistic Regression, XGBoost and LightGBM predict almost no hotspots (recall, precision and F1 all 0).
- SVM reaches recall 1.0 only by flagging nearly everything (precision about 0.05).
- Their ROC AUCs are about 0.5 to 0.65, versus about 0.79 for the Random Forest.

---

## 7. Known issues (please read)

**1. Why the other models fail is not solved yet.** The leading suspect is a **scaling mismatch between train and test**. `z_train.csv` is already z-scored. If `Test.csv` is raw and we "normalise" it using the mean and std computed from the already-normalised train file (about 0 and 1), the test data stays on a completely different scale from what the models trained on. The proper fix is to fit the scaler on the **raw** train data, save it, and apply that same scaler to the test set. Confirming this is a good first task.

**2. Thresholds are currently chosen on the test set.** This makes the reported numbers optimistic. The correct way is to pick the threshold on a validation split and then apply it once to the test set. This must be fixed before we report final numbers.

**3. The Random Forest CV scores (recall 0.77, precision 0.65) are on the balanced training data.** They are not comparable to test scores on the 1:20 imbalanced set.

---

## 8. Code layout

| File | Purpose |
|------|---------|
| `train_model.py` | Trains the Random Forest with hybrid balancing, CV and plots |
| `test_model.py` | Evaluates the model, sweeps thresholds, makes test plots |
| `compare_models.py` | Trains and compares LR, SVM, XGBoost, LightGBM against the RF |
| `cnn_guide.py` | Step-by-step guide and hints for building the CNN (not runnable) |
| `compare_rf_vs_cnn.py` | Final comparison of best ML model vs CNN |

Output folders: `models/`, `plots/training/`, `plots/testing/`, `plots/comparison/`.

**Install:**

```bash
pip install scikit-learn imbalanced-learn tqdm seaborn joblib matplotlib pandas xgboost lightgbm
pip install torch   # for the CNN part
```

**Run order:**

```bash
python train_model.py
python test_model.py
python compare_models.py
```

---

## 9. The CNN plan

A CNN looks at the raw patch image instead of 6 summary numbers, so it can learn spatial patterns (where components sit, how fragments are arranged) that our features throw away.

Planned design:

- 3 conv blocks (Conv, BatchNorm, ReLU, pooling), global average pooling, one output logit.
- `BCEWithLogitsLoss` with `pos_weight` to handle imbalance.
- Heavy augmentation (flips, 90-degree rotations, small brightness changes) because we only have 99 hotspot samples.
- Threshold chosen on a validation split, never on the test set.

Files to write: `dataset.py`, `model.py`, `train_cnn.py`, `test_cnn.py`. The guide in `cnn_guide.py` explains each step and gives hints, but the implementation is meant to be written by you, not copied.

---

## 10. Where you can contribute

| Task | Difficulty |
|------|------------|
| Verify the scaling-mismatch theory and fix the train/test normalisation | Beginner |
| Check correlation between features (`num_components` vs `avg_component_size`) | Beginner |
| Add a proper validation split and move threshold selection off the test set | Intermediate |
| Look at missed hotspots (false negatives) and find what they have in common | Intermediate |
| Tune SVM, XGBoost and LightGBM properly once scaling is fixed | Intermediate |
| Build the dataset loader and CNN | Advanced |
| Try other ideas to raise precision (calibration, ensembling, cost-sensitive learning) | Advanced |

---

## 11. Team conventions

- **Modular code.** Small functions, one job each.
- **Readable over clever.** Simple syntax is preferred, and one-time efficiency can be traded for clarity.
- **Plain terminal output.** No decorative banners or boxes.
- **Plain plots.** Only the important information, no extra lines or markings, and every plot properly labelled and saved in a structured folder.
- **No data leakage.** Fit scalers and choose thresholds on train or validation data only, never on test.

---

## 12. Glossary

- **Hotspot (HS):** a layout pattern likely to print incorrectly.
- **Recall:** of all real hotspots, the fraction we caught.
- **Precision:** of everything we flagged, the fraction that really were hotspots.
- **F1:** a single score balancing precision and recall.
- **Threshold:** the probability cutoff above which we predict HS.
- **SMOTE:** creates synthetic minority-class samples by interpolating between neighbours.
- **Cohen's d:** effect size measuring how separated two groups are on a feature.
- **ROC AUC:** how well a model ranks hotspots above non-hotspots (0.5 is random, 1.0 is perfect).
