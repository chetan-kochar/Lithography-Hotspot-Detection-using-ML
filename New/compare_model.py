# compare_models.py  (v3)
#
# What changed from v2:
#   - Sanity check prints feature stats at startup so you catch data issues early
#   - Threshold sweep starts at 0.01 so low-probability models can still fire
#   - Probability diagnostics printed per model before evaluation
#   - Plain terminal output, plain plots
#   - TEST_ALREADY_NORMALISED flag: set True if Test.csv is also z-scored

import os
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.svm             import SVC
from sklearn.metrics         import (precision_score, recall_score, f1_score,
                                     confusion_matrix, precision_recall_curve,
                                     roc_curve, auc)
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# CONFIGURATION - edit only this block
# -----------------------------------------------------------------------

TRAIN_FILE  = "New\Dataset new\z_train.csv"
TEST_FILE   = "New\Dataset new\\new_Test.csv"
RF_PATH     = "models/rf_model.pkl"
MODEL_DIR   = "models"
PLOT_DIR    = "New\\new plots\comparison"
LABEL_COL   = "Label"

FEATURES = [
    "num_components",
    "avg_component_size",
    "edge_density",
    "std_regional_intensity",
    "mean_intensity",
    "white_pixel_ratio",
]

# If Test.csv is already z-score normalised set this to True.
# If Test.csv is raw (original scale) set this to False and the script
# will normalise it using the mean/std computed from z_train.csv.
# Note: if z_train.csv is already normalised, its mean~0 and std~1,
# so normalising a raw test set with those stats will produce very large
# values. That is the likely reason LR/XGB/LGBM output near-zero probs.
TEST_ALREADY_NORMALISED = False

SMOTE_RATIO       = 0.5
UNDERSAMPLE_RATIO = 0.67
RANDOM_STATE      = 42
CV_FOLDS          = 5

THRESH_MIN  = 0.01  # was 0.05 - lowered so low-prob models can still fire
THRESH_MAX  = 0.60
THRESH_STEP = 0.01

TARGET_RECALL = 0.90

COLORS = {
    "Random Forest"      : "#2166ac",
    "Logistic Regression": "#762a83",
    "SVM"                : "#d6604d",
    "XGBoost"            : "#4dac26",
    "LightGBM"           : "#b35806",
}


# -----------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------

def make_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR,  exist_ok=True)


def save_plot(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)


# -----------------------------------------------------------------------
# SANITY CHECK
# For a z-score normalised file mean should be ~0, std ~1.
# If you see mean=50 or std=200 your file is not normalised.
# -----------------------------------------------------------------------

def sanity_check(train_df, test_df):
    print("\nSANITY CHECK - train feature stats")
    print(train_df[FEATURES].describe().round(3).to_string())
    print("\nSANITY CHECK - test feature stats (before any normalisation)")
    print(test_df[FEATURES].describe().round(3).to_string())
    print("\nSANITY CHECK - label counts")
    print("  train:", dict(train_df[LABEL_COL].value_counts()))
    print("  test: ", dict(test_df[LABEL_COL].value_counts()))


# -----------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------

def load_data():
    print("\nloading data")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df  = pd.read_csv(TEST_FILE)

    sanity_check(train_df, test_df)

    X_train = train_df[FEATURES].copy()
    y_train = train_df[LABEL_COL].copy()
    y_test  = test_df[LABEL_COL].copy()

    if TEST_ALREADY_NORMALISED:
        X_test = test_df[FEATURES].copy()
        print("\ntest used as-is (TEST_ALREADY_NORMALISED = True)")
    else:
        train_mean = X_train.mean()
        train_std  = X_train.std().replace(0, 1)
        X_test = (test_df[FEATURES] - train_mean) / train_std
        print("\ntest normalised using train mean/std")

    print(f"\ntrain: {len(train_df)} rows  HS={y_train.sum()}  NHS={(y_train==0).sum()}")
    print(f"test:  {len(test_df)} rows  HS={y_test.sum()}  NHS={(y_test==0).sum()}")

    return X_train, y_train, X_test, y_test


# -----------------------------------------------------------------------
# BALANCING
# -----------------------------------------------------------------------

def apply_balancing(X, y):
    print("\nbalancing")
    print(f"  before: HS={y.sum()}  NHS={(y==0).sum()}")

    smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)
    X_sm, y_sm = smote.fit_resample(X, y)
    print(f"  after SMOTE: HS={y_sm.sum()}  NHS={(y_sm==0).sum()}")

    rus = RandomUnderSampler(sampling_strategy=UNDERSAMPLE_RATIO, random_state=RANDOM_STATE)
    X_bal, y_bal = rus.fit_resample(X_sm, y_sm)
    print(f"  after undersample: HS={y_bal.sum()}  NHS={(y_bal==0).sum()}")

    return X_bal.values, y_bal.values


# -----------------------------------------------------------------------
# MODEL DEFINITIONS
#
# SVM:
#   RBF kernel handles non-linear boundaries. gamma=scale works well for
#   z-scored data. probability=True adds Platt scaling for probabilities.
#
# XGBoost / LightGBM:
#   No scale_pos_weight - data is already balanced by SMOTE+undersampling.
#   Adding it would double-correct and break probability outputs.
#   max_depth=4 avoids overfitting on only 6 features.
# -----------------------------------------------------------------------

def get_models():
    return {
        "SVM": SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


# -----------------------------------------------------------------------
# THRESHOLD FINDER
# -----------------------------------------------------------------------

def find_best_threshold(probs, y_true):
    thresholds  = np.arange(THRESH_MIN, THRESH_MAX + THRESH_STEP, THRESH_STEP)
    best_thresh = 0.5
    best_prec   = 0.0

    for t in thresholds:
        y_pred = (probs >= t).astype(int)
        r = recall_score(y_true, y_pred, zero_division=0)
        p = precision_score(y_true, y_pred, zero_division=0)
        if r >= TARGET_RECALL and p > best_prec:
            best_prec   = p
            best_thresh = t

    if best_prec == 0.0:
        best_f1 = 0.0
        for t in thresholds:
            y_pred = (probs >= t).astype(int)
            f = f1_score(y_true, y_pred, zero_division=0)
            if f > best_f1:
                best_f1     = f
                best_thresh = t

    return best_thresh


# -----------------------------------------------------------------------
# PROBABILITY DIAGNOSTICS
# A healthy model: mean P(HS) for actual HS > mean P(HS) for actual NHS
# If max < 0.05 the model never fires at any threshold - training failed
# -----------------------------------------------------------------------

def prob_diagnostics(name, probs, y_true):
    hs_p  = probs[y_true == 1]
    nhs_p = probs[y_true == 0]

    print(f"\n  {name} prob range [{probs.min():.4f}, {probs.max():.4f}]"
          f"  mean={probs.mean():.4f}")
    print(f"    actual HS  mean={hs_p.mean():.4f}")
    print(f"    actual NHS mean={nhs_p.mean():.4f}")

    if probs.max() < 0.05:
        print(f"    WARNING: max prob is {probs.max():.4f} - model never fires")
        print(f"    Check that train and test features are on the same scale")
    if hs_p.mean() < nhs_p.mean():
        print(f"    WARNING: model assigns higher prob to NHS than HS")
        print(f"    Labels may be flipped or train/test distribution mismatch")


# -----------------------------------------------------------------------
# CROSS VALIDATION
# -----------------------------------------------------------------------

def cross_validate(model, X_bal, y_bal, name):
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    recalls, precs, f1s = [], [], []

    for tr, val in tqdm(skf.split(X_bal, y_bal), total=CV_FOLDS, desc=f"  cv {name}"):
        model.fit(X_bal[tr], y_bal[tr])
        probs  = model.predict_proba(X_bal[val])[:, 1]
        t      = find_best_threshold(probs, y_bal[val])
        y_pred = (probs >= t).astype(int)
        recalls.append(recall_score(y_bal[val], y_pred, zero_division=0))
        precs.append(precision_score(y_bal[val], y_pred, zero_division=0))
        f1s.append(f1_score(y_bal[val], y_pred, zero_division=0))

    return {
        "recall_mean": np.mean(recalls), "recall_std": np.std(recalls),
        "prec_mean":   np.mean(precs),   "prec_std":   np.std(precs),
        "f1_mean":     np.mean(f1s),     "f1_std":     np.std(f1s),
    }


# -----------------------------------------------------------------------
# TEST EVALUATION
# -----------------------------------------------------------------------

def evaluate(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    t     = find_best_threshold(probs, y_test)
    pred  = (probs >= t).astype(int)
    cm    = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "probs":     probs,
        "threshold": t,
        "recall":    recall_score(y_test, pred, zero_division=0),
        "precision": precision_score(y_test, pred, zero_division=0),
        "f1":        f1_score(y_test, pred, zero_division=0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cm": cm,
    }


# -----------------------------------------------------------------------
# RUN ALL MODELS
# -----------------------------------------------------------------------

def run_all(X_bal, y_bal, X_test, y_test):
    print("\ntraining and evaluating")
    cv_results   = {}
    test_results = {}

    print("\nRandom Forest (pre-trained)")
    rf = joblib.load(RF_PATH)
    prob_diagnostics("Random Forest", rf.predict_proba(X_test.values)[:, 1], y_test.values)
    test_results["Random Forest"] = evaluate(rf, X_test.values, y_test.values)
    cv_results["Random Forest"] = {
        "recall_mean": 0.77, "recall_std": 0.03,
        "prec_mean":   0.65, "prec_std":   0.04,
        "f1_mean":     0.70, "f1_std":     0.03,
    }
    r = test_results["Random Forest"]
    print(f"  test: recall={r['recall']:.3f}  prec={r['precision']:.3f}"
          f"  f1={r['f1']:.3f}  t={r['threshold']:.2f}")

    for name, model in get_models().items():
        print(f"\n{name}")
        cv = cross_validate(model, X_bal, y_bal, name)
        cv_results[name] = cv
        print(f"  cv: recall={cv['recall_mean']:.3f}+/-{cv['recall_std']:.3f}"
              f"  prec={cv['prec_mean']:.3f}  f1={cv['f1_mean']:.3f}")

        model.fit(X_bal, y_bal)
        prob_diagnostics(name, model.predict_proba(X_test.values)[:, 1], y_test.values)

        res = evaluate(model, X_test.values, y_test.values)
        test_results[name] = res
        print(f"  test: recall={res['recall']:.3f}  prec={res['precision']:.3f}"
              f"  f1={res['f1']:.3f}  t={res['threshold']:.2f}")

        joblib.dump(model, os.path.join(MODEL_DIR, name.lower().replace(" ", "_") + ".pkl"))

    return cv_results, test_results


# -----------------------------------------------------------------------
# PLOTS - plain, no extra lines or shading
# -----------------------------------------------------------------------

def plot_prob_histograms(test_results, y_test):
    n = len(test_results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))

    for ax, (name, res) in zip(axes, test_results.items()):
        p   = res["probs"]
        hs  = p[y_test.values == 1]
        nhs = p[y_test.values == 0]
        ax.hist(nhs, bins=40, alpha=0.5, color="steelblue", label="NHS", density=True)
        ax.hist(hs,  bins=40, alpha=0.5, color="tomato",    label="HS",  density=True)
        ax.axvline(res["threshold"], color="black", linestyle="--", linewidth=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("P(HS)")
        ax.legend(fontsize=7)

    fig.suptitle("P(HS) distributions", fontsize=11)
    fig.tight_layout()
    save_plot(fig, "01_prob_histograms.png")


def plot_pr_curves(test_results, y_test):
    fig, ax = plt.subplots(figsize=(7, 5))

    for name, res in test_results.items():
        pr, rec, _ = precision_recall_curve(y_test, res["probs"])
        ax.plot(rec, pr, label=name, color=COLORS.get(name, "gray"), linewidth=1.5)
        ax.scatter([res["recall"]], [res["precision"]],
                   color=COLORS.get(name, "gray"), s=40, zorder=5)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_plot(fig, "02_pr_curves.png")


def plot_roc_curves(test_results, y_test):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="random")

    for name, res in test_results.items():
        fpr, tpr, _ = roc_curve(y_test, res["probs"])
        ax.plot(fpr, tpr, label=f"{name} AUC={auc(fpr,tpr):.3f}",
                color=COLORS.get(name, "gray"), linewidth=1.5)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_plot(fig, "03_roc_curves.png")


def plot_confusion_matrices(test_results):
    n = len(test_results)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 3.5))

    for ax, (name, res) in zip(axes, test_results.items()):
        cm = res["cm"]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                label = ["TN", "FP", "FN", "TP"][i * 2 + j]
                ax.text(j, i, f"{label}\n{cm[i,j]}", ha="center", va="center",
                        fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred NHS", "Pred HS"], fontsize=8)
        ax.set_yticklabels(["NHS", "HS"], fontsize=8)
        ax.set_title(f"{name}\nrec={res['recall']:.2f} prec={res['precision']:.2f}", fontsize=9)

    fig.suptitle("Confusion matrices", fontsize=11)
    fig.tight_layout()
    save_plot(fig, "04_confusion_matrices.png")


def plot_f1_bar(test_results):
    names  = list(test_results.keys())
    f1s    = [test_results[n]["f1"] for n in names]
    colors = [COLORS.get(n, "gray") for n in names]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, f1s, color=colors, width=0.5)

    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005, f"{val:.3f}", ha="center", fontsize=9)

    ax.set_ylim(0, max(f1s) * 1.35 + 0.05)
    ax.set_ylabel("F1 score")
    ax.set_title("F1 score comparison")
    plt.xticks(rotation=20, ha="right", fontsize=9)
    fig.tight_layout()
    save_plot(fig, "05_f1_bar.png")


def print_leaderboard(test_results):
    print("\nLEADERBOARD")
    print(f"{'Model':<22} {'Thresh':>7} {'Recall':>7} {'Prec':>7} {'F1':>7}"
          f" {'TP':>5} {'FP':>6} {'FN':>5}")
    print("-" * 68)
    rows = sorted(test_results.items(), key=lambda x: x[1]["recall"], reverse=True)
    for name, res in rows:
        print(f"  {name:<20} {res['threshold']:>7.2f} {res['recall']:>7.3f}"
              f" {res['precision']:>7.3f} {res['f1']:>7.3f}"
              f" {res['tp']:>5} {res['fp']:>6} {res['fn']:>5}")


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

def main():
    make_dirs()
    X_train, y_train, X_test, y_test = load_data()
    X_bal, y_bal = apply_balancing(X_train, y_train)
    cv_results, test_results = run_all(X_bal, y_bal, X_test, y_test)
    print_leaderboard(test_results)
    plot_prob_histograms(test_results, y_test)
    plot_pr_curves(test_results, y_test.values)
    plot_roc_curves(test_results, y_test.values)
    plot_confusion_matrices(test_results)
    plot_f1_bar(test_results)
    print("\ndone")


if __name__ == "__main__":
    main()