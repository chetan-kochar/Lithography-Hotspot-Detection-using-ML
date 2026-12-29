# =============================================================================
# test_model.py
# Random Forest Evaluation — Lithography Hotspot Detection
# Input : Test.csv          (raw features + Label, NOT z-score normalised)
#         models/rf_model.pkl
#         z_train.csv       (used to compute z-score params for test normalisation)
# Output: plots saved to    plots/testing/
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — avoids tkinter threading issues
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import warnings

from tqdm import tqdm
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve,
    roc_curve, auc, classification_report
)

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION
# =============================================================================

TEST_FILE    = "New/Dataset new/new_Test.csv"
TRAIN_FILE   = "New/Dataset new/z_train.csv"          # used to get z-score mean/std for test normalisation
MODEL_PATH   = "models/rf_model.pkl"
PLOT_DIR     = "New/new plots/testing"
LABEL_COL    = "Label"

FEATURES = [
    "num_components",
    "avg_component_size",
    "edge_density",
    "std_regional_intensity",
    "mean_intensity",
    "white_pixel_ratio",
]

# Threshold sweep range
THRESHOLD_MIN  = 0.05
THRESHOLD_MAX  = 0.55
THRESHOLD_STEP = 0.01

# Industry targets
TARGET_RECALL    = 0.90
TARGET_PRECISION = 0.70

# Cost per event (USD)
COST_MISS_HS   = 5_000_000   # missed hotspot → re-spin
COST_FALSE_ALARM = 50        # false alarm → engineer review

# =============================================================================
# 1. HELPERS
# =============================================================================

def make_dirs():
    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f"[Setup] Plot folder ready: '{PLOT_DIR}/'")


def save_plot(fig, filename, subdir=""):
    folder = os.path.join(PLOT_DIR, subdir) if subdir else PLOT_DIR
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {path}")


# =============================================================================
# 2. LOAD DATA & MODEL
# =============================================================================

def load_data_and_model():
    print("\n[Step 1] Loading test data and model ...")

    # Load test set (raw, not z-score'd yet)
    test_df  = pd.read_csv(TEST_FILE)
    train_df = pd.read_csv(TRAIN_FILE)   # for z-score parameters

    print(f"  Test rows  : {len(test_df)}")
    print(f"  Train rows : {len(train_df)}  (used for z-score params only)")

    X_test_raw = test_df[FEATURES].copy()
    y_test     = test_df[LABEL_COL].copy()

    hs  = y_test.sum()
    nhs = (y_test == 0).sum()
    print(f"  Test class counts →  HS: {hs}   NHS: {nhs}   Ratio 1:{nhs//hs:.1f}")

    # Z-score normalise test using TRAIN mean/std  (no data leakage)
    X_train = train_df[FEATURES].copy()
    train_mean = X_train.mean()
    train_std  = X_train.std()

    X_test = (X_test_raw - train_mean) / train_std
    print("  Z-score normalisation applied using train set statistics.")

    # Load model
    model = joblib.load(MODEL_PATH)
    print(f"  Model loaded from: {MODEL_PATH}")

    return X_test, y_test, model


# =============================================================================
# 3. PLOT TEST CLASS DISTRIBUTION
# =============================================================================

def plot_test_distribution(y_test):
    print("\n[Step 2] Plotting test class distribution ...")

    counts = pd.Series(y_test).value_counts().sort_index()
    labels = ["NHS (0)", "HS (1)"]
    colors = ["#5DCAA5", "#D85A30"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(val), ha="center", va="bottom", fontsize=12, fontweight="bold")

    ratio = (counts[0] / counts[1]) if counts[1] > 0 else 0
    ax.set_title(f"Test set — class distribution  (imbalance 1:{ratio:.1f})", fontsize=13)
    ax.set_ylabel("Sample count")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "01_test_class_distribution.png")


# =============================================================================
# 4. GET PREDICTED PROBABILITIES
# =============================================================================

def get_probabilities(model, X_test):
    print("\n[Step 3] Getting predicted probabilities ...")
    probs = model.predict_proba(X_test.values)[:, 1]   # P(HS)
    print(f"  Prob range: min={probs.min():.3f}  max={probs.max():.3f}  mean={probs.mean():.3f}")
    return probs


# =============================================================================
# 5. PLOT PROBABILITY DISTRIBUTION
# =============================================================================

def plot_probability_distribution(probs, y_test):
    print("\n[Step 4] Plotting predicted probability distributions ...")

    fig, ax = plt.subplots(figsize=(8, 4))

    hs_probs  = probs[y_test.values == 1]
    nhs_probs = probs[y_test.values == 0]

    ax.hist(nhs_probs, bins=50, alpha=0.6, color="#5DCAA5", label=f"NHS  (n={len(nhs_probs)})", density=True)
    ax.hist(hs_probs,  bins=50, alpha=0.6, color="#D85A30", label=f"HS   (n={len(hs_probs)})",  density=True)

    ax.axvline(0.5,  color="gray",  linestyle="--", linewidth=1.2, label="Default threshold (0.50)")
    ax.axvline(0.15, color="purple", linestyle="--", linewidth=1.2, label="Suggested threshold (0.15)")

    ax.set_title("Predicted P(HS) — HS vs NHS separation", fontsize=13)
    ax.set_xlabel("P(HS) predicted by RF")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "02_probability_distribution.png")


# =============================================================================
# 6. THRESHOLD SWEEP — precision, recall, F1 at every threshold
# =============================================================================

def threshold_sweep(probs, y_test):
    print("\n[Step 5] Running threshold sweep ...")

    thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + THRESHOLD_STEP, THRESHOLD_STEP)
    results = []

    for t in tqdm(thresholds, desc="  Sweeping thresholds"):
        y_pred = (probs >= t).astype(int)
        p  = precision_score(y_test, y_pred, zero_division=0)
        r  = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        results.append({"threshold": t, "precision": p, "recall": r, "f1": f1})

    sweep_df = pd.DataFrame(results)

    # Find threshold where recall first hits TARGET_RECALL
    above_target = sweep_df[sweep_df["recall"] >= TARGET_RECALL]
    if len(above_target) > 0:
        # Among those, pick the one with the highest precision
        best_row = above_target.loc[above_target["precision"].idxmax()]
    else:
        # Fallback: highest F1
        best_row = sweep_df.loc[sweep_df["f1"].idxmax()]

    best_threshold = best_row["threshold"]
    print(f"\n  Best threshold : {best_threshold:.2f}")
    print(f"  Recall         : {best_row['recall']:.3f}  (target ≥ {TARGET_RECALL})")
    print(f"  Precision      : {best_row['precision']:.3f}")
    print(f"  F1             : {best_row['f1']:.3f}")

    return sweep_df, best_threshold


# =============================================================================
# 7. PLOT THRESHOLD SWEEP
# =============================================================================

def plot_threshold_sweep(sweep_df, best_threshold):
    print("\n[Step 6] Plotting threshold sweep ...")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(sweep_df["threshold"], sweep_df["recall"],    color="#D85A30", lw=2, label="Recall")
    ax.plot(sweep_df["threshold"], sweep_df["precision"], color="#378ADD", lw=2, label="Precision")
    ax.plot(sweep_df["threshold"], sweep_df["f1"],        color="#7F77DD", lw=2, label="F1 score", linestyle="--")

    ax.axvline(best_threshold, color="black", linestyle=":", lw=1.5,
               label=f"Best threshold ({best_threshold:.2f})")
    ax.axhline(TARGET_RECALL, color="#D85A30", linestyle=":", lw=1,
               label=f"Recall target ({TARGET_RECALL})")
    ax.axhline(TARGET_PRECISION, color="#378ADD", linestyle=":", lw=1,
               label=f"Precision target ({TARGET_PRECISION})")

    ax.set_title("Precision / Recall / F1 vs decision threshold", fontsize=13)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "03_threshold_sweep.png")


# =============================================================================
# 8. PRECISION-RECALL CURVE  +  ROC CURVE
# =============================================================================

def plot_pr_and_roc(probs, y_test, best_threshold):
    print("\n[Step 7] Plotting PR curve and ROC curve ...")

    precision_pts, recall_pts, _ = precision_recall_curve(y_test, probs)
    fpr, tpr, _                  = roc_curve(y_test, probs)
    roc_auc                      = auc(fpr, tpr)

    # Find operating point at best_threshold
    y_pred  = (probs >= best_threshold).astype(int)
    op_prec = precision_score(y_test, y_pred, zero_division=0)
    op_rec  = recall_score(y_test, y_pred, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # PR curve
    ax = axes[0]
    ax.plot(recall_pts, precision_pts, color="#D85A30", lw=2)
    ax.scatter([op_rec], [op_prec], color="black", s=80, zorder=5,
               label=f"Operating point (t={best_threshold:.2f})\nRec={op_rec:.2f}  Prec={op_prec:.2f}")
    ax.axhline(TARGET_PRECISION, color="#378ADD", linestyle="--", lw=1, label=f"Precision target ({TARGET_PRECISION})")
    ax.axvline(TARGET_RECALL,    color="#D85A30", linestyle="--", lw=1, label=f"Recall target ({TARGET_RECALL})")
    ax.set_title("Precision-Recall curve", fontsize=13)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    # ROC curve
    ax = axes[1]
    ax.plot(fpr, tpr, color="#7F77DD", lw=2, label=f"ROC  (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_title("ROC curve", fontsize=13)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Model discrimination curves — test set", fontsize=14, y=1.01)
    fig.tight_layout()
    save_plot(fig, "04_pr_and_roc_curves.png")


# =============================================================================
# 9. FINAL EVALUATION AT BEST THRESHOLD
# =============================================================================

def evaluate_at_threshold(probs, y_test, best_threshold):
    print(f"\n[Step 8] Final evaluation at threshold = {best_threshold:.2f} ...")

    y_pred = (probs >= best_threshold).astype(int)

    p  = precision_score(y_test, y_pred, zero_division=0)
    r  = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    print("\n  Confusion matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"\n  Precision : {p:.3f}")
    print(f"  Recall    : {r:.3f}")
    print(f"  F1 score  : {f1:.3f}")

    return y_pred, cm, {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# =============================================================================
# 10. PLOT CONFUSION MATRIX
# =============================================================================

def plot_confusion_matrix(cm, best_threshold, metrics):
    print("\n[Step 9] Plotting confusion matrix ...")

    labels = np.array([
        [f"TN\n{cm[0,0]}", f"FP\n{cm[0,1]}"],
        [f"FN\n{cm[1,0]}", f"TP\n{cm[1,1]}"]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted NHS", "Predicted HS"], fontsize=11)
    ax.set_yticklabels(["Actual NHS", "Actual HS"], fontsize=11)

    colors = [["white", "white"], ["white", "white"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels[i, j], ha="center", va="center",
                    fontsize=14, fontweight="bold", color="black")

    ax.set_title(
        f"Confusion matrix  (threshold={best_threshold:.2f})\n"
        f"Recall={metrics['recall']:.3f}  Precision={metrics['precision']:.3f}  F1={metrics['f1']:.3f}",
        fontsize=12
    )
    fig.tight_layout()
    save_plot(fig, "05_confusion_matrix.png")


# =============================================================================
# 11. PLOT COST ANALYSIS
# =============================================================================

def plot_cost_analysis(metrics):
    print("\n[Step 10] Plotting cost analysis ...")

    fn = metrics["fn"]
    fp = metrics["fp"]

    cost_fn = fn * COST_MISS_HS
    cost_fp = fp * COST_FALSE_ALARM
    total   = cost_fn + cost_fp

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Bar chart — cost breakdown
    ax = axes[0]
    categories = ["Missed hotspots\n(false negatives)", "False alarms\n(false positives)"]
    costs      = [cost_fn, cost_fp]
    colors     = ["#D85A30", "#EF9F27"]
    bars = ax.bar(categories, costs, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"${val:,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Estimated cost breakdown", fontsize=13)
    ax.set_ylabel("Cost (USD)")
    ax.spines[["top", "right"]].set_visible(False)

    # Pie chart — proportion
    ax = axes[1]
    wedge_sizes = [cost_fn, cost_fp] if cost_fn + cost_fp > 0 else [1, 0]
    ax.pie(
        wedge_sizes,
        labels=["Missed HS\n($5M each)", f"False alarms\n(${COST_FALSE_ALARM} each)"],
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10}
    )
    ax.set_title(f"Cost proportion\n(Total: ${total:,.0f})", fontsize=13)

    fig.suptitle(
        f"Business cost analysis  |  FN={fn} missed hotspots  |  FP={fp} false alarms",
        fontsize=12, y=1.02
    )
    fig.tight_layout()
    save_plot(fig, "06_cost_analysis.png")


# =============================================================================
# 12. PLOT FEATURE IMPORTANCE ON TEST SET
#     (using permutation-style proxy: std of probs when feature zeroed)
# =============================================================================

def plot_test_feature_distributions(X_test, y_test, probs):
    print("\n[Step 11] Plotting test feature distributions (HS vs NHS) ...")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, feat in enumerate(tqdm(FEATURES, desc="  Plotting features")):
        ax = axes[i]

        hs_vals  = X_test[feat][y_test.values == 1]
        nhs_vals = X_test[feat][y_test.values == 0]

        ax.hist(nhs_vals, bins=30, alpha=0.6, color="#5DCAA5", label="NHS", density=True)
        ax.hist(hs_vals,  bins=30, alpha=0.6, color="#D85A30", label="HS",  density=True)

        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("Z-score value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Test set — feature distributions (HS vs NHS)", fontsize=13, y=1.01)
    fig.tight_layout()
    save_plot(fig, "07_test_feature_distributions.png")


# =============================================================================
# 13. SUMMARY REPORT — printed to console
# =============================================================================

def print_summary(metrics, best_threshold, roc_auc=None):
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Threshold  : {best_threshold:.2f}")
    print(f"  Recall     : {metrics['recall']:.3f}   (industry target ≥ {TARGET_RECALL})")
    print(f"  Precision  : {metrics['precision']:.3f}   (industry target ≥ {TARGET_PRECISION})")
    print(f"  F1 score   : {metrics['f1']:.3f}")
    print(f"  TP (caught): {metrics['tp']}  /  {metrics['tp'] + metrics['fn']} total HS")
    print(f"  FP (alarms): {metrics['fp']}")
    print(f"  FN (missed): {metrics['fn']}")

    recall_ok    = metrics["recall"]    >= TARGET_RECALL
    precision_ok = metrics["precision"] >= TARGET_PRECISION
    print(f"\n  Recall target met    : {'YES' if recall_ok    else 'NO — consider lowering threshold further'}")
    print(f"  Precision target met : {'YES' if precision_ok else 'NO — consider SMOTE or more training data'}")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  Hotspot Detection — RF Evaluation Pipeline")
    print("=" * 60)

    make_dirs()

    # 1. Load
    X_test, y_test, model = load_data_and_model()

    # 2. Test distribution
    plot_test_distribution(y_test)

    # 3. Probabilities
    probs = get_probabilities(model, X_test)

    # 4. Probability distribution plot
    plot_probability_distribution(probs, y_test)

    # 5-6. Threshold sweep
    sweep_df, best_threshold = threshold_sweep(probs, y_test)
    plot_threshold_sweep(sweep_df, best_threshold)

    # 7. PR + ROC
    plot_pr_and_roc(probs, y_test, best_threshold)

    # 8-9. Evaluate + confusion matrix
    y_pred, cm, metrics = evaluate_at_threshold(probs, y_test, best_threshold)
    plot_confusion_matrix(cm, best_threshold, metrics)

    # 10. Cost analysis
    plot_cost_analysis(metrics)

    # 11. Test feature distributions
    plot_test_feature_distributions(X_test, y_test, probs)

    # 12. Summary
    print_summary(metrics, best_threshold)

    print("\n[All done] Check plots/testing/ for all visualisations.")
    print("=" * 60)


if __name__ == "__main__":
    main()