# =============================================================================
# train_model.py
# Random Forest Training — Lithography Hotspot Detection
# Input : z_train.csv  (z-score normalised, 6 features + Label)
# Output: trained model saved to  models/rf_model.pkl
#         plots saved to          plots/training/
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for file-only saving
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import warnings

from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve, roc_curve, auc
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION  — edit these if anything changes
# =============================================================================

TRAIN_FILE   = "New/Dataset new/new_Train.csv"          # input file
LABEL_COL    = "Label"                # column name for HS/NHS label
MODEL_DIR    = "models"               # where to save the trained model
PLOT_DIR     = "New/new plots/training"       # where to save training plots

FEATURES = [
    "num_components",
    "avg_component_size",
    "edge_density",
    "std_regional_intensity",
    "mean_intensity",
    "white_pixel_ratio",
]

# Hybrid balancing ratios
SMOTE_RATIO      = 0.5    # after SMOTE:  HS / NHS  (oversample minority)
UNDERSAMPLE_RATIO = 0.67  # after undersample: HS / NHS  (~1:1.5 ratio, must be > SMOTE_RATIO)

# Random Forest hyperparameters (from your Stage 3B tuning)
RF_PARAMS = {
    "n_estimators"     : 300,
    "max_depth"        : 10,
    "min_samples_leaf" : 2,
    "class_weight"     : "balanced",
    "random_state"     : 42,
    "n_jobs"           : -1,
}

CV_FOLDS = 5
RANDOM_STATE = 42

# =============================================================================
# 1. HELPERS
# =============================================================================

def make_dirs():
    """Create output folders if they don't exist."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f"[Setup] Folders ready: '{MODEL_DIR}/'  '{PLOT_DIR}/'")


def save_plot(fig, filename, subdir=""):
    """Save a figure with tight layout to the plots folder."""
    folder = os.path.join(PLOT_DIR, subdir) if subdir else PLOT_DIR
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {path}")


# =============================================================================
# 2. LOAD DATA
# =============================================================================

def load_data():
    print("\n[Step 1] Loading training data ...")
    df = pd.read_csv(TRAIN_FILE)
    print(f"  Rows: {len(df)}  |  Columns: {list(df.columns)}")

    X = df[FEATURES].copy()
    y = df[LABEL_COL].copy()

    hs  = y.sum()
    nhs = (y == 0).sum()
    print(f"  Class counts →  HS: {hs}   NHS: {nhs}   Ratio 1:{nhs//hs}")
    return X, y


# =============================================================================
# 3. PLOT RAW CLASS DISTRIBUTION
# =============================================================================

def plot_class_distribution(y):
    print("\n[Step 2] Plotting class distribution ...")

    counts = pd.Series(y).value_counts().sort_index()
    labels = ["NHS (0)", "HS (1)"]
    colors = ["#5DCAA5", "#D85A30"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(val), ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_title("Training set — class distribution (before balancing)", fontsize=13)
    ax.set_ylabel("Sample count")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    save_plot(fig, "01_class_distribution.png")


# =============================================================================
# 4. PLOT FEATURE DISTRIBUTIONS (HS vs NHS)
# =============================================================================

def plot_feature_distributions(X, y):
    print("\n[Step 3] Plotting feature distributions (HS vs NHS) ...")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, feat in enumerate(tqdm(FEATURES, desc="  Plotting features")):
        ax = axes[i]
        hs_vals  = X[feat][y == 1]
        nhs_vals = X[feat][y == 0]

        ax.hist(nhs_vals, bins=30, alpha=0.6, color="#5DCAA5", label="NHS", density=True)
        ax.hist(hs_vals,  bins=30, alpha=0.6, color="#D85A30", label="HS",  density=True)

        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("Z-score value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Feature distributions — HS vs NHS (z-score normalised)", fontsize=13, y=1.01)
    fig.tight_layout()
    save_plot(fig, "02_feature_distributions.png")


# =============================================================================
# 5. PLOT FEATURE CORRELATION HEATMAP
# =============================================================================

def plot_correlation_heatmap(X):
    print("\n[Step 4] Plotting feature correlation heatmap ...")

    corr = X[FEATURES].corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, vmin=-1, vmax=1,
        linewidths=0.5, ax=ax, square=True,
        annot_kws={"size": 10}
    )
    ax.set_title("Feature correlation matrix", fontsize=13)
    fig.tight_layout()
    save_plot(fig, "03_feature_correlation.png")


# =============================================================================
# 6. HYBRID BALANCING  (SMOTE + RandomUnderSampler)
# =============================================================================

def apply_hybrid_balancing(X, y):
    print("\n[Step 5] Applying hybrid balancing (SMOTE → undersample) ...")

    print(f"  Before →  HS: {y.sum()}   NHS: {(y==0).sum()}")

    # Step 1: SMOTE — oversample HS
    smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)
    X_sm, y_sm = smote.fit_resample(X, y)
    print(f"  After SMOTE →  HS: {y_sm.sum()}   NHS: {(y_sm==0).sum()}")

    # Step 2: Undersample NHS
    rus = RandomUnderSampler(sampling_strategy=UNDERSAMPLE_RATIO, random_state=RANDOM_STATE)
    X_bal, y_bal = rus.fit_resample(X_sm, y_sm)
    print(f"  After undersample →  HS: {y_bal.sum()}   NHS: {(y_bal==0).sum()}")

    return X_bal, y_bal


# =============================================================================
# 7. PLOT BALANCED CLASS DISTRIBUTION
# =============================================================================

def plot_balanced_distribution(y_before, y_after):
    print("\n[Step 6] Plotting before/after balancing comparison ...")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, y_data, title in zip(
        axes,
        [y_before, y_after],
        ["Before balancing", "After hybrid balancing"]
    ):
        counts = pd.Series(y_data).value_counts().sort_index()
        colors = ["#5DCAA5", "#D85A30"]
        bars = ax.bar(["NHS", "HS"], counts.values, color=colors, width=0.5, edgecolor="white")
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                    str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("Sample count")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Class balance — before vs after hybrid (SMOTE + undersample)", fontsize=13)
    fig.tight_layout()
    save_plot(fig, "04_balancing_comparison.png")


# =============================================================================
# 8. CROSS-VALIDATION
# =============================================================================

def run_cross_validation(X_bal, y_bal, model):
    print("\n[Step 7] Running 5-fold stratified cross-validation ...")

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Manual loop so we can show tqdm progress
    cv_results = {"precision": [], "recall": [], "f1": []}

    for fold, (train_idx, val_idx) in enumerate(
        tqdm(skf.split(X_bal, y_bal), total=CV_FOLDS, desc="  CV folds")
    ):
        X_tr, X_val = X_bal[train_idx], X_bal[val_idx]
        y_tr, y_val = y_bal[train_idx], y_bal[val_idx]

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)

        cv_results["precision"].append(precision_score(y_val, y_pred, zero_division=0))
        cv_results["recall"].append(recall_score(y_val, y_pred, zero_division=0))
        cv_results["f1"].append(f1_score(y_val, y_pred, zero_division=0))

    print("\n  CV Results (mean ± std):")
    for metric, vals in cv_results.items():
        print(f"    {metric:12s}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")

    return cv_results


# =============================================================================
# 9. PLOT CV RESULTS
# =============================================================================

def plot_cv_results(cv_results):
    print("\n[Step 8] Plotting CV results ...")

    metrics = list(cv_results.keys())
    means   = [np.mean(cv_results[m]) for m in metrics]
    stds    = [np.std(cv_results[m])  for m in metrics]
    colors  = ["#378ADD", "#D85A30", "#7F77DD"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(metrics, means, yerr=stds, color=colors, capsize=6,
                  edgecolor="white", width=0.5, error_kw={"linewidth": 2})

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_title(f"{CV_FOLDS}-fold CV scores on balanced training set", fontsize=13)
    ax.set_ylabel("Score")
    ax.axhline(0.9, color="green", linestyle="--", linewidth=1, label="Industry target (0.90)")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "05_cv_scores.png")


# =============================================================================
# 10. TRAIN FINAL MODEL ON ALL BALANCED DATA
# =============================================================================

def train_final_model(X_bal, y_bal, model):
    print("\n[Step 9] Training final model on all balanced data ...")
    model.fit(X_bal, y_bal)
    print("  Training complete.")
    return model


# =============================================================================
# 11. PLOT FEATURE IMPORTANCE
# =============================================================================

def plot_feature_importance(model):
    print("\n[Step 10] Plotting RF feature importance ...")

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    sorted_feats = [FEATURES[i] for i in indices]
    sorted_imp   = importances[indices]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#D85A30" if i == 0 else "#378ADD" for i in range(len(sorted_feats))]
    bars = ax.barh(sorted_feats[::-1], sorted_imp[::-1], color=colors[::-1], edgecolor="white")

    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_title("RF feature importance (mean decrease in impurity)", fontsize=13)
    ax.set_xlabel("Importance score")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(fig, "06_feature_importance.png")


# =============================================================================
# 12. SAVE MODEL
# =============================================================================

def save_model(model):
    path = os.path.join(MODEL_DIR, "rf_model.pkl")
    joblib.dump(model, path)
    print(f"\n[Done] Model saved → {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  Hotspot Detection — RF Training Pipeline")
    print("=" * 60)

    make_dirs()

    # 1. Load
    X, y = load_data()

    # 2-4. Visualise raw data
    plot_class_distribution(y)
    plot_feature_distributions(X, y)
    plot_correlation_heatmap(X)

    # 5-6. Balance
    X_bal, y_bal = apply_hybrid_balancing(X, y)
    plot_balanced_distribution(y, y_bal)

    # Convert to numpy for sklearn
    X_bal = X_bal.values if hasattr(X_bal, "values") else X_bal
    y_bal = y_bal.values if hasattr(y_bal, "values") else y_bal

    # 7-9. CV + train
    model = RandomForestClassifier(**RF_PARAMS)
    cv_results = run_cross_validation(X_bal, y_bal, model)
    plot_cv_results(cv_results)

    # 10. Final train
    model = train_final_model(X_bal, y_bal, model)

    # 11. Feature importance
    plot_feature_importance(model)

    # 12. Save
    save_model(model)

    print("\n[All done] Check plots/training/ for all visualisations.")
    print("=" * 60)


if __name__ == "__main__":
    main()