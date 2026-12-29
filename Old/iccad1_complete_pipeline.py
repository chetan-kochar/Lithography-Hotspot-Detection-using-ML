"""
ICCAD-1 Hotspot Detection - Complete Pipeline (Modified)
Uses pre-extracted features with absolute Cohen's d > 0.8
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    recall_score, precision_score, f1_score, confusion_matrix,
    classification_report, roc_curve, roc_auc_score,
    precision_recall_curve
)
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BENCHMARK = 1
RANDOM_STATE = 42

# Features with absolute Cohen's d > 0.8 from train set analysis
SELECTED_FEATURES = [
    'num_components',
    'edge_density',
    'avg_regional_intensity',
    'mean_intensity',
    'white_pixel_ratio',
    'std_intensity',
    'avg_component_size',
    'std_regional_intensity'
]

# ============================================================================
# PART 1: LOAD AND FILTER DATA
# ============================================================================

def load_and_filter_data():
    """Load pre-extracted features and filter to selected features."""
    
    print("="*70)
    print("LOADING PRE-EXTRACTED FEATURES")
    print("="*70)
    
    # Load train and test data
    train_df = pd.read_csv("train_shuffled.csv")
    test_df = pd.read_csv("test_shuffled.csv")
    
    print(f"\nLoaded datasets:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Test:  {len(test_df)} samples")
    
    # Remove batch column if exists
    if 'batch' in train_df.columns:
        train_df = train_df.drop('batch', axis=1)
        print("  ✓ Removed 'batch' column from train")
    
    if 'batch' in test_df.columns:
        test_df = test_df.drop('batch', axis=1)
        print("  ✓ Removed 'batch' column from test")
    
    # Select only features with |Cohen's d| > 0.8
    print(f"\nSelecting features with |Cohen's d| > 0.8:")
    for feat in SELECTED_FEATURES:
        print(f"  ✓ {feat}")
    
    # Keep Label column and selected features
    columns_to_keep = SELECTED_FEATURES + ['Label']
    train_df = train_df[columns_to_keep]
    test_df = test_df[columns_to_keep]
    
    print(f"\nFiltered datasets:")
    print(f"  Features: {len(SELECTED_FEATURES)}")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Test:  {len(test_df)} samples")
    
    # Dataset statistics
    print(f"\nTrain set distribution:")
    print(f"  HS:  {len(train_df[train_df['Label'] == 1])} ({len(train_df[train_df['Label'] == 1])/len(train_df)*100:.1f}%)")
    print(f"  NHS: {len(train_df[train_df['Label'] == 0])} ({len(train_df[train_df['Label'] == 0])/len(train_df)*100:.1f}%)")
    print(f"  Imbalance: 1:{len(train_df[train_df['Label'] == 0])/len(train_df[train_df['Label'] == 1]):.1f}")
    
    print(f"\nTest set distribution:")
    print(f"  HS:  {len(test_df[test_df['Label'] == 1])} ({len(test_df[test_df['Label'] == 1])/len(test_df)*100:.1f}%)")
    print(f"  NHS: {len(test_df[test_df['Label'] == 0])} ({len(test_df[test_df['Label'] == 0])/len(test_df)*100:.1f}%)")
    print(f"  Imbalance: 1:{len(test_df[test_df['Label'] == 0])/len(test_df[test_df['Label'] == 1]):.1f}")
    
    return train_df, test_df


# ============================================================================
# PART 2: DATA PREPARATION WITH BALANCING
# ============================================================================

def prepare_balanced_data(train_df, target_ratio=3.0):
    """
    Balance training data by undersampling NHS.
    
    Args:
        train_df: Training DataFrame
        target_ratio: Target NHS:HS ratio (e.g., 3.0 for 1:3)
    """
    print("\n" + "="*70)
    print("DATA BALANCING")
    print("="*70)
    
    train_hs = train_df[train_df['Label'] == 1]
    train_nhs = train_df[train_df['Label'] == 0]
    
    n_hs = len(train_hs)
    n_nhs_original = len(train_nhs)
    
    print(f"\nOriginal imbalance: 1:{n_nhs_original/n_hs:.1f}")
    print(f"Target ratio: 1:{target_ratio:.1f}")
    
    # Undersample NHS
    n_nhs_target = int(n_hs * target_ratio)
    
    if n_nhs_target < n_nhs_original:
        train_nhs_balanced = resample(train_nhs, 
                                       n_samples=n_nhs_target,
                                       random_state=RANDOM_STATE,
                                       replace=False)
        print(f"\n✓ Undersampled NHS: {n_nhs_original} → {n_nhs_target}")
    else:
        train_nhs_balanced = train_nhs
        print(f"\n⚠ Target ratio too high, using all NHS samples")
    
    # Combine
    train_balanced = pd.concat([train_hs, train_nhs_balanced], ignore_index=True)
    
    # Shuffle
    train_balanced = train_balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    
    print(f"\nBalanced training set: {len(train_balanced)} samples")
    print(f"  HS: {len(train_hs)} ({len(train_hs)/len(train_balanced)*100:.1f}%)")
    print(f"  NHS: {len(train_nhs_balanced)} ({len(train_nhs_balanced)/len(train_balanced)*100:.1f}%)")
    print(f"  Final ratio: 1:{len(train_nhs_balanced)/len(train_hs):.1f}")
    
    # Extract features and labels
    X_train = train_balanced.drop('Label', axis=1).values
    y_train = train_balanced['Label'].values
    
    return X_train, y_train, train_balanced


# ============================================================================
# PART 3: HYPERPARAMETER TUNING
# ============================================================================

def hyperparameter_search(X_train, y_train, min_recall=0.90):
    """
    Search for best hyperparameters using Option C strategy:
    - Hard constraint: Recall ≥ 0.90
    - Optimize: Precision among models meeting constraint
    """
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING")
    print("="*70)
    print(f"\nStrategy: Recall ≥ {min_recall}, then maximize precision")
    
    # Reduced grid for faster iteration
    param_grid = {
        'n_estimators': [300],
        'max_depth': [30, None],
        'min_samples_split': [10],
        'min_samples_leaf': [2]
    }
    
    n_configs = len(param_grid['n_estimators']) * len(param_grid['max_depth']) * \
                len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])
    
    print(f"Testing {n_configs} configurations with 5-fold CV...")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    best_score = -np.inf
    best_params = None
    best_metrics = None
    
    config_num = 0
    
    for n_est in param_grid['n_estimators']:
        for max_d in param_grid['max_depth']:
            for min_split in param_grid['min_samples_split']:
                for min_leaf in param_grid['min_samples_leaf']:
                    config_num += 1
                    
                    rf = RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_split=min_split,
                        min_samples_leaf=min_leaf,
                        class_weight='balanced',
                        random_state=RANDOM_STATE,
                        n_jobs=-1
                    )
                    
                    # Cross-validation
                    recalls = []
                    precisions = []
                    
                    for train_idx, val_idx in skf.split(X_train, y_train):
                        X_tr, X_val = X_train[train_idx], X_train[val_idx]
                        y_tr, y_val = y_train[train_idx], y_train[val_idx]
                        
                        rf.fit(X_tr, y_tr)
                        y_proba = rf.predict_proba(X_val)[:, 1]
                        y_pred = (y_proba > 0.15).astype(int)
                        
                        recalls.append(recall_score(y_val, y_pred, pos_label=1, zero_division=0))
                        precisions.append(precision_score(y_val, y_pred, pos_label=1, zero_division=0))
                    
                    mean_recall = np.mean(recalls)
                    mean_precision = np.mean(precisions)
                    
                    # Option C scoring: precision if recall >= threshold, else penalty
                    if mean_recall >= min_recall:
                        score = mean_precision
                    else:
                        score = -(min_recall - mean_recall)
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'n_estimators': n_est,
                            'max_depth': max_d,
                            'min_samples_split': min_split,
                            'min_samples_leaf': min_leaf
                        }
                        best_metrics = {
                            'recall': mean_recall,
                            'precision': mean_precision,
                            'f1': 2 * mean_recall * mean_precision / (mean_recall + mean_precision) if (mean_recall + mean_precision) > 0 else 0
                        }
                    
                    if config_num % 10 == 0:
                        print(f"  Progress: {config_num}/{n_configs}...")
    
    print(f"\n✓ Tuning complete!")
    print(f"\nBest configuration (CV):")
    print(f"  {best_params}")
    print(f"  Recall:    {best_metrics['recall']:.4f}")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  F1:        {best_metrics['f1']:.4f}")
    
    if best_metrics['recall'] >= min_recall:
        print(f"\n✓ Meets recall ≥ {min_recall} constraint")
    else:
        print(f"\n⚠ Best recall {best_metrics['recall']:.4f} < {min_recall}")
        print("  Consider: Lower constraint or adjust balancing")
    
    return best_params, best_metrics


# ============================================================================
# PART 4: FINAL MODEL TRAINING
# ============================================================================

def train_final_model(X_train, y_train, best_params, feature_names):
    """Train final model on full balanced training set."""
    
    print("\n" + "="*70)
    print("FINAL MODEL TRAINING")
    print("="*70)
    
    rf = RandomForestClassifier(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("\nTraining on full balanced set...")
    rf.fit(X_train, y_train)
    print("✓ Model trained")
    
    # Feature importance
    importances = rf.feature_importances_
    feat_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    for _, row in feat_imp.iterrows():
        print(f"  {row['feature']:<25} {row['importance']:.4f}")
    
    return rf, feat_imp


# ============================================================================
# PART 5: EVALUATION
# ============================================================================

def evaluate_model(rf, X_test, y_test, feature_names):
    """Comprehensive evaluation on test set."""
    
    print("\n" + "="*70)
    print("TEST SET EVALUATION")
    print("="*70)
    
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]
    
    # Metrics
    recall = recall_score(y_test, y_pred, pos_label=1)
    precision = precision_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    
    print("\nPerformance Metrics:")
    print(f"  Recall (HS):    {recall:.4f} ({'✓ PASS' if recall >= 0.90 else '⚠ BELOW 0.90'})")
    print(f"  Precision (HS): {precision:.4f} ({'✓ GOOD' if precision >= 0.70 else '⚠ LOW'})")
    print(f"  F1 Score (HS):  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print("\nConfusion Matrix:")
    print(f"  TN: {tn:5d}  FP: {fp:5d}")
    print(f"  FN: {fn:5d}  TP: {tp:5d}")
    
    n_hs = tp + fn
    print(f"\n  Caught hotspots: {tp}/{n_hs} ({tp/n_hs*100:.1f}%)")
    print(f"  Missed hotspots: {fn}/{n_hs} ({fn/n_hs*100:.1f}%)")
    print(f"  False alarms: {fp}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['NHS', 'HS'], digits=4))
    
    # Visualizations
    plot_confusion_matrix(cm)
    plot_pr_curve(y_test, y_proba, recall, precision)
    plot_roc_curve(y_test, y_proba)
    
    return {
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'cm': cm
    }


def plot_confusion_matrix(cm):
    """Plot confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['NHS', 'HS'],
                yticklabels=['NHS', 'HS'])
    plt.title('Confusion Matrix - ICCAD-1 Test Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    tn, fp, fn, tp = cm.ravel()
    plt.text(0.5, -0.1, f'HS Recall: {tp/(tp+fn)*100:.1f}%',
             ha='center', transform=plt.gca().transAxes, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_iccad1.png', dpi=150)
    plt.show()


def plot_pr_curve(y_test, y_proba, recall, precision):
    """Plot Precision-Recall curve."""
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(rec, prec, linewidth=2, label='PR Curve')
    plt.scatter(recall, precision, c='red', s=100, zorder=5, label=f'Model (R={recall:.3f}, P={precision:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - ICCAD-1')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pr_curve_iccad1.png', dpi=150)
    plt.show()


def plot_roc_curve(y_test, y_proba):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC={auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - ICCAD-1')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve_iccad1.png', dpi=150)
    plt.show()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("ICCAD-1 HOTSPOT DETECTION - FILTERED FEATURES PIPELINE")
    print("="*70)
    
    # Step 1: Load and filter pre-extracted features
    train_df, test_df = load_and_filter_data()
    
    # Step 2: Prepare balanced training data
    X_train, y_train, train_balanced = prepare_balanced_data(train_df, target_ratio=3.0)
    
    # Step 3: Prepare test data
    X_test = test_df.drop('Label', axis=1).values
    y_test = test_df['Label'].values
    feature_names = test_df.drop('Label', axis=1).columns.tolist()
    
    print(f"\nFinal data:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test:  {X_test.shape}")
    
    # Step 4: Hyperparameter tuning
    best_params, cv_metrics = hyperparameter_search(X_train, y_train, min_recall=0.85)
    
    # Step 5: Train final model
    final_model, feat_importance = train_final_model(X_train, y_train, best_params, feature_names)
    
    # Step 6: Evaluate
    test_results = evaluate_model(final_model, X_test, y_test, feature_names)
    
    # Step 7: Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    
    train_balanced.to_csv('ICCAD1_train_balanced_filtered.csv', index=False)
    test_df.to_csv('ICCAD1_test_filtered.csv', index=False)
    feat_importance.to_csv('ICCAD1_feature_importance_filtered.csv', index=False)
    
    print("\n✓ Saved:")
    print("  - ICCAD1_train_balanced_filtered.csv")
    print("  - ICCAD1_test_filtered.csv")
    print("  - ICCAD1_feature_importance_filtered.csv")
    print("  - confusion_matrix_iccad1.png")
    print("  - pr_curve_iccad1.png")
    print("  - roc_curve_iccad1.png")
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"\nSelected Features (|Cohen's d| > 0.8):")
    for feat in feature_names:
        print(f"  - {feat}")
    
    print(f"\nTest Performance:")
    print(f"  Recall:    {test_results['recall']:.4f} ({test_results['recall']*100:.2f}%)")
    print(f"  Precision: {test_results['precision']:.4f} ({test_results['precision']*100:.2f}%)")
    print(f"  F1 Score:  {test_results['f1']:.4f}")
    
    tn, fp, fn, tp = test_results['cm'].ravel()
    print(f"\nCaught {tp} out of {tp+fn} hotspots ({tp/(tp+fn)*100:.1f}%)")
    print(f"False alarms: {fp}")
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)