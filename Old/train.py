import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    precision_recall_curve,
    roc_curve, 
    roc_auc_score,
    make_scorer,
    recall_score,
    precision_score,
    f1_score
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD DATA
# ============================================================================

def load_data():
    """Load preprocessed features from CSV files"""
    print("="*70)
    print("LOADING DATA")
    print("="*70)
    
    train_df = pd.read_csv("Train.csv")
    test_df = pd.read_csv("Test.csv")
    
    # Separate features and labels
    X_train = train_df.drop('Label', axis=1).values
    y_train = train_df['Label'].values
    
    X_test = test_df.drop('Label', axis=1).values
    y_test = test_df['Label'].values
    
    feature_names = train_df.drop('Label', axis=1).columns.tolist()
    
    print(f"\nTraining set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"  HS: {np.sum(y_train == 1)} ({np.sum(y_train == 1)/len(y_train)*100:.2f}%)")
    print(f"  NHS: {np.sum(y_train == 0)} ({np.sum(y_train == 0)/len(y_train)*100:.2f}%)")
    
    print(f"\nTest set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"  HS: {np.sum(y_test == 1)} ({np.sum(y_test == 1)/len(y_test)*100:.2f}%)")
    print(f"  NHS: {np.sum(y_test == 0)} ({np.sum(y_test == 0)/len(y_test)*100:.2f}%)")
    
    print(f"\nFeatures: {feature_names}")
    print("="*70)
    
    return X_train, y_train, X_test, y_test, feature_names


# ============================================================================
# 2. BASELINE MODEL
# ============================================================================

def train_baseline_model(X_train, y_train):
    """
    Train a baseline Random Forest with default parameters + class weighting.
    """
    print("\n" + "="*70)
    print("BASELINE MODEL (Default Hyperparameters)")
    print("="*70)
    
    # Simple Random Forest with class weighting
    rf_baseline = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,  # No limit on depth
        class_weight='balanced',  # Handle imbalance
        random_state=42,
        n_jobs=-1  # Use all CPU cores
    )
    
    print("\nTraining baseline model...")
    rf_baseline.fit(X_train, y_train)
    print("✓ Baseline model trained")
    
    return rf_baseline


def evaluate_baseline(model, X_train, y_train, X_test, y_test):
    """
    Quick evaluation of baseline model.
    """
    # Training performance
    y_train_pred = model.predict(X_train)
    train_recall_hs = recall_score(y_train, y_train_pred, pos_label=1)
    train_precision_hs = precision_score(y_train, y_train_pred, pos_label=1)
    
    # Test performance
    y_test_pred = model.predict(X_test)
    test_recall_hs = recall_score(y_test, y_test_pred, pos_label=1)
    test_precision_hs = precision_score(y_test, y_test_pred, pos_label=1)
    test_f1_hs = f1_score(y_test, y_test_pred, pos_label=1)
    
    print("\nBaseline Performance:")
    print(f"  Train - HS Recall: {train_recall_hs:.4f}, HS Precision: {train_precision_hs:.4f}")
    print(f"  Test  - HS Recall: {test_recall_hs:.4f}, HS Precision: {test_precision_hs:.4f}, F1: {test_f1_hs:.4f}")
    
    if test_recall_hs >= 0.90:
        print(f"\n✓ Baseline achieves recall ≥ 0.90 target!")
    else:
        print(f"\n⚠ Baseline recall ({test_recall_hs:.4f}) below 0.90 target - tuning needed")
    
    print("="*70)
    
    return {
        'test_recall': test_recall_hs,
        'test_precision': test_precision_hs,
        'test_f1': test_f1_hs
    }


# ============================================================================
# 3. HYPERPARAMETER TUNING WITH CUSTOM CONSTRAINT
# ============================================================================

def custom_score_with_constraint(y_true, y_pred, min_recall=0.90):
    """
    Custom scoring: Precision IF recall >= min_recall, else penalty.
    
    Strategy (Option C):
    - Hard constraint: Recall ≥ 0.90
    - Optimization: Maximize precision among models meeting constraint
    """
    recall = recall_score(y_true, y_pred, pos_label=1)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    
    if recall >= min_recall:
        # Meets constraint - return precision
        return precision
    else:
        # Penalty: return negative (lower is worse in sklearn)
        # Penalty proportional to how far below threshold
        return -(min_recall - recall)


def hyperparameter_tuning(X_train, y_train, min_recall=0.90):
    """
    Grid search with custom constraint-based scoring.
    """
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING (Option C: Recall ≥ 0.90, then maximize precision)")
    print("="*70)
    
    # TODO: Define hyperparameter grid
    # Experiment with these ranges:
    # n_estimators: Number of trees (more = better but slower)
    # max_depth: Tree depth (None = unlimited, int = limited)
    # min_samples_split: Minimum samples to split a node
    # min_samples_leaf: Minimum samples in leaf node
    
    param_grid = {
        'n_estimators': [100, 300],  # TODO: Adjust if needed
        'max_depth': [10, 20, 30, None],  # TODO: Adjust if needed
        'min_samples_split': [2, 5, 10],  # TODO: Adjust if needed
        'min_samples_leaf': [1, 2, 4]     # TODO: Adjust if needed
    }
    
    print(f"\nHyperparameter grid: {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])} configurations")
    print(f"Cross-validation: 5-fold stratified")
    print(f"Constraint: Recall ≥ {min_recall}")
    
    # Stratified K-Fold for imbalanced data
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Custom scorer
    custom_scorer = make_scorer(
        custom_score_with_constraint,
        min_recall=min_recall
    )
    
    best_score = -np.inf
    best_params = None
    best_metrics = None
    
    print("\nSearching for best hyperparameters...")
    print("(This may take several minutes...)")
    
    total_configs = len(param_grid['n_estimators']) * len(param_grid['max_depth']) * \
                    len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])
    current_config = 0
    
    # Manual grid search with progress tracking
    for n_est in tqdm(param_grid['n_estimators']):
        for max_d in param_grid['max_depth']:
            for min_split in param_grid['min_samples_split']:
                for min_leaf in param_grid['min_samples_leaf']:
                    current_config += 1
                    
                    # Create model
                    rf = RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_split=min_split,
                        min_samples_leaf=min_leaf,
                        class_weight='balanced',
                        random_state=42,
                        n_jobs=-1
                    )
                    
                    # Cross-validation
                    cv_results = cross_validate(
                        rf, X_train, y_train,
                        cv=skf,
                        scoring={
                            'custom': custom_scorer,
                            'recall': make_scorer(recall_score, pos_label=1),
                            'precision': make_scorer(precision_score, pos_label=1, zero_division=0),
                            'f1': make_scorer(f1_score, pos_label=1)
                        },
                        return_train_score=False
                    )

                    # print("Type of cv_results",type(cv_results))
                    # print("Length of cv_results",len(cv_results))
                    # print(cv_results)

                    # Average scores across folds
                    mean_custom = cv_results['test_custom'].mean()
                    mean_recall = cv_results['test_recall'].mean()
                    mean_precision = cv_results['test_precision'].mean()
                    mean_f1 = cv_results['test_f1'].mean()
                    
                    # Update best if better custom score
                    if mean_custom > best_score:
                        best_score = mean_custom
                        best_params = {
                            'n_estimators': n_est,
                            'max_depth': max_d,
                            'min_samples_split': min_split,
                            'min_samples_leaf': min_leaf
                        }
                        best_metrics = {
                            'recall': mean_recall,
                            'precision': mean_precision,
                            'f1': mean_f1,
                            'custom_score': mean_custom
                        }
                    
                    # Progress update every 10 configs
                    if current_config % 10 == 0:
                        print(f"  Progress: {current_config}/{total_configs} configurations tested...")
    
    print(f"\n✓ Hyperparameter search complete!")
    print(f"\nBest configuration (CV scores):")
    print(f"  Parameters: {best_params}")
    print(f"  Recall: {best_metrics['recall']:.4f}")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  F1: {best_metrics['f1']:.4f}")
    
    if best_metrics['recall'] >= min_recall:
        print(f"\n✓ Best model meets recall ≥ {min_recall} constraint")
    else:
        print(f"\n⚠ Warning: Best model has recall {best_metrics['recall']:.4f} < {min_recall}")
        print("  Consider: Relaxing constraint or adjusting hyperparameter ranges")
    
    print("="*70)
    
    return best_params, best_metrics


# ============================================================================
# 4. TRAIN FINAL MODEL
# ============================================================================

def train_final_model(X_train, y_train, best_params):
    """
    Train final model on full training set with best hyperparameters.
    """
    print("\n" + "="*70)
    print("TRAINING FINAL MODEL")
    print("="*70)
    
    print(f"\nUsing best hyperparameters: {best_params}")
    
    rf_final = RandomForestClassifier(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    print("\nTraining on full training set...")
    rf_final.fit(X_train, y_train)
    print("✓ Final model trained")
    print("="*70)
    
    return rf_final


# ============================================================================
# 5. COMPREHENSIVE EVALUATION
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """Plot confusion matrix with annotations."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['NHS', 'HS'], 
                yticklabels=['NHS', 'HS'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add percentages
    tn, fp, fn, tp = cm.ravel()
    total_nhs = tn + fp
    total_hs = fn + tp
    
    plt.text(0.5, -0.15, f'NHS Accuracy: {tn/total_nhs*100:.1f}%', 
             ha='center', transform=plt.gca().transAxes)
    plt.text(0.5, -0.20, f'HS Recall: {tp/total_hs*100:.1f}%', 
             ha='center', transform=plt.gca().transAxes, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    return cm


def plot_precision_recall_curve(y_true, y_proba):
    """Plot precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall (HS)')
    plt.ylabel('Precision (HS)')
    plt.title('Precision-Recall Curve')
    plt.grid(alpha=0.3)
    
    # Mark the default threshold (0.5)
    default_idx = np.argmin(np.abs(thresholds - 0.5))
    plt.scatter(recall[default_idx], precision[default_idx], 
                c='red', s=100, zorder=5, label=f'Default threshold (0.5)')
    
    # Mark 90% recall point
    recall_90_idx = np.argmin(np.abs(recall - 0.90))
    plt.scatter(recall[recall_90_idx], precision[recall_90_idx],
                c='green', s=100, zorder=5, label=f'90% recall point')
    
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_proba):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def comprehensive_evaluation(model, X_test, y_test):
    """
    Full evaluation suite: confusion matrix, metrics, curves.
    """
    print("\n" + "="*70)
    print("COMPREHENSIVE EVALUATION ON TEST SET")
    print("="*70)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # Probability of HS class
    
    # Confusion Matrix
    print("\n[1] Confusion Matrix:")
    cm = plot_confusion_matrix(y_test, y_pred, "Test Set Confusion Matrix")
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nTrue Negatives (NHS correctly identified): {tn}")
    print(f"False Positives (NHS wrongly flagged as HS): {fp}")
    print(f"False Negatives (HS missed): {fn} ⚠️")
    print(f"True Positives (HS correctly caught): {tp} ✓")
    
    # Classification Report
    print("\n[2] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['NHS', 'HS'], digits=4))
    
    # Key Metrics
    recall_hs = recall_score(y_test, y_pred, pos_label=1)
    precision_hs = precision_score(y_test, y_pred, pos_label=1)
    f1_hs = f1_score(y_test, y_pred, pos_label=1)
    
    print("\n[3] Key Metrics for HS Detection:")
    print(f"  Recall (HS):    {recall_hs:.4f} ({'✓ PASS' if recall_hs >= 0.90 else '✗ BELOW TARGET'})")
    print(f"  Precision (HS): {precision_hs:.4f} ({'✓ GOOD' if precision_hs >= 0.70 else '⚠ LOW'})")
    print(f"  F1 Score (HS):  {f1_hs:.4f}")
    
    # Industry context
    print("\n[4] Industry Context:")
    print(f"  Missed hotspots: {fn} out of {fn+tp} ({fn/(fn+tp)*100:.2f}%)")
    print(f"  False alarms: {fp} out of {fp+tn} NHS ({fp/(fp+tn)*100:.2f}%)")
    
    # Curves
    print("\n[5] Generating curves...")
    plot_precision_recall_curve(y_test, y_proba)
    plot_roc_curve(y_test, y_proba)
    
    print("="*70)
    
    return {
        'recall': recall_hs,
        'precision': precision_hs,
        'f1': f1_hs,
        'confusion_matrix': cm
    }


# ============================================================================
# 6. FEATURE IMPORTANCE ANALYSIS
# ============================================================================

def analyze_feature_importance(model, feature_names):
    """
    Extract and visualize feature importance from Random Forest.
    """
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nFeature Importance Ranking:")
    for i, idx in enumerate(indices):
        print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.ylabel('Importance')
    plt.title('Random Forest Feature Importance')
    plt.tight_layout()
    plt.show()
    
    print("\n💡 Interpretation:")
    print("  - Higher importance = feature is more useful for classification")
    print("  - Compare with Cohen's d ranking from Stage 2")
    print("  - Top features should align with your engineered features")
    print("="*70)
    
    return dict(zip(feature_names, importances))


# ============================================================================
# 7. ERROR ANALYSIS (Framework - You'll implement details)
# ============================================================================

def error_analysis_framework(model, X_test, y_test, test_df):
    """
    Framework for analyzing misclassified samples.
    
    TODO: After running this, you should:
    1. Load some false negative images (missed hotspots)
    2. Load some false positive images (false alarms)
    3. Visually inspect them
    4. Identify patterns in failures
    """
    print("\n" + "="*70)
    print("ERROR ANALYSIS FRAMEWORK")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    # Find misclassified indices
    false_negatives = np.where((y_test == 1) & (y_pred == 0))[0]
    false_positives = np.where((y_test == 0) & (y_pred == 1))[0]
    
    print(f"\nMisclassified samples:")
    print(f"  False Negatives (missed HS): {len(false_negatives)}")
    print(f"  False Positives (false alarms): {len(false_positives)}")
    
    # TODO: Implement detailed analysis
    print("\n📋 TODO for Error Analysis:")
    print("  1. Extract feature values for false negatives")
    print("  2. Compare with typical HS feature distributions")
    print("  3. Identify if missed hotspots have unusual feature values")
    print("  4. Repeat for false positives")
    print("  5. Visualize some misclassified images if possible")
    
    print("\n💡 Questions to answer:")
    print("  - Are missed hotspots near decision boundary?")
    print("  - Do false alarms share common characteristics?")
    print("  - Which features fail for misclassified samples?")
    
    print("="*70)
    
    return false_negatives, false_positives


# ============================================================================
# MAIN PIPELINE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("STAGE 3B: RANDOM FOREST TRAINING & EVALUATION")
    print("="*70)
    
    # Step 1: Load data
    X_train, y_train, X_test, y_test, feature_names = load_data()
    
    # Step 2: Baseline model
    baseline_model = train_baseline_model(X_train, y_train)
    baseline_results = evaluate_baseline(baseline_model, X_train, y_train, X_test, y_test)
    
    # Step 3: Hyperparameter tuning
    best_params, cv_metrics = hyperparameter_tuning(X_train, y_train, min_recall=0.90)
    
    # Step 4: Train final model
    final_model = train_final_model(X_train, y_train, best_params)
    
    # Step 5: Comprehensive evaluation
    test_results = comprehensive_evaluation(final_model, X_test, y_test)
    
    # Step 6: Feature importance
    feature_importance = analyze_feature_importance(final_model, feature_names)
    
    # Step 7: Error analysis framework
    test_df = pd.read_csv("Test.csv")
    fn_indices, fp_indices = error_analysis_framework(final_model, X_test, y_test, test_df)
    
    # Final summary
    print("\n" + "="*70)
    print("STAGE 3B COMPLETE - SUMMARY")
    print("="*70)
    print(f"\nBaseline Results:")
    print(f"  Test Recall: {baseline_results['test_recall']:.4f}")
    print(f"  Test Precision: {baseline_results['test_precision']:.4f}")
    
    print(f"\nFinal Model Results:")
    print(f"  Test Recall: {test_results['recall']:.4f}")
    print(f"  Test Precision: {test_results['precision']:.4f}")
    print(f"  Test F1: {test_results['f1']:.4f}")
    
    print(f"\nTop 3 Important Features:")
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feat, imp) in enumerate(sorted_features[:3], 1):
        print(f"  {i}. {feat}: {imp:.4f}")
    
    print("\n" + "="*70)
    print("Next: Analyze errors and prepare for Stage 4 (CNN comparison)")
    print("="*70)