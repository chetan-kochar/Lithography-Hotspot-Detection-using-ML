import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
from sklearn.metrics import (
    recall_score, 
    precision_score, 
    f1_score, 
    confusion_matrix,
    classification_report
)

# For SMOTE oversampling
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    print("⚠️  Warning: imbalanced-learn not installed. Run: pip install imbalanced-learn")
    SMOTE_AVAILABLE = False

# ============================================================================
# BALANCED SAMPLING STRATEGY
# ============================================================================

def balance_training_data(train_batch, target_ratio=5.0, max_imbalance=10.0):
    """
    Apply hybrid sampling strategy to handle extreme imbalance.
    
    Strategy:
    1. If imbalance > max_imbalance (e.g., 1:10):
       a. Undersample NHS to bring ratio closer to target
       b. Oversample HS with SMOTE to increase HS samples
    2. Otherwise, use data as-is
    
    Args:
        train_batch: Training DataFrame with 'Label' column
        target_ratio: Target NHS:HS ratio (default 5.0 = 1:5)
        max_imbalance: Apply resampling if ratio exceeds this
        
    Returns:
        X_train, y_train (balanced)
    """
    # Separate by class
    train_hs = train_batch[train_batch['Label'] == 1]
    train_nhs = train_batch[train_batch['Label'] == 0]
    
    n_hs = len(train_hs)
    n_nhs = len(train_nhs)
    current_ratio = n_nhs / n_hs if n_hs > 0 else float('inf')
    
    print(f"\n  Original training imbalance: 1:{current_ratio:.1f} ({n_hs} HS, {n_nhs} NHS)")
    
    # Check if resampling needed
    if current_ratio <= max_imbalance:
        print(f"  → No resampling needed (ratio ≤ 1:{max_imbalance})")
        X_train = train_batch.drop(['Label', 'batch'], axis=1).values
        y_train = train_batch['Label'].values
        return X_train, y_train
    
    print(f"  → Applying hybrid sampling (target ratio: 1:{target_ratio})...")
    
    # Step 1: Undersample NHS
    # Calculate how many NHS we need for target ratio
    target_nhs = int(n_hs * target_ratio)
    
    if target_nhs < n_nhs:
        print(f"     • Undersampling NHS: {n_nhs} → {target_nhs}")
        train_nhs_sampled = resample(train_nhs,
                                      n_samples=target_nhs,
                                      random_state=42,
                                      replace=False)
    else:
        train_nhs_sampled = train_nhs
        print(f"     • Keeping all NHS samples: {n_nhs}")
    
    # Step 2: Oversample HS with SMOTE (if available and beneficial)
    # Combine for initial balanced set
    train_balanced = pd.concat([train_hs, train_nhs_sampled])
    
    X_balanced = train_balanced.drop(['Label', 'batch'], axis=1).values
    y_balanced = train_balanced['Label'].values
    
    # Apply SMOTE if available and HS samples are still very low
    if SMOTE_AVAILABLE and n_hs < 100:
        try:
            # SMOTE to increase HS samples
            # Target: bring HS up while maintaining target_ratio
            target_hs = max(100, int(target_nhs / target_ratio))
            
            if target_hs > n_hs:
                print(f"     • Oversampling HS with SMOTE: {n_hs} → {target_hs}")
                
                smote = SMOTE(sampling_strategy={1: target_hs, 0: target_nhs},
                              random_state=42,
                              k_neighbors=min(5, n_hs - 1))  # Adjust k_neighbors for small datasets
                
                X_balanced, y_balanced = smote.fit_resample(X_balanced, y_balanced)
                
                n_hs_final = np.sum(y_balanced == 1)
                n_nhs_final = np.sum(y_balanced == 0)
                final_ratio = n_nhs_final / n_hs_final
                
                print(f"     • Final balanced set: {n_hs_final} HS, {n_nhs_final} NHS (ratio 1:{final_ratio:.1f})")
            else:
                print(f"     • Sufficient HS samples ({n_hs}), skipping SMOTE")
        
        except Exception as e:
            print(f"     ⚠️  SMOTE failed: {e}")
            print(f"     → Using undersampled data only")
    
    elif not SMOTE_AVAILABLE and n_hs < 100:
        print(f"     ⚠️  Low HS samples ({n_hs}) but SMOTE not available")
        print(f"     → Install: pip install imbalanced-learn")
    
    return X_balanced, y_balanced


# ============================================================================
# PER-BENCHMARK TRAINING AND EVALUATION
# ============================================================================

def train_and_evaluate_benchmark(batch, train_df, test_df, 
                                  target_ratio=5.0, 
                                  decision_threshold=0.5):
    """
    Train and evaluate Random Forest on a single benchmark with balanced sampling.
    
    Args:
        batch: Benchmark number (1-5)
        train_df: Full training DataFrame with 'batch' column
        test_df: Full test DataFrame with 'batch' column
        target_ratio: Target NHS:HS ratio for resampling (default 5.0)
        decision_threshold: Classification threshold (default 0.5, lower for more HS predictions)
        
    Returns:
        dict: Results for this benchmark
    """
    print(f"\n{'='*70}")
    print(f"BENCHMARK: ICCAD-{batch}")
    print(f"{'='*70}")
    
    # Filter data for this benchmark
    train_batch = train_df[train_df['batch'] == batch]
    test_batch = test_df[test_df['batch'] == batch]
    
    # Get test data (no resampling)
    X_test = test_batch.drop(['Label', 'batch'], axis=1).values
    y_test = test_batch['Label'].values
    
    n_hs_test = np.sum(y_test == 1)
    n_nhs_test = np.sum(y_test == 0)
    
    print(f"\nTest set: {len(y_test)} samples ({n_hs_test} HS, {n_nhs_test} NHS)")
    print(f"  Test imbalance: 1:{n_nhs_test/n_hs_test:.1f}")
    
    # Balance training data
    X_train, y_train = balance_training_data(train_batch, 
                                              target_ratio=target_ratio,
                                              max_imbalance=10.0)
    
    print(f"\nFinal training set: {len(y_train)} samples")
    print(f"  HS: {np.sum(y_train == 1)}, NHS: {np.sum(y_train == 0)}")
    
    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        class_weight='balanced',  # Still use class weighting
        random_state=42,
        n_jobs=-1
    )
    
    print(f"\nTraining model (with class_weight='balanced')...")
    rf.fit(X_train, y_train)
    print(f"✓ Model trained")
    
    # Make predictions with custom threshold
    y_proba = rf.predict_proba(X_test)[:, 1]  # Probability of HS class
    y_pred = (y_proba >= decision_threshold).astype(int)
    
    if decision_threshold != 0.5:
        print(f"  Using decision threshold: {decision_threshold}")
    
    # Calculate metrics
    recall_hs = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    precision_hs = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1_hs = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Print results
    print(f"\nResults:")
    print(f"  HS Recall:    {recall_hs:.4f} {'✓ PASS' if recall_hs >= 0.90 else '⚠ BELOW 0.90'}")
    print(f"  HS Precision: {precision_hs:.4f} {'✓ GOOD' if precision_hs >= 0.70 else '⚠ LOW'}")
    print(f"  HS F1:        {f1_hs:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (NHS correct):  {tn:6d}")
    print(f"  False Positives (False alarms): {fp:6d}")
    print(f"  False Negatives (Missed HS):    {fn:6d} ⚠️")
    print(f"  True Positives (HS caught):     {tp:6d} ✓")
    
    if n_hs_test > 0:
        miss_rate = fn / (fn + tp) * 100
        catch_rate = tp / (fn + tp) * 100
        print(f"\n  Caught hotspots: {tp}/{fn+tp} ({catch_rate:.1f}%)")
        print(f"  Missed hotspots: {fn}/{fn+tp} ({miss_rate:.1f}%)")
    
    return {
        'batch': batch,
        'train_samples_original': len(train_batch),
        'train_samples_balanced': len(y_train),
        'test_samples': len(y_test),
        'test_hs': n_hs_test,
        'recall': recall_hs,
        'precision': precision_hs,
        'f1': f1_hs,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'decision_threshold': decision_threshold,
        'model': rf
    }


# ============================================================================
# THRESHOLD TUNING (OPTIONAL)
# ============================================================================

def find_optimal_threshold(model, X_val, y_val, min_recall=0.90):
    """
    Find decision threshold that achieves minimum recall while maximizing precision.
    
    This is your Option C strategy applied per-benchmark.
    """
    thresholds = np.arange(0.05, 0.95, 0.05)
    best_threshold = 0.5
    best_precision = 0
    
    y_proba = model.predict_proba(X_val)[:, 1]
    
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        recall = recall_score(y_val, y_pred, pos_label=1, zero_division=0)
        precision = precision_score(y_val, y_pred, pos_label=1, zero_division=0)
        
        # If meets recall constraint, check if better precision
        if recall >= min_recall and precision > best_precision:
            best_precision = precision
            best_threshold = thresh
    
    return best_threshold


# ============================================================================
# AGGREGATE RESULTS
# ============================================================================

def compute_aggregate_metrics(results_list):
    """Compute aggregate metrics across all benchmarks."""
    print(f"\n{'='*70}")
    print("AGGREGATE METRICS")
    print(f"{'='*70}")
    
    df_results = pd.DataFrame(results_list)
    
    # Simple averages
    avg_recall = df_results['recall'].mean()
    avg_precision = df_results['precision'].mean()
    avg_f1 = df_results['f1'].mean()
    
    print("\n[1] Simple Average (Equal weight per benchmark):")
    print(f"  Recall:    {avg_recall:.4f}")
    print(f"  Precision: {avg_precision:.4f}")
    print(f"  F1:        {avg_f1:.4f}")
    
    # Weighted averages
    total_test = df_results['test_samples'].sum()
    weighted_recall = (df_results['recall'] * df_results['test_samples']).sum() / total_test
    weighted_precision = (df_results['precision'] * df_results['test_samples']).sum() / total_test
    weighted_f1 = (df_results['f1'] * df_results['test_samples']).sum() / total_test
    
    print("\n[2] Weighted Average (By test set size):")
    print(f"  Recall:    {weighted_recall:.4f}")
    print(f"  Precision: {weighted_precision:.4f}")
    print(f"  F1:        {weighted_f1:.4f}")
    
    # Total confusion matrix
    total_tp = df_results['tp'].sum()
    total_fp = df_results['fp'].sum()
    total_fn = df_results['fn'].sum()
    total_tn = df_results['tn'].sum()
    total_hs = df_results['test_hs'].sum()
    
    print("\n[3] Total Confusion Matrix (All Benchmarks Combined):")
    print(f"  True Negatives:  {total_tn:7d}")
    print(f"  False Positives: {total_fp:7d}")
    print(f"  False Negatives: {total_fn:7d} (Missed {total_fn}/{total_hs} = {total_fn/total_hs*100:.1f}%)")
    print(f"  True Positives:  {total_tp:7d} (Caught {total_tp}/{total_hs} = {total_tp/total_hs*100:.1f}%)")
    
    print(f"\n{'='*70}")
    
    return {
        'simple_avg': {'recall': avg_recall, 'precision': avg_precision, 'f1': avg_f1},
        'weighted_avg': {'recall': weighted_recall, 'precision': weighted_precision, 'f1': weighted_f1},
        'total_cm': {'tp': total_tp, 'fp': total_fp, 'fn': total_fn, 'tn': total_tn}
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_per_benchmark_results(results_df):
    """Plot recall, precision, F1 for each benchmark."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    benchmarks = [f'ICCAD-{i}' for i in results_df['batch']]
    
    # Recall
    axes[0].bar(benchmarks, results_df['recall'], color='steelblue')
    axes[0].axhline(y=0.90, color='red', linestyle='--', label='Target (0.90)')
    axes[0].set_ylabel('Recall')
    axes[0].set_title('HS Recall per Benchmark')
    axes[0].set_ylim([0, 1])
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Precision
    axes[1].bar(benchmarks, results_df['precision'], color='forestgreen')
    axes[1].axhline(y=0.70, color='red', linestyle='--', label='Target (0.70)')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('HS Precision per Benchmark')
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # F1
    axes[2].bar(benchmarks, results_df['f1'], color='coral')
    axes[2].set_ylabel('F1 Score')
    axes[2].set_title('HS F1 Score per Benchmark')
    axes[2].set_ylim([0, 1])
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("PER-BENCHMARK RANDOM FOREST WITH HYBRID SAMPLING")
    print("="*70)
    
    # Configuration
    TARGET_RATIO = 5.0  # Target NHS:HS ratio (1:5)
    DECISION_THRESHOLD = 0.5  # Can be adjusted per benchmark if needed
    
    print(f"\nConfiguration:")
    print(f"  Target training ratio: 1:{TARGET_RATIO}")
    print(f"  Decision threshold: {DECISION_THRESHOLD}")
    print(f"  Resampling applied when ratio > 1:10")
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv("Train_with_batch.csv")
    test_df = pd.read_csv("Test_with_batch.csv")
    print(f"✓ Loaded {len(train_df)} train samples, {len(test_df)} test samples")
    
    # Train and evaluate each benchmark
    results_list = []
    
    for batch in range(1, 6):
        result = train_and_evaluate_benchmark(
            batch, 
            train_df, 
            test_df,
            target_ratio=TARGET_RATIO,
            decision_threshold=DECISION_THRESHOLD
        )
        results_list.append(result)
    
    # Create results DataFrame
    results_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != 'model'}
        for r in results_list
    ])
    
    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY TABLE: ALL BENCHMARKS")
    print(f"{'='*70}\n")
    
    display_cols = ['batch', 'train_samples_balanced', 'test_samples', 'test_hs', 
                    'recall', 'precision', 'f1', 'fn', 'fp']
    print(results_df[display_cols].to_string(index=False))
    
    # Aggregate metrics
    aggregate_results = compute_aggregate_metrics(results_list)
    
    # Visualizations
    print("\nGenerating visualizations...")
    plot_per_benchmark_results(results_df)
    
    # Save results
    print("\nSaving results...")
    results_df.to_csv("per_benchmark_results_balanced.csv", index=False)
    print("✓ Saved per_benchmark_results_balanced.csv")
    
    # Final summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    
    wa = aggregate_results['weighted_avg']
    print(f"\nWeighted Average Performance:")
    print(f"  Recall:    {wa['recall']:.4f} ({wa['recall']*100:.2f}%)")
    print(f"  Precision: {wa['precision']:.4f} ({wa['precision']*100:.2f}%)")
    print(f"  F1 Score:  {wa['f1']:.4f}")
    
    total_cm = aggregate_results['total_cm']
    total_hs = total_cm['tp'] + total_cm['fn']
    print(f"\nTotal Performance:")
    print(f"  Caught {total_cm['tp']}/{total_hs} hotspots ({total_cm['tp']/total_hs*100:.1f}%)")
    print(f"  Missed {total_cm['fn']}/{total_hs} hotspots ({total_cm['fn']/total_hs*100:.1f}%)")
    print(f"  False alarms: {total_cm['fp']}")
    
    print(f"\n{'='*70}")
    print("Note: Install imbalanced-learn for SMOTE: pip install imbalanced-learn")
    print(f"{'='*70}")