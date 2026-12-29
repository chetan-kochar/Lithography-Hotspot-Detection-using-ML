from pathlib import Path
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations
import pandas as pd
import random as rd
import seaborn as sns

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def bbox_distance(b1, b2):
    """
    Calculate edge-to-edge distance between two bounding boxes
    
    Args:
        b1, b2: Bounding box stats from cv.connectedComponentsWithStats
                Format: (x, y, w, h, area)
    
    Returns:
        float: Euclidean distance between closest edges
    """
    x1, y1, w1, h1, _ = b1
    x2, y2, w2, h2, _ = b2

    left   = x2 - (x1 + w1)
    right  = x1 - (x2 + w2)
    top    = y2 - (y1 + h1)
    bottom = y1 - (y2 + h2)

    dx = max(left, right, 0)
    dy = max(top, bottom, 0)

    return np.sqrt(dx*dx + dy*dy)


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_features(image_path, grid_size=256):
    """
    Extract 11 features from a layout image for hotspot detection
    
    Features:
        1. mean_intensity: Average pixel intensity (0-255)
        2. std_intensity: Standard deviation of pixel intensity
        3. white_pixel_ratio: Ratio of white pixels (pattern density)
        4. edge_density: Ratio of edge pixels (from Canny)
        5. num_components: Number of separate connected components
        6. avg_component_size: Average area of components
        7. std_component_size: Std dev of component areas
        8. avg_regional_intensity: Mean of grid-based local densities
        9. std_regional_intensity: Std dev of grid-based local densities
        10. avg_component_spacing: Average distance between components
        11. std_component_spacing: Std dev of component distances
    
    Args:
        image_path: Path to PNG image
        grid_size: Grid size for regional intensity features (default: 256)
        
    Returns:
        dict: Feature name -> value
    """
    features = {
        'mean_intensity': 0.0,
        'std_intensity': 0.0,
        'white_pixel_ratio': 0.0,
        'edge_density': 0.0,
        'num_components': 0,
        'avg_component_size': 0.0,
        'std_component_size': 0.0,
        'avg_regional_intensity': 0.0,
        'std_regional_intensity': 0.0,
        'avg_component_spacing': 0.0,
        'std_component_spacing': 0.0
    }
    
    # Load image
    img = cv.imread(image_path)
    if img is None:
        print(f"Warning: Could not load {image_path}")
        return features
    
    total_pixels = img.shape[0] * img.shape[1]
    
    # Convert to grayscale
    if len(img.shape) == 3:
        img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    

    # ========== GLOBAL INTENSITY FEATURES ==========
    
    # Feature 1: Mean intensity
    features["mean_intensity"] = np.mean(img)
    
    # Feature 2: Standard deviation of intensity
    features["std_intensity"] = np.std(img)
    
    
    # ========== BINARY THRESHOLD FOR PATTERN EXTRACTION ==========
    ret, thresh = cv.threshold(img, 128, 255, cv.THRESH_BINARY)
    
    # Feature 3: White pixel ratio (pattern density)
    features["white_pixel_ratio"] = np.count_nonzero(thresh) / total_pixels
    

    # ========== EDGE FEATURES ==========
    
    # Feature 4: Edge density
    edges = cv.Canny(img, 50, 150)
    features['edge_density'] = np.count_nonzero(edges) / total_pixels
    

    # ========== CONNECTED COMPONENT FEATURES ==========
    
    # Extract connected components with statistics
    retval, labels, stats, centroids = cv.connectedComponentsWithStats(thresh)
    
    # Feature 5: Number of connected components (exclude background)
    features['num_components'] = retval - 1
    
    # Component areas (exclude background component 0)
    comp_area = []
    for i in range(1, retval):
        comp_area.append(stats[i][4])  # stats[i][4] is the area
    
    if len(comp_area) > 0:
        comp_area = np.array(comp_area)
        
        # Feature 6: Average component size
        features['avg_component_size'] = np.mean(comp_area)
        
        # Feature 7: Standard deviation of component size
        features['std_component_size'] = np.std(comp_area)
    

    # ========== REGIONAL INTENSITY FEATURES ==========
    
    # Divide image into grids and compute local densities
    grid_intensity = []
    for vertical in range(0, img.shape[1], grid_size):
        for horizontal in range(0, img.shape[0], grid_size):
            grid = thresh[vertical:vertical+grid_size, horizontal:horizontal+grid_size]
            if grid.size > 0:
                grid_intensity.append(np.count_nonzero(grid) / grid.size)
    
    if len(grid_intensity) > 0:
        grid_intensity = np.array(grid_intensity)
        
        # Feature 8: Average regional intensity
        features['avg_regional_intensity'] = np.mean(grid_intensity)
        
        # Feature 9: Std dev of regional intensity (captures spatial variation)
        features['std_regional_intensity'] = np.std(grid_intensity)
    

    # ========== COMPONENT SPACING FEATURES ==========
    
    # Compute pairwise distances between all components
    if retval > 2:  # Need at least 2 components (excluding background)
        comp_dist = []
        for i, j in combinations(range(1, retval), 2):
            d = bbox_distance(stats[i], stats[j])
            comp_dist.append(d)
        
        if len(comp_dist) > 0:
            comp_dist = np.array(comp_dist)
            
            # Feature 10: Average component spacing
            features['avg_component_spacing'] = np.mean(comp_dist)
            
            # Feature 11: Std dev of component spacing
            features['std_component_spacing'] = np.std(comp_dist)
    
    return features


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_image_processing(image_path):
    """
    Visualize original image, edges, and connected components
    """
    img = cv.imread(image_path)
    if img is None:
        print(f"Error: Could not load {image_path}")
        return
    
    if len(img.shape) == 3:
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    else:
        gray = img
    
    ret, thresh = cv.threshold(gray, 128, 255, cv.THRESH_BINARY)
    edges = cv.Canny(gray, 50, 150)
    retval, labels, stats, centroids = cv.connectedComponentsWithStats(thresh)
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Original')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(thresh, cmap='gray')
    plt.title('Thresholded')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(edges, cmap='gray')
    plt.title('Edges Detected')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(labels, cmap='nipy_spectral')
    plt.title(f'Components: {retval-1}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_feature_distributions(df_hs, df_nhs, features_to_plot=None):
    """
    Plot histograms comparing HS and NHS feature distributions.
    
    Args:
        df_hs: DataFrame with HS features
        df_nhs: DataFrame with NHS features
        features_to_plot: List of feature names (default: all except 'label')
    """
    if features_to_plot is None:
        features_to_plot = [col for col in df_hs.columns if col != 'label']
    
    n_features = len(features_to_plot)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for idx, feature in enumerate(features_to_plot):
        ax = axes[idx]
        
        # Plot overlapping histograms
        ax.hist(df_hs[feature], bins=20, alpha=0.6, label='HS', color='red')
        ax.hist(df_nhs[feature], bins=20, alpha=0.6, label='NHS', color='blue')
        
        # Add mean lines
        ax.axvline(df_hs[feature].mean(), color='red', linestyle='--', linewidth=2, alpha=0.8)
        ax.axvline(df_nhs[feature].mean(), color='blue', linestyle='--', linewidth=2, alpha=0.8)
        
        ax.set_xlabel(feature)
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_boxplots(df, features_to_plot=None):
    """
    Plot boxplots comparing HS and NHS for each feature.
    
    Args:
        df: Combined DataFrame with 'label' column (1=HS, 0=NHS)
        features_to_plot: List of feature names (default: all except 'label')
    """
    if features_to_plot is None:
        features_to_plot = [col for col in df.columns if col != 'label']
    
    n_features = len(features_to_plot)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for idx, feature in enumerate(features_to_plot):
        ax = axes[idx]
        sns.boxplot(data=df, x='label', y=feature, ax=ax)
        ax.set_xticklabels(['NHS', 'HS'])
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()


def analyze_feature_importance(df_hs, df_nhs):
    """
    Compute various metrics to assess feature discriminative power.
    
    Returns:
        DataFrame with metrics for each feature
    """
    results = []
    
    for feature in df_hs.columns:
        hs_mean = df_hs[feature].mean()
        nhs_mean = df_nhs[feature].mean()
        hs_std = df_hs[feature].std()
        nhs_std = df_nhs[feature].std()
        
        # Absolute difference
        abs_diff = abs(hs_mean - nhs_mean)
        
        # Relative difference (%)
        if nhs_mean != 0:
            rel_diff = abs_diff / abs(nhs_mean) * 100
        else:
            rel_diff = 0
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((hs_std**2 + nhs_std**2) / 2)
        if pooled_std != 0:
            cohens_d = abs_diff / pooled_std
        else:
            cohens_d = 0
        
        results.append({
            'feature': feature,
            'hs_mean': hs_mean,
            'nhs_mean': nhs_mean,
            'abs_diff': abs_diff,
            'rel_diff_%': rel_diff,
            'cohens_d': cohens_d
        })
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('cohens_d', ascending=False)
    
    return df_results


# ============================================================================
# MAIN ANALYSIS PIPELINE
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("HOTSPOT DETECTION - FEATURE EXTRACTION & ANALYSIS")
    print("="*70)
    
    # ========== STEP 1: LOAD DATA ==========
    print("\n[1/5] Loading dataset paths...")
    
    hs_files = list(Path("iccad-official/iccad1/train/train_hs").glob("*.png"))
    nhs_files = list(Path("iccad-official/iccad1/train/train_nhs").glob("*.png"))
    
    print(f"Found {len(hs_files)} HS images")
    print(f"Found {len(nhs_files)} NHS images")
    
    # Sample 50 images from each class
    n_samples = 50
    hs_sample = rd.sample(hs_files, min(n_samples, len(hs_files)))
    nhs_sample = rd.sample(nhs_files, min(n_samples, len(nhs_files)))
    
    print(f"Sampled {len(hs_sample)} HS and {len(nhs_sample)} NHS images")
    
    # ========== STEP 2: EXTRACT FEATURES ==========
    print("\n[2/5] Extracting features...")
    
    hs_features = []
    for i, f in enumerate(hs_sample):
        if i % 10 == 0:
            print(f"  Processing HS: {i}/{len(hs_sample)}")
        hs_features.append(extract_features(str(f)))
    
    nhs_features = []
    for i, f in enumerate(nhs_sample):
        if i % 10 == 0:
            print(f"  Processing NHS: {i}/{len(nhs_sample)}")
        nhs_features.append(extract_features(str(f)))
    
    # Create DataFrames
    df_hs = pd.DataFrame(hs_features)
    df_nhs = pd.DataFrame(nhs_features)
    
    print("Feature extraction complete!")
    
    # ========== STEP 3: FEATURE IMPORTANCE ANALYSIS ==========
    print("\n[3/5] Analyzing feature importance...")
    
    feature_analysis = analyze_feature_importance(df_hs, df_nhs)
    
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE RANKING (by Cohen's d effect size)")
    print("="*70)
    print(feature_analysis.to_string(index=False))
    
    # ========== STEP 4: VISUALIZE DISTRIBUTIONS ==========
    print("\n[4/5] Generating visualizations...")
    
    # Select top 6 features by Cohen's d
    top_features = feature_analysis['feature'].head(6).tolist()
    
    print(f"\nTop 6 features: {top_features}")
    
    # Plot distributions for top features
    plot_feature_distributions(df_hs, df_nhs, top_features)
    
    # Create combined DataFrame with labels for boxplots
    df_hs['label'] = 1
    df_nhs['label'] = 0
    df_combined = pd.concat([df_hs, df_nhs], ignore_index=True)
    
    plot_boxplots(df_combined, top_features)
    
    # ========== STEP 5: SAVE RESULTS ==========
    print("\n[5/5] Saving results...")
    
    # Save feature DataFrames
    df_combined.to_csv('features_iccad1.csv', index=False)
    feature_analysis.to_csv('feature_importance.csv', index=False)
    
    print("Saved: features_iccad1.csv")
    print("Saved: feature_importance.csv")
    
    # ========== RECOMMENDATIONS ==========
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    strong_features = feature_analysis[feature_analysis['cohens_d'] > 0.5]['feature'].tolist()
    moderate_features = feature_analysis[(feature_analysis['cohens_d'] >= 0.3) & 
                                         (feature_analysis['cohens_d'] <= 0.5)]['feature'].tolist()
    weak_features = feature_analysis[feature_analysis['cohens_d'] < 0.3]['feature'].tolist()
    
    print(f"\nStrong features (Cohen's d > 0.5): {len(strong_features)}")
    for f in strong_features:
        print(f"  - {f}")
    
    print(f"\nModerate features (0.3 ≤ Cohen's d ≤ 0.5): {len(moderate_features)}")
    for f in moderate_features:
        print(f"  - {f}")
    
    print(f"\nWeak features (Cohen's d < 0.5): {len(weak_features)}")
    for f in weak_features:
        print(f"  - {f}")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    
    # ========== OPTIONAL: VISUALIZE SINGLE IMAGE ==========
    # Uncomment to see processing steps for a specific image
    # print("\nVisualizing processing steps for sample image...")
    # visualize_image_processing(str(hs_sample[0]))