from pathlib import Path
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations
import pandas as pd
import random as rd

def cohens_d(group1, group2):
    # Pooled standard deviation
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))
    
    # Calculate Cohen's d
    d = abs((np.mean(group1) - np.mean(group2)) / pooled_std) if pooled_std > 0 else 0
    return d

def bbox_distance(b1, b2):
    x1, y1, w1, h1, _ = b1
    x2, y2, w2, h2, _ = b2

    left   = x2 - (x1 + w1)
    right  = x1 - (x2 + w2)
    top    = y2 - (y1 + h1)
    bottom = y1 - (y2 + h2)

    dx = max(left, right, 0)
    dy = max(top, bottom, 0)

    return np.sqrt(dx*dx + dy*dy)

def extract_features(image_path):
    dict= {
            'mean_intensity': 0.0,
            'std_intensity': 0.0,
            'white_pixel_ratio': 0.0,
            'edge_density': 0.0,
            'num_components': 0,
            'avg_component_size': 0.0,
            'std_component_size': 0.0,
            'std_regional_intensity': 0.0,
            'avg_regional_intensity': 0.0,
            'avg_component_spacing': 0.0,
            'std_component_spacing':0.0
            # 'Uniformaty_ratio':float
        }
    img = cv.imread(image_path)
    if img is not None:
        total_pixels = img.shape[0] * img.shape[1]
        if len(img.shape)==3:
            img = cv.cvtColor(img , cv.COLOR_BGR2GRAY)

        # Feature 1 - Mean intensity
        dict["mean_intensity"] = np.mean(img)

        # Feature 2 - Standard deviation of intensity
        dict["std_intensity"] = np.std(img)

        # Feature 3 - White pixel ratio
        ret, thresh = cv.threshold(img, 128, 255, cv.THRESH_BINARY)
        dict["white_pixel_ratio"] = np.count_nonzero(thresh) / total_pixels

        # Feature 4 - Edge density
        edges = cv.Canny(img , 50 ,150)
        dict['edge_density'] = np.count_nonzero(edges)/total_pixels

        # Feature 5 - Number of connected components
        retval , labels , stats , centroids = cv.connectedComponentsWithStats(thresh)
        dict['num_components'] = retval - 1

        # Feature 6 - Average component size
        comp_area = []
        for i in range(1 , retval):
            comp_area.append(stats[i][4])
        comp_area = np.array(comp_area)  
        dict['avg_component_size'] = np.mean(comp_area)

        # Feature 7 - Sandard Deviation of component size
        dict['std_component_size'] = np.std(comp_area)

        # Feature 8 - Sandard Deviation of Regional Intensity - 256x256 grid region

        grid_intensity = []
        grid_len = 256
        for vertical in range(0, img.shape[1], grid_len):
            for horizontal in range(0 ,img.shape[0] ,grid_len):
                grid = np.array( thresh[ vertical : vertical + grid_len , 
                                            horizontal : horizontal + grid_len ] )
                grid_intensity.append( np.count_nonzero(grid) / (grid_len**2) )
        grid_intensity = np.array(grid_intensity)
        dict['std_regional_intensity'] = np.std(grid_intensity)

        # Feature 9 - Avg Regional Intensity
        dict['avg_regional_intensity'] = np.mean(grid_intensity)

        # Feature 10 - Avg Component Spacing - edge to edge
        comp_dist = []
        for i, j in combinations(range(1, retval), 2):
            d = bbox_distance(stats[i], stats[j])
            comp_dist.append(d)
        comp_dist = np.array(comp_dist)
        dict['avg_component_spacing'] = np.mean(comp_dist)

        # Feature 11 - STD Component Spacing
        dict['std_component_spacing'] = np.std(comp_dist)

        # plt.figure(figsize=(10, 5))
        # plt.subplot(1, 3, 1)
        # plt.imshow(img, cmap='gray')
        # plt.title('Original')

        # plt.subplot(1, 3, 2)
        # plt.imshow(edges, cmap='gray')
        # plt.title('Edges Detected')

        # plt.subplot(1, 3, 3)
        # plt.imshow(labels, cmap='gray')
        # plt.title('Components Detected')
        #plt.show()

    return dict 

Path("plots").mkdir(exist_ok=True) 
# Extract features for train and test subsets
train_hs_files = list(Path("iccad-official/iccad1/train/train_hs").glob("*.png"))
train_nhs_files = list(Path("iccad-official/iccad1/train/train_nhs").glob("*.png"))
test_hs_files = list(Path("iccad-official/iccad1/test/test_hs").glob("*.png"))
test_nhs_files = list(Path("iccad-official/iccad1/test/test_nhs").glob("*.png"))

# Sample and extract features for train
train_hs_sample = rd.sample(train_hs_files, min(50, len(train_hs_files)))
train_nhs_sample = rd.sample(train_nhs_files, min(50, len(train_nhs_files)))
train_hs_features = [extract_features(str(f)) for f in train_hs_sample]
train_nhs_features = [extract_features(str(f)) for f in train_nhs_sample]

# Sample and extract features for test
test_hs_sample = rd.sample(test_hs_files, min(50, len(test_hs_files)))
test_nhs_sample = rd.sample(test_nhs_files, min(50, len(test_nhs_files)))
test_hs_features = [extract_features(str(f)) for f in test_hs_sample]
test_nhs_features = [extract_features(str(f)) for f in test_nhs_sample]

# Create DataFrames
train_df_hs = pd.DataFrame(train_hs_features)
train_df_nhs = pd.DataFrame(train_nhs_features)
test_df_hs = pd.DataFrame(test_hs_features)
test_df_nhs = pd.DataFrame(test_nhs_features)

# Calculate Cohen's d for each feature
feature_names = train_df_hs.columns
train_cohens_d = {}
test_cohens_d = {}

for feature in feature_names:
    train_cohens_d[feature] = cohens_d(train_df_hs[feature].values, train_df_nhs[feature].values)
    test_cohens_d[feature] = cohens_d(test_df_hs[feature].values, test_df_nhs[feature].values)

train_cohens_d_series = pd.Series(train_cohens_d).sort_values(ascending=False)
test_cohens_d_series = pd.Series(test_cohens_d).sort_values(ascending=False)

# Print and compare
print("*"*50)
print("\nCohen's d - Train Subset\n")
print(train_cohens_d_series)
print("#"*50)
print("\nCohen's d - Test Subset\n")
print(test_cohens_d_series)
print("*"*50)


# Comparison plot - Cohen's d Train vs Test
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Train Cohen's d
axes[0].bar(range(len(train_cohens_d_series)), train_cohens_d_series.values, color='steelblue')
axes[0].set_xticks(range(len(train_cohens_d_series)))
axes[0].set_xticklabels(train_cohens_d_series.index, rotation=45, ha='right')
axes[0].set_ylabel("Cohen's d")
axes[0].set_title("Cohen's d - Train Subset")
axes[0].grid(axis='y', alpha=0.3)
axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)

# Test Cohen's d
axes[1].bar(range(len(test_cohens_d_series)), test_cohens_d_series.values, color='coral')
axes[1].set_xticks(range(len(test_cohens_d_series)))
axes[1].set_xticklabels(test_cohens_d_series.index, rotation=45, ha='right')
axes[1].set_ylabel("Cohen's d")
axes[1].set_title("Cohen's d - Test Subset")
axes[1].grid(axis='y', alpha=0.3)
axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)

plt.tight_layout()
plt.savefig('plots/cohens_d_train_vs_test.png', dpi=300, bbox_inches='tight')
plt.show()

# Consistency plot - Direct comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(train_cohens_d_series))
width = 0.35

ax.bar(x - width/2, train_cohens_d_series.values, width, label='Train', color='steelblue')
ax.bar(x + width/2, test_cohens_d_series.values, width, label='Test', color='coral')

ax.set_xticks(x)
ax.set_xticklabels(train_cohens_d_series.index, rotation=45, ha='right')
ax.set_ylabel("Cohen's d")
ax.set_title("Cohen's d Consistency: Train vs Test")
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

plt.tight_layout()
plt.savefig('plots/cohens_d_consistency_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Difference plot - How much Cohen's d differs between train and test
difference = abs(train_cohens_d_series - test_cohens_d_series)
difference = difference.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(difference)), difference.values, color='darkgreen')
ax.set_xticks(range(len(difference)))
ax.set_xticklabels(difference.index, rotation=45, ha='right')
ax.set_ylabel('Absolute Difference')
ax.set_title("Consistency across Train/Test: Cohen's d Difference")
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/cohens_d_difference_train_test.png', dpi=300, bbox_inches='tight')
plt.show()