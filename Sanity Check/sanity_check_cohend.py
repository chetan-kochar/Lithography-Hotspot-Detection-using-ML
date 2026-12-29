from pathlib import Path
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations
import pandas as pd
import random as rd
import seaborn as sns

def cohens_d(group1, group2):
    # Calculate pooled standard deviation
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))
    
    # Calculate Cohen's d
    d = (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0
    return d

Path("Sanity Check plots").mkdir(exist_ok=True) 

# Create DataFrames
train_df_hs = pd.read_csv("sanity check dataset/new_Train_hs_shuffled.csv")
train_df_nhs = pd.read_csv("sanity check dataset/new_Train_nhs_shuffled.csv")
test_df_hs = pd.read_csv("sanity check dataset/new_Test_hs_shuffled.csv")
test_df_nhs = pd.read_csv("sanity check dataset/new_Test_nhs_shuffled.csv")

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
plt.savefig('Sanity Check plots/cohens_d_train_vs_test.png', dpi=300, bbox_inches='tight')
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
plt.savefig('Sanity Check plots/cohens_d_consistency_comparison.png', dpi=300, bbox_inches='tight')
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
plt.savefig('Sanity Check plots/cohens_d_difference_train_test.png', dpi=300, bbox_inches='tight')
plt.show()