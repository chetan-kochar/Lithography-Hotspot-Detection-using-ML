import pandas as pd
import numpy as np

print("="*70)
print("DATA VALIDATION")
print("="*70)

# Load data
train_df = pd.read_csv("Train_with_batch.csv")
test_df = pd.read_csv("Test_with_batch.csv")

print("\n[1] Dataset Shapes:")
print(f"Train: {train_df.shape}")
print(f"Test: {test_df.shape}")

print("\n[2] Class Distribution:")
print("\nTrain:")
print(train_df['Label'].value_counts())
hs_train = (train_df['Label'] == 1).sum()
nhs_train = (train_df['Label'] == 0).sum()
print(f"Ratio (HS:NHS) = 1:{nhs_train/hs_train:.2f}")

print("\nTest:")
print(test_df['Label'].value_counts())
hs_test = (test_df['Label'] == 1).sum()
nhs_test = (test_df['Label'] == 0).sum()
print(f"Ratio (HS:NHS) = 1:{nhs_test/hs_test:.2f}")

print("\n[3] Missing Values:")
print(f"Train NaNs: {train_df.isnull().sum().sum()}")
print(f"Test NaNs: {test_df.isnull().sum().sum()}")

print("\n[4] Feature Ranges:")
print("\nTrain features:")
print(train_df.drop('Label', axis=1).describe())

print("\n[5] Sanity Check - Sample Data:")
print("\nFirst 3 HS samples:")
print(train_df[train_df['Label']==1].head(3))
print("\nFirst 3 NHS samples:")
print(train_df[train_df['Label']==0].head(3))

print("\n" + "="*70)
print("VALIDATION COMPLETE - Data looks good!" if train_df.isnull().sum().sum() == 0 else "⚠️ WARNING: Found NaN values!")
print("="*70)