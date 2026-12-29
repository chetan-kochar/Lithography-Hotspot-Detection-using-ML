from pathlib import Path
import pandas as pd
import numpy as np

# Load train and test data
train_df = pd.read_csv("Old/Train_with_batch.csv")
test_df = pd.read_csv("Old/Test_with_batch.csv")

# Filter for batch = 1 only
train_df = train_df[train_df['batch'] == 1].reset_index(drop=True)
test_df = test_df[test_df['batch'] == 1].reset_index(drop=True)

print("*"*50)
print("\nOriginal Data (batch = 1)")
print(f"Train HS: {len(train_df[train_df['Label'] == 1])}, NHS: {len(train_df[train_df['Label'] == 0])}")
print(f"Test HS: {len(test_df[test_df['Label'] == 1])}, NHS: {len(test_df[test_df['Label'] == 0])}")
print("*"*50)

# Separate HS and NHS from train and test
train_hs = train_df[train_df['Label'] == 1].copy()
train_nhs = train_df[train_df['Label'] == 0].copy()
test_hs = test_df[test_df['Label'] == 1].copy()
test_nhs = test_df[test_df['Label'] == 0].copy()

# Calculate original ratios for HS
total_hs_train = len(train_hs)
total_hs = len(train_hs) + len(test_hs)
hs_train_ratio = total_hs_train / total_hs

# Calculate original ratios for NHS
total_nhs_train = len(train_nhs)
total_nhs = len(train_nhs) + len(test_nhs)
nhs_train_ratio = total_nhs_train / total_nhs

print("\n" + "*"*50)
print("\nOriginal Ratios")
print(f"HS - Train: {hs_train_ratio:.2%}, Test: {(1-hs_train_ratio):.2%}")
print(f"NHS - Train: {nhs_train_ratio:.2%}, Test: {(1-nhs_train_ratio):.2%}")
print("*"*50)

# Combine HS from train and test
combined_hs = pd.concat([train_hs, test_hs], ignore_index=True)
print(f"\nCombined HS: {len(combined_hs)}")

# Combine NHS from train and test
combined_nhs = pd.concat([train_nhs, test_nhs], ignore_index=True)
print(f"Combined NHS: {len(combined_nhs)}")

# Shuffle HS
combined_hs = combined_hs.sample(frac=1, random_state=42).reset_index(drop=True)

# Shuffle NHS
combined_nhs = combined_nhs.sample(frac=1, random_state=42).reset_index(drop=True)

# Split HS back to train/test ratio
split_idx_hs = int(len(combined_hs) * hs_train_ratio)
new_train_hs = combined_hs[:split_idx_hs].copy()
new_test_hs = combined_hs[split_idx_hs:].copy()

# Split NHS back to train/test ratio
split_idx_nhs = int(len(combined_nhs) * nhs_train_ratio)
new_train_nhs = combined_nhs[:split_idx_nhs].copy()
new_test_nhs = combined_nhs[split_idx_nhs:].copy()

print("\n" + "*"*50)
print("\nNew Data (after shuffling and resplitting)")
print(f"New Train HS: {len(new_train_hs)}, New Test HS: {len(new_test_hs)}")
print(f"New Train NHS: {len(new_train_nhs)}, New Test NHS: {len(new_test_nhs)}")
print("*"*50)

# Save new shuffled datasets
new_train_hs.to_csv("new_Train_hs_shuffled.csv", index=False)
new_test_hs.to_csv("new_Test_hs_shuffled.csv", index=False)
new_train_nhs.to_csv("new_Train_nhs_shuffled.csv", index=False)
new_test_nhs.to_csv("new_Test_nhs_shuffled.csv", index=False)

print("\nFiles saved:")
print("  - new_Train_hs_shuffled.csv")
print("  - new_Test_hs_shuffled.csv")
print("  - new_Train_nhs_shuffled.csv")
print("  - new_Test_nhs_shuffled.csv")
print("*"*50)