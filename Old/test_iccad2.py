import pandas as pd
import numpy as np

train_df = pd.read_csv("Train_with_batch.csv")
test_df = pd.read_csv("Test_with_batch.csv")

# Filter ICCAD-2
train_2 = train_df[train_df['batch'] == 3]
test_2 = test_df[test_df['batch'] == 3]

print("ICCAD-2 Feature Distributions:")
print("\n" + "="*70)
print("TRAIN - HS:")
print(train_2[train_2['Label']==1].drop(['Label', 'batch'], axis=1).mean())

print("\nTRAIN - NHS:")
print(train_2[train_2['Label']==0].drop(['Label', 'batch'], axis=1).mean())

print("\n" + "="*70)
print("TEST - HS:")
print(test_2[test_2['Label']==1].drop(['Label', 'batch'], axis=1).mean())

print("\nTEST - NHS:")
print(test_2[test_2['Label']==0].drop(['Label', 'batch'], axis=1).mean())

print("\n" + "="*70)
print("FEATURE SHIFT (Train HS vs Test HS):")
train_hs_mean = train_2[train_2['Label']==1].drop(['Label', 'batch'], axis=1).mean()
test_hs_mean = test_2[test_2['Label']==1].drop(['Label', 'batch'], axis=1).mean()
shift = ((test_hs_mean - train_hs_mean) / train_hs_mean * 100).abs()
print(shift.sort_values(ascending=False))