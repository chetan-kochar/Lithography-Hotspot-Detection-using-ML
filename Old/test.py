import pandas as pd

train_df = pd.read_csv("Train_with_batch.csv")
test_df = pd.read_csv("Test.csv")

print("TRAINING SET - HS:")
print(train_df[train_df['Label']==1].drop('Label', axis=1).mean())

print("\nTRAINING SET - NHS:")
print(train_df[train_df['Label']==0].drop('Label', axis=1).mean())

print("\n" + "="*70)

print("TEST SET - HS:")
print(test_df[test_df['Label']==1].drop('Label', axis=1).mean())

print("\nTEST SET - NHS:")
print(test_df[test_df['Label']==0].drop('Label', axis=1).mean())

print(train_df.columns)