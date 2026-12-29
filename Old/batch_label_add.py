import pandas as pd

train_df = pd.read_csv("Train.csv")
test_df = pd.read_csv("Test.csv")

# Batch sizes (HS + NHS combined, in order of concatenation)
train_batch_sizes = {
    1: 99 + 340,
    2: 174 + 5285,
    3: 909 + 4643,
    4: 95 + 4452,
    5: 26 + 2716
}

test_batch_sizes = {
    1: 226 + 4679,
    2: 498 + 41298,
    3: 1808 + 46333,
    4: 177 + 31890,
    5: 41 + 19327
}

def assign_batch_labels(df, batch_sizes):
    labels = []
    for batch, size in batch_sizes.items():
        labels.extend([batch] * size)
    
    if len(labels) != len(df):
        print(f"⚠️ Mismatch: expected {len(labels)}, got {len(df)}")
        return None
    
    df['batch'] = labels
    return df

train_df = assign_batch_labels(train_df, train_batch_sizes)
test_df = assign_batch_labels(test_df, test_batch_sizes)

if train_df is not None and test_df is not None:
    train_df.to_csv("Train_with_batch.csv", index=False)
    test_df.to_csv("Test_with_batch.csv", index=False)
    print("✓ Saved with batch labels")
    
    print("\nTrain batch counts:")
    print(train_df['batch'].value_counts().sort_index())
    print("\nTest batch counts:")
    print(test_df['batch'].value_counts().sort_index())