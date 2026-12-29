import pandas as pd
from sklearn.utils import shuffle

train_df_hs = pd.read_csv("sanity check dataset/new_Train_hs_shuffled.csv")
train_df_nhs = pd.read_csv("sanity check dataset/new_Train_nhs_shuffled.csv")
test_df_hs = pd.read_csv("sanity check dataset/new_Test_hs_shuffled.csv")
test_df_nhs = pd.read_csv("sanity check dataset/new_Test_nhs_shuffled.csv")
print("Loaded")
train_df_shuffled = pd.concat([train_df_hs, train_df_nhs])
train_df_shuffled  = shuffle(train_df_shuffled)
print("Train ready")
test_df_shuffled = pd.concat([test_df_hs, test_df_nhs])
test_df_shuffled  = shuffle(test_df_shuffled)
print("Test ready")
train_df_shuffled.to_csv("train_shuffled", index=False)
test_df_shuffled.to_csv("test_shuffled", index=False)
print("Saved")

