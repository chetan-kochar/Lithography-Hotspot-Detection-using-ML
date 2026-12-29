import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Load datasets
train_df = pd.read_csv("New\Dataset new\\new_Train.csv")
test_df = pd.read_csv("New/Dataset new/new_Test.csv")

# 2. Separate features and labels
X_train = train_df.drop("Label", axis=1)
y_train = train_df["Label"]

X_test = test_df.drop("Label", axis=1)
y_test = test_df["Label"]

# 3. Initialize and Fit the scaler ONLY on training data
print("Calculating mean and std from Training set...")
scaler = StandardScaler()
scaler.fit(X_train) 

# 4. Transform both datasets using the Training parameters
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test) 
print("Scaling complete.")

# 5. Reconstruct the DataFrames
z_train_set = pd.DataFrame(X_train_scaled, columns=X_train.columns)
z_train_set["Label"] = y_train.values

z_test_set = pd.DataFrame(X_test_scaled, columns=X_test.columns)
z_test_set["Label"] = y_test.values

# 6. Save the files
print("Saving normalized datasets...")
z_train_set.to_csv("z_train.csv", index=False)
z_test_set.to_csv("z_test.csv", index=False)
print("Process finished: z_train.csv and z_test.csv are ready.")