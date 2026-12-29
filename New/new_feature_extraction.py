from pathlib import Path
import cv2 as cv
import numpy as np
from itertools import combinations
import pandas as pd
import random as rd
from tqdm import tqdm
from multiprocessing import Pool

def extract_features(img_path , grid_size=256):
    """
    Args : grid_siz e - Grid length for Regional Intensity Calculation ,
            Total Grid Area = grid_size**2

    Return : Dictionary of 6 features

    """

    features = {
        'num_components': 0,
        'avg_component_size': 0.0,
        'edge_density': 0.0,
        'std_regional_intensity': 0.0,
        'mean_intensity': 0.0,
        'white_pixel_ratio': 0.0,
    }

    # Load image
    img = cv.imread(img_path)
    if img is None:
        print(f"Warning: Could not load {img_path}")
        return features
    
    total_pixels = img.shape[0] * img.shape[1]
    
    # Convert to grayscale
    if len(img.shape) == 3:
        img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    ret, thresh = cv.threshold(img, 128, 255, cv.THRESH_BINARY)
    edges = cv.Canny(img, 50, 150)
    
    retval, labels, stats, centroids = cv.connectedComponentsWithStats(thresh)

    # Number of Components
    features['num_components'] = retval - 1

    # AVerage COmponent Size
    if retval > 1:
        comp_area = stats[1:, 4]  # Vectorized: get all areas at once
        features['avg_component_size'] = np.mean(comp_area)

    # Edges Density
    features['edge_density'] = np.count_nonzero(edges) / total_pixels

    # STD regional intensity - Vectorized
    grid_intensity = []
    rows = np.arange(0, img.shape[0], grid_size)
    cols = np.arange(0, img.shape[1], grid_size)
    
    for h in rows:
        for v in cols:
            grid = thresh[h:h+grid_size, v:v+grid_size]
            if grid.size > 0:
                grid_intensity.append(np.count_nonzero(grid) / grid.size)
    
    if len(grid_intensity) > 0:
        features['std_regional_intensity'] = np.std(grid_intensity)

    # Mean Intensity
    features["mean_intensity"] = np.mean(img)

    # WHite Pixel Ratio
    features["white_pixel_ratio"] = np.count_nonzero(thresh) / total_pixels


    return features

def extract_files(batch):
    """
    Args : batch - Batch no to fetch
            eg => batch =1 means ICCAD1

    Return : List of hs_train_files , nhs_train_files , hs_test_files , nhs_test_files

    """

    hs_train_files = list(Path(f"iccad-official/iccad{batch}/train/train_hs").glob("*.png"))
    nhs_train_files = list(Path(f"iccad-official/iccad{batch}/train/train_nhs").glob("*.png"))

    hs_test_files = list(Path(f"iccad-official/iccad{batch}/test/test_hs").glob("*.png"))
    nhs_test_files = list(Path(f"iccad-official/iccad{batch}/test/test_nhs").glob("*.png"))

    if not any([hs_train_files, nhs_train_files, hs_test_files, nhs_test_files]):
        print(f"Warning: No files found for ICCAD{batch}")

    print("#"*50)
    print(f"Found {len(hs_train_files)} HS images in ICCAD{batch}/Train")
    print(f"Found {len(nhs_train_files)} NHS images in ICCAD{batch}/Train")
    print(f"Found {len(hs_test_files)} HS images in ICCAD{batch}/Test")
    print(f"Found {len(nhs_test_files)} NHS images in ICCAD{batch}/Test")
    print("#"*50)

    return [hs_train_files , nhs_train_files , hs_test_files , nhs_test_files]

def DF_create_and_label_encoder(Li , hotspot=True , Labelling=True):
    df = pd.DataFrame(Li)
    if Labelling:
        df["Label"] = 1 if hotspot else 0
    return df

train_list = []
test_list = []

# ICCAD-1 to ICCAD-5
# for batch_no in tqdm(range(1, 6), desc="Processing Batches", position=0, leave=True):
batch_no=1    
hs_train_files , nhs_train_files , hs_test_files , nhs_test_files = extract_files(batch_no)

# TRAINING SET
print(f"\nAcquiring HS Training Data for ICCAD-{batch_no}")
hs_train_features = [extract_features(str(f)) for f in tqdm(hs_train_files, desc="HS Train", position=1, leave=False)]
print("HS Training Data Acquired !!")

print(f"Acquiring NHS Training Data for ICCAD-{batch_no}") 
nhs_train_features = [extract_features(str(f)) for f in tqdm(nhs_train_files, desc="NHS Train", position=1, leave=False)]
print("NHS Training Data Acquired !!")

# TESTING SET
print(f"Acquiring HS Testing Data for ICCAD-{batch_no}")
hs_test_features = [extract_features(str(f)) for f in tqdm(hs_test_files, desc="HS Test", position=1, leave=False)]
print("HS Testing Data Acquired !!")

print(f"Acquiring NHS Testing Data for ICCAD-{batch_no}")   
nhs_test_features = [extract_features(str(f)) for f in tqdm(nhs_test_files, desc="NHS Test", position=1, leave=False)]
print("NHS Testing Data Acquired !!")

df_hs_train = DF_create_and_label_encoder(hs_train_features)
df_nhs_train = DF_create_and_label_encoder(nhs_train_features , False)
df_hs_test = DF_create_and_label_encoder(hs_test_features)
df_nhs_test = DF_create_and_label_encoder(nhs_test_features , False)
print("Dataframes Created !!")

temp_Train_df = pd.concat([df_hs_train, df_nhs_train], ignore_index=True)
print(f"Training Dataset Ready for ICCAD{batch_no}!!")
temp_Test_df = pd.concat([df_hs_test, df_nhs_test], ignore_index=True)
print(f"Testing Dataset Ready for ICCAD{batch_no}!!")

train_list.append(temp_Train_df)
test_list.append(temp_Test_df)

Train_df = pd.concat(train_list, ignore_index=True)
print("Combined Training set Created !!")

Test_df = pd.concat(test_list, ignore_index=True)
print("Combined Testing set Created !!")

print("*"*50)
print("Training Dataset Stats\n")
print(Train_df.describe())
print("*"*50)
print("Testing Dataset Stats\n")
print(Test_df.describe())

print("\nSaving Train.csv")
Train_df.to_csv("Train.csv", index=False)
print("Saved !!")

print("\nSaving Test.csv")
Test_df.to_csv("Test.csv", index=False)
print("Saved !!")