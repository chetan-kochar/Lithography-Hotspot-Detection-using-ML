from pathlib import Path
import cv2 as cv
import matplotlib.pyplot as plt


counter_dic = {"iccad1":{"test_hs":0 , "test_nhs":0 , "train_hs":0 , "train_nhs":0},
               "iccad2":{"test_hs":0 , "test_nhs":0 , "train_hs":0 , "train_nhs":0},
               "iccad3":{"test_hs":0 , "test_nhs":0 , "train_hs":0 , "train_nhs":0},
               "iccad4":{"test_hs":0 , "test_nhs":0 , "train_hs":0 , "train_nhs":0},
               "iccad5":{"test_hs":0 , "test_nhs":0 , "train_hs":0 , "train_nhs":0}
               }

def count_samples(counter_dic, base_path, batch_range=range(1, 6)):
    #Count samples in test_hs, test_nhs, train_hs, and train_nhs folders
    for batch_no in batch_range:
        batch_path = f"{base_path}\\iccad{batch_no}"
        
        # Folder paths
        paths = {
            'test_hs': f"{batch_path}\\test\\test_hs",
            'test_nhs': f"{batch_path}\\test\\test_nhs",
            'train_hs': f"{batch_path}\\train\\train_hs",
            'train_nhs': f"{batch_path}\\train\\train_nhs"
        }
        
        # Count samples in each folder
        dataset_key = f"iccad{batch_no}"
        for key, path in paths.items():
            try:
                count = len(list(Path(path).iterdir()))
                counter_dic[dataset_key][key] = count
            except FileNotFoundError:
                print(f"Warning: Path not found - {path}")

base_path = "iccad-official"
count_samples(counter_dic, base_path)

print("\n=====================Counts of Samples========================")
print("Dataset\t\tTest_hs\t\tTest_nhs\tTrain_hs\tTrain_nhs\tHS:NHS Train\tHS:NHS Test")

for i in range(1, 6):
    dataset = f"iccad{i}"
    test_hs = counter_dic[dataset]['test_hs']
    test_nhs = counter_dic[dataset]['test_nhs']
    train_hs = counter_dic[dataset]['train_hs']
    train_nhs = counter_dic[dataset]['train_nhs']
    print(f"{dataset}\t\t{test_hs}\t\t{test_nhs}\t\t{train_hs}\t\t{train_nhs}\t\t{round(test_hs/test_nhs,4)}\t\t{round(train_hs/train_nhs,4)}")
    print(f"Train:Test Ratio = {round((train_hs+train_nhs)/(test_hs+test_nhs),2)}\n")

train_hs_samples = ["iccad-official\\iccad1\\train\\train_hs\\HS0.png",
                    "iccad-official\\iccad1\\train\\train_hs\\HS1.png",
                    "iccad-official\\iccad1\\train\\train_hs\\HS2.png"]

train_nhs_samples = ["iccad-official\\iccad1\\train\\train_nhs\\NHS99.png",
                    "iccad-official\\iccad1\\train\\train_nhs\\NHS100.png",
                    "iccad-official\\iccad1\\train\\train_nhs\\NHS101.png"]

def png_data(path , category):
    img = cv.imread(path)
    if img is not None:
        img_channels = 1
        shape = img.shape
        img_ht = shape[0]
        img_wd = shape[1]
        if len(img.shape) == 3:
            img_channels = shape[2]
        plt.figure(category)
        plt.imshow(img)
        plt.title(category)
        plt.show()
        return [img_ht, img_wd, img_channels]
    else:
        print("Image not found")
        return None

#for idx, p in enumerate(train_hs_samples):
    result = png_data(p , "Hotspot Sample")
    if result:
        img_ht, img_wd, img_channels = result
        print(f"Dimensions of Hotspot Sample {idx+1}")
        print(f"Image Dimensions ({img_ht} , {img_wd})pixels")
        print("Image Channels", img_channels)

#for idx, p in enumerate(train_nhs_samples):
    result = png_data(p , "Non-Hotspot Sample")
    if result:
        img_ht, img_wd, img_channels = result
        print(f"Dimensions of Non-Hotspot Sample {idx+1}")
        print(f"Image Dimensions ({img_ht} , {img_wd})pixels")
        print("Image Channels", img_channels)
