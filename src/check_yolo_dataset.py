
from pathlib import Path
from ultralytics.data.utils import check_det_dataset

# Location of our dataset configuration file
yaml_path = "data/detection/gtsdb.yaml"

print("Checking YOLO dataset...")

# Ask Ultralytics to validate the dataset
data = check_det_dataset(yaml_path)

print("\nDataset validation successful!")
print("Number of classes:", data["nc"])
print("Class names:", data["names"])

print("\nDataset locations:")
print("Training:", data["train"])
print("Validation:", data["val"])
print("Testing:", data["test"])
