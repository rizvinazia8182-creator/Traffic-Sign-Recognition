
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

# 1. Locate the project and saved dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_prepared.npz"

# 2. Load the saved arrays
with np.load(DATA_FILE) as data:
    X = data["X"]
    y = data["y"]

print("Original images:", len(X))
print("Original labels:", len(y))

# 3. Split off 15% for the test set
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# 4. Split the remaining 85% into training and validation
# Validation must be 15% of the original dataset.
validation_fraction = 0.15 / 0.85

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=validation_fraction,
    random_state=42,
    stratify=y_temp
)

# 5. Display the sizes
print("\nDataset split completed")
print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Test images:", len(X_test))

# 6. Check that all 43 classes appear in each set
print("\nUnique training classes:", len(np.unique(y_train)))
print("Unique validation classes:", len(np.unique(y_val)))
print("Unique test classes:", len(np.unique(y_test)))

# 7. Save the split datasets
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_split.npz"

np.savez_compressed(
    OUTPUT_FILE,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

print("\nSaved split dataset to:", OUTPUT_FILE)
