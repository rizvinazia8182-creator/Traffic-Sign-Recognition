
from pathlib import Path
import numpy as np

# Find the project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the saved data file
DATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "gtsrb_prepared.npz"
)

# Load the saved arrays
with np.load(DATA_FILE) as data:
    X = data["X"]
    y = data["y"]

# Verify the loaded data
print("Images shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of classes:", len(np.unique(y)))
print("Pixel range:", X.min(), "to", X.max())
