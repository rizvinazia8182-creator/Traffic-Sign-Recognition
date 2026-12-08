
from pathlib import Path
import numpy as np

# 1. Find the project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. Define where the prepared data will be saved
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# 3. Create the output folder if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 4. Define the output file path
OUTPUT_FILE = OUTPUT_DIR / "gtsrb_prepared.npz"

# 5. Load the prepared arrays by running the existing script
# We will add saving directly to load_images.py instead.
print("Output folder:", OUTPUT_DIR)
print("Prepared-data file will be:", OUTPUT_FILE)
print("Folder exists:", OUTPUT_DIR.exists())
