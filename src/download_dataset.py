

from pathlib import Path
import urllib.request
import zipfile

# 1. Locate the project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. Define the raw dataset folder
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# 3. Define the dataset download address
DATASET_URL = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370/"
    "GTSRB-Training_fixed.zip"
)

ZIP_PATH = RAW_DATA_DIR / "GTSRB-Training_fixed.zip"
# 5. Define where the extracted images will go
EXTRACT_DIR = RAW_DATA_DIR / "GTSRB"

# 6. Download only if the ZIP file is not already present
if not ZIP_PATH.exists():
    print("Downloading GTSRB dataset...")
    urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
    print("Download completed.")
else:
    print("Dataset ZIP already exists. Skipping download.")

# 7. Extract the ZIP file only if needed
if not EXTRACT_DIR.exists():
    print("Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Extraction completed.")
else:
    print("Dataset folder already exists. Skipping extraction.")

print("Dataset preparation finished.")
print("ZIP file:", ZIP_PATH)
print("Extracted data:", EXTRACT_DIR)
