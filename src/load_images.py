
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    PROJECT_ROOT / "data" / "raw" / "GTSRB" / "GTSRB" / "Training"
)

IMAGE_SIZE = 32

images = []
labels = []
unreadable_images = 0

for class_dir in sorted(TRAINING_DIR.iterdir()):

    if not class_dir.is_dir() or not class_dir.name.isdigit():
        continue

    csv_path = class_dir / f"GT-{class_dir.name}.csv"

    if not csv_path.exists():
        continue

    df = pd.read_csv(csv_path, sep=";")

    for _, row in df.iterrows():

        image_path = class_dir / row["Filename"]

        image = cv2.imread(str(image_path))

        if image is None:
            unreadable_images += 1
            continue

        # Convert OpenCV's BGR image to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize each image to 32 x 32 pixels
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        # Normalize pixel values from 0-255 to 0-1
        image = image.astype(np.float32) / 255.0

        images.append(image)
        labels.append(int(row["ClassId"]))

# Convert lists to NumPy arrays
X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int64)

print("Image array shape:", X.shape)
print("Label array shape:", y.shape)
print("Unreadable images:", unreadable_images)

if len(X) > 0:
    print("Pixel value range:", X.min(), "to", X.max())
    print("Number of unique classes:", len(np.unique(y)))

# Save the prepared arrays to disk

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gtsrb_prepared.npz"

np.savez_compressed(OUTPUT_FILE, X=X, y=y)

print("Prepared data saved successfully!")
print("Saved file:", OUTPUT_FILE)
