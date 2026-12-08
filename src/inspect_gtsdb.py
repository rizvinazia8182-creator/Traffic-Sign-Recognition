
from pathlib import Path

# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the GTSDB dataset.
DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
)

# Locate the annotation file.
ANNOTATION_FILE = DATASET_DIR / "gt.txt"

print("Dataset folder:", DATASET_DIR)
print("Annotation file exists:", ANNOTATION_FILE.exists())

# Read all annotation lines.
with open(ANNOTATION_FILE, "r") as file:
    lines = file.readlines()

print("\nTotal annotation entries:", len(lines))

# Display the first five annotations.
print("\nFirst five annotations:")

for line in lines[:5]:
    print(line.strip())

# Check whether the referenced images exist.
missing_images = []

for line in lines:
    parts = line.strip().split(";")
    image_name = parts[0]

    image_path = DATASET_DIR / image_name

    if not image_path.exists():
        missing_images.append(image_name)

print("\nMissing images:", len(missing_images))

if missing_images:
    print("Examples:", missing_images[:10])
else:
    print("All referenced images were found!")

# Count the number of traffic-sign classes.
class_ids = set()

for line in lines:
    parts = line.strip().split(";")
    class_id = int(parts[5])
    class_ids.add(class_id)

print("\nNumber of unique classes:", len(class_ids))
print("Class IDs:", sorted(class_ids))

# Display the image dimensions.
import cv2

sample_image = cv2.imread(str(DATASET_DIR / lines[0].split(";")[0]))

print("\nSample image dimensions:", sample_image.shape)
