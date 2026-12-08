
from pathlib import Path
import cv2

# 1. Locate project folders.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
)

ANNOTATION_FILE = DATASET_DIR / "gt.txt"

# 2. Create a new folder for YOLO annotations.
YOLO_LABEL_DIR = PROJECT_ROOT / "data" / "detection" / "yolo_labels"
YOLO_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# 3. Read the original annotations.
with open(ANNOTATION_FILE, "r") as file:
    lines = file.readlines()

# 4. Convert each annotation.
converted_count = 0

for line in lines:
    parts = line.strip().split(";")

    image_name = parts[0]

    x1, y1, x2, y2 = map(int, parts[1:5])
    class_id = int(parts[5])

    image_path = DATASET_DIR / image_name

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_name)
        continue

    height, width = image.shape[:2]

    # Calculate YOLO normalized coordinates.
    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height

    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    # YOLO label filename must match image filename.
    label_path = YOLO_LABEL_DIR / f"{Path(image_name).stem}.txt"

    with open(label_path, "a") as label_file:
        label_file.write(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}\n"
        )

    converted_count += 1

print("Conversion completed!")
print("Annotations converted:", converted_count)
print("YOLO labels saved in:", YOLO_LABEL_DIR)
