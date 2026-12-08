
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Locate the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location confirmed from your inspection output.
DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
)

ANNOTATION_FILE = DATASET_DIR / "gt.txt"

# Read annotation information.
with open(ANNOTATION_FILE, "r") as file:
    lines = file.readlines()

# Display the first five annotated images.
for line in lines[:5]:

    parts = line.strip().split(";")

    image_name = parts[0]
    x_min, y_min, x_max, y_max = map(int, parts[1:5])
    class_id = int(parts[5])

    image_path = DATASET_DIR / image_name

    # Read the image.
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    # Draw the bounding box.
    cv2.rectangle(
        image,
        (x_min, y_min),
        (x_max, y_max),
        (0, 255, 0),
        2
    )

    # Add the class ID.
    cv2.putText(
        image,
        f"Class: {class_id}",
        (x_min, max(y_min - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # Convert BGR to RGB for Matplotlib.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 6))
    plt.imshow(image)
    plt.title(image_name)
    plt.axis("off")
    plt.show()
