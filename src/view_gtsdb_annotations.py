
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Locate the project and GTSDB dataset.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
)

ANNOTATION_FILE = DATASET_DIR / "gt.txt"

# Read the annotation file.
with open(ANNOTATION_FILE, "r") as file:
    lines = file.readlines()

# Store annotations by image filename.
annotations = {}

for line in lines:
    parts = line.strip().split(";")

    image_name = parts[0]
    x1, y1, x2, y2 = map(int, parts[1:5])
    class_id = int(parts[5])

    if image_name not in annotations:
        annotations[image_name] = []

    annotations[image_name].append(
        (x1, y1, x2, y2, class_id)
    )

# Display the first six annotated images.
image_names = list(annotations.keys())[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for ax, image_name in zip(axes, image_names):

    image_path = DATASET_DIR / image_name
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    # OpenCV uses BGR; Matplotlib expects RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Draw each traffic-sign bounding box.
    for x1, y1, x2, y2, class_id in annotations[image_name]:

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            image,
            f"Class {class_id}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

    ax.imshow(image)
    ax.set_title(image_name)
    ax.axis("off")

plt.tight_layout()

# Save the visualisation.
output_path = PROJECT_ROOT / "outputs" / "gtsdb_annotation_samples.png"
plt.savefig(output_path)

print("Visualisation saved to:", output_path)

plt.show()
