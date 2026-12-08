
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    PROJECT_ROOT / "data" / "raw" / "GTSRB" / "GTSRB" / "Training"
)

total_images = 0
total_annotations = 0

print("GTSRB DATASET SUMMARY")
print("-" * 50)

for class_dir in sorted(TRAINING_DIR.iterdir()):
    if not class_dir.is_dir() or not class_dir.name.isdigit():
        continue

    csv_path = class_dir / f"GT-{class_dir.name}.csv"

    if not csv_path.exists():
        print(f"Missing CSV: {class_dir.name}")
        continue

    df = pd.read_csv(csv_path, sep=";")

    image_count = len(list(class_dir.glob("*.ppm")))
    annotation_count = len(df)

    total_images += image_count
    total_annotations += annotation_count

    print(
        f"Class {class_dir.name}: "
        f"{image_count} images, "
        f"{annotation_count} annotations"
    )

print("-" * 50)
print("Total images:", total_images)
print("Total annotations:", total_annotations)
