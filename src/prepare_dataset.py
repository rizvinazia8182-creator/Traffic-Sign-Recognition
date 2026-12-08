
from pathlib import Path
import pandas as pd

# 1. Locate the project and training folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    PROJECT_ROOT / "data" / "raw" / "GTSRB" / "GTSRB" / "Training"
)

# 2. Prepare lists to store image paths and labels
image_paths = []
labels = []

# 3. Visit each numeric class folder
for class_dir in sorted(TRAINING_DIR.iterdir()):

    if not class_dir.is_dir() or not class_dir.name.isdigit():
        continue

    # 4. Find the CSV annotation file for this class
    csv_path = class_dir / f"GT-{class_dir.name}.csv"

    if not csv_path.exists():
        print("Missing CSV:", csv_path)
        continue

    # 5. Read the annotation table
    df = pd.read_csv(csv_path, sep=";")

    # 6. Collect image paths and class labels
    for _, row in df.iterrows():
        image_path = class_dir / row["Filename"]

        if image_path.exists():
            image_paths.append(image_path)
            labels.append(int(row["ClassId"]))
        else:
            print("Missing image:", image_path)

# 7. Print a summary
print("Total image paths collected:", len(image_paths))
print("Total labels collected:", len(labels))

print("\nFirst 5 image paths and labels:")

for image_path, label in zip(image_paths[:5], labels[:5]):
    print(image_path.name, "-> class", label)
