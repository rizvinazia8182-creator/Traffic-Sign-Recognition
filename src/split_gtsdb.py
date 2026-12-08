
from pathlib import Path
import random
import shutil
import cv2

# --------------------------------------------------
# 1. Define folder paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_SOURCE = (
    PROJECT_DIR
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
)

LABEL_SOURCE = PROJECT_DIR / "data" / "detection" / "yolo_labels"

OUTPUT_DIR = PROJECT_DIR / "data" / "detection" / "yolo_dataset"

# --------------------------------------------------
# 2. Set split proportions
# --------------------------------------------------

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

random.seed(42)

# --------------------------------------------------
# 3. Find all original images
# --------------------------------------------------

image_files = sorted(IMAGE_SOURCE.glob("*.ppm"))

if len(image_files) == 0:
    raise FileNotFoundError("No PPM images found!")

print("Total original images:", len(image_files))

# --------------------------------------------------
# 4. Shuffle images and divide into three groups
# --------------------------------------------------

random.shuffle(image_files)

total = len(image_files)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_images = image_files[:train_end]
val_images = image_files[train_end:val_end]
test_images = image_files[val_end:]

splits = {
    "train": train_images,
    "val": val_images,
    "test": test_images
}

# --------------------------------------------------
# 5. Create output folders
# --------------------------------------------------

for split_name in splits:

    (OUTPUT_DIR / "images" / split_name).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split_name).mkdir(
        parents=True, exist_ok=True
    )

# --------------------------------------------------
# 6. Convert images and prepare matching labels
# --------------------------------------------------

for split_name, image_list in splits.items():

    print(f"\nPreparing {split_name} images...")

    for image_path in image_list:

        # Read original PPM image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Could not read {image_path}")

        # Convert PPM to JPG
        output_image = (
            OUTPUT_DIR / "images" / split_name
            / f"{image_path.stem}.jpg"
        )

        success = cv2.imwrite(
            str(output_image),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            raise RuntimeError(f"Could not save {output_image}")

        # Find corresponding YOLO label
        source_label = LABEL_SOURCE / f"{image_path.stem}.txt"

        output_label = (
            OUTPUT_DIR / "labels" / split_name
            / f"{image_path.stem}.txt"
        )

        if source_label.exists():
            shutil.copy2(source_label, output_label)

        else:
            # Empty label means no traffic sign in this image
            output_label.write_text("")

    print(f"{split_name}: {len(image_list)} images prepared")

# --------------------------------------------------
# 7. Print final dataset summary
# --------------------------------------------------

print("\nDATASET PREPARATION COMPLETED")

for split_name in splits:

    image_count = len(
        list((OUTPUT_DIR / "images" / split_name).glob("*.jpg"))
    )

    label_count = len(
        list((OUTPUT_DIR / "labels" / split_name).glob("*.txt"))
    )

    print(
        f"{split_name}: "
        f"{image_count} images, {label_count} labels"
    )

print("\nDataset saved at:", OUTPUT_DIR)
