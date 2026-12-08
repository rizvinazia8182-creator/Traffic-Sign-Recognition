
from pathlib import Path
from collections import Counter

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the original annotation file
ANNOTATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "detection"
    / "FullIJCNN2013_main"
    / "FullIJCNN2013"
    / "gt.txt"
)

def main():

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found:\n{ANNOTATION_FILE}"
        )

    class_counts = Counter()
    total_annotations = 0

    with open(ANNOTATION_FILE, "r") as file:

        for line in file:

            parts = line.strip().split(";")

            if len(parts) != 6:
                continue

            class_id = int(parts[5])

            class_counts[class_id] += 1
            total_annotations += 1

    print("\nTRAFFIC SIGN ANNOTATION SUMMARY")
    print("-" * 45)

    print("Total annotations:", total_annotations)
    print("Number of unique classes:", len(class_counts))

    print("\nClass IDs and annotation counts:")

    for class_id, count in sorted(class_counts.items()):
        print(f"Class {class_id}: {count} annotations")

    print("-" * 45)

if __name__ == "__main__":
    main()
