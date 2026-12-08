



from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    PROJECT_ROOT / "data" / "raw" / "GTSRB" / "GTSRB" / "Training"
)

# Select the first traffic-sign class
CLASS_DIR = TRAINING_DIR / "00000"

print("Class folder:", CLASS_DIR)
print("Folder exists:", CLASS_DIR.exists())

if CLASS_DIR.exists():
    items = sorted(CLASS_DIR.iterdir())

    print("Number of items:", len(items))
    print("\nFirst 10 items:")

    for item in items[:10]:
        print(item.name)
else:
    print("Class folder not found.")
