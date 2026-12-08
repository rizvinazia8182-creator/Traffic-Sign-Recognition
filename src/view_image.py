


from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    PROJECT_ROOT / "data" / "raw" / "GTSRB" / "GTSRB" / "Training"
)

# CSV file containing annotations for class 00000
CSV_PATH = TRAINING_DIR / "00000" / "GT-00000.csv"

print("CSV path:", CSV_PATH)
print("CSV exists:", CSV_PATH.exists())

if CSV_PATH.exists():
    df = pd.read_csv(CSV_PATH, sep=";")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nNumber of rows:", len(df))
else:
    print("CSV file not found.")
