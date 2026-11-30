import pandas as pd
from Config import MASTER_FILE


def validate_dataset():

    print("CRICKETIQ - MASTER DATASET VALIDATION")

    if not MASTER_FILE.is_file():
        raise FileNotFoundError(f"Master dataset not found: {MASTER_FILE}")

    if MASTER_FILE.suffix.lower() == ".csv":
        df = pd.read_csv(MASTER_FILE)
    elif MASTER_FILE.suffix.lower() in {".xls", ".xlsx"}:
        df = pd.read_excel(MASTER_FILE)
    else:
        raise ValueError(f"Unsupported master dataset format: {MASTER_FILE.suffix}")

    print("\nDataset shape:", df.shape)

    # Inspect columns
    print("\nColumn names:")
    for column in df.columns:
        print("-", column)

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    #  duplicate delivery IDs
    duplicates = df["delivery_id"].duplicated().sum()
    print("\nDuplicate delivery IDs:", duplicates)

    # season coverage
    print("\nSeason-wise delivery counts:")
    print(df.groupby("season").size())

    # batter identity
    print("\nUnique batters:")
    print(df["batter"].unique())

    # Check runs distribution
    print("\nRuns distribution:")
    print(df["batter_runs"].value_counts().sort_index())

    # Check date validiti
    dates = pd.to_datetime(df["date"], errors="coerce")
    print("\nInvalid dates:", dates.isna().sum())

    # Check scoring consistency
    if {"batter_runs", "extras", "total_runs"}.issubset(df.columns):
        invalid_runs = (
            df["batter_runs"] + df["extras"]
            != df["total_runs"]
        ).sum()
        print("\nRun calculation errors:", invalid_runs)

    print("\nValidation inspection completed.")

if __name__ == "__main__":
    validate_dataset()
