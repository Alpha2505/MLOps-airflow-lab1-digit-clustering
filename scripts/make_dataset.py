"""Build the two CSV files used by the DAG from scikit-learn's handwritten digits dataset.

Run once from the repo root:  python scripts/make_dataset.py
The CSVs are committed, so you only need this if you want to regenerate them.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "dags" / "data"
N_NEW_SAMPLES = 50  # held back to act as "unseen" images for the prediction task


def main():
    digits = load_digits()
    columns = [f"pixel_{i}" for i in range(digits.data.shape[1])]
    df = pd.DataFrame(digits.data.astype(int), columns=columns)
    df["digit"] = digits.target

    train_df, new_df = train_test_split(
        df, test_size=N_NEW_SAMPLES, random_state=7, stratify=df["digit"]
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(DATA_DIR / "digits_train.csv", index=False)
    new_df.to_csv(DATA_DIR / "new_samples.csv", index=False)
    print(f"digits_train.csv: {len(train_df)} rows, new_samples.csv: {len(new_df)} rows")


if __name__ == "__main__":
    main()
