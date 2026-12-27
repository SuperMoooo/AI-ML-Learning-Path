"""Load the processed CSV and make the train/test split, only here."""

import pandas as pd
from sklearn.model_selection import train_test_split

from spamguard.config import (
    PROCESSED_DIR,
    RAW,
    SEED,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
)


def load_train_data() -> tuple[pd.Series, pd.Series]:
    """Return the training messages and their labels (1 = spam)."""
    train = pd.read_csv(TRAIN_CSV)
    return train["message"], train["label"]


def load_test_data() -> tuple[pd.Series, pd.Series]:
    """Return the test messages and their labels, for the final score only."""
    test = pd.read_csv(TEST_CSV)
    return test["message"], test["label"]


def main() -> None:
    """Clean the raw file and write the train and test CSVs."""
    data = []
    with open(RAW) as f:
        for line in f:
            label, message = line.split("\t", 1)
            data.append(
                {"label": 1 if label == "spam" else 0, "message": message.strip()}
            )

    df = pd.DataFrame(data)

    df = df.drop_duplicates()

    x = df["message"]
    y = df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DIR / "sms.csv", index=False)

    pd.DataFrame({"message": x_train, "label": y_train}).to_csv(TRAIN_CSV, index=False)
    pd.DataFrame({"message": x_test, "label": y_test}).to_csv(TEST_CSV, index=False)


if __name__ == "__main__":
    main()
