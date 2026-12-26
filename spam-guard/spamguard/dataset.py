"""Load the processed CSV and make the train/test split, only here."""

import pandas as pd
from sklearn.model_selection import train_test_split

from spamguard.config import RAW, SEED, TEST_SIZE

data = []
with open(RAW) as f:
    for line in f:
        label, message = line.split("\t")
        data.append({"label": 1 if label == "spam" else 0, "message": message.strip()})

df = pd.DataFrame(data)

df = df.drop_duplicates()

x = df["message"]
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=TEST_SIZE, random_state=SEED
)

df.to_csv("data/processed/sms.csv", index=False)

train_df = pd.DataFrame({"message": x_train, "label": y_train}).to_csv(
    "data/processed/train.csv", index=False
)
test_df = pd.DataFrame({"message": x_test, "label": y_test}).to_csv(
    "data/processed/test.csv", index=False
)
