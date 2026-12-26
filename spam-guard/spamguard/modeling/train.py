import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import recall_score

# from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score

from spamguard.config import TRAIN_CSV


def baseline(X_train, y_train):

    # Initialize the DummyClassifier with 'most_frequent' strategy
    dummy_clf = DummyClassifier(strategy="most_frequent")

    # Fit the model on the training data
    dummy_clf.fit(X_train, y_train)

    y_pred = dummy_clf.predict(X_train)

    return {
        "accuracy": cross_val_score(
            dummy_clf, X_train, y_train, cv=5, scoring="accuracy"
        ).mean(),
        "f1": cross_val_score(dummy_clf, X_train, y_train, cv=5, scoring="f1").mean(),
        "recall": recall_score(
            y_train, y_pred, pos_label=1
        ),  # Calculate recall on training data
    }


df = pd.read_csv(TRAIN_CSV)

X_train = df["message"]
y_train = df["label"]

print("Baseline Accuracy Scores:", baseline(X_train, y_train))
