"""Pick the threshold on the train messages, or score the saved model with --final.

The model gives each message a spam score from 0 to 1. A score at or above the
threshold is flagged as spam. Label 1 = really spam, label 0 = normal message.
"""

import argparse

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import classification_report, roc_curve
from sklearn.model_selection import cross_val_predict

from spamguard.config import CHOSEN_MODEL, THRESHOLD
from spamguard.dataset import load_test_data, load_train_data
from spamguard.modeling.predict import load_model
from spamguard.modeling.train import MODEL_BUILDERS

# Business rule: at most 1% of normal messages may be flagged as spam.
MAX_FALSE_POSITIVE_RATE = 0.01


def pick_threshold(
    true_labels: pd.Series, spam_scores: npt.NDArray[np.float64]
) -> float:
    """Return the lowest threshold that still obeys the 1% rule."""
    # roc_curve tries every possible threshold, from high to low. For each one it
    # gives the fraction of normal messages wrongly flagged. The ignored middle
    # value (`_`) is the fraction of spam caught.
    false_positive_rates, _, candidate_thresholds = roc_curve(
        true_labels, spam_scores, drop_intermediate=False
    )
    allowed_thresholds = candidate_thresholds[
        false_positive_rates <= MAX_FALSE_POSITIVE_RATE
    ]
    # The last one is the lowest, so it catches the most spam.
    return float(allowed_thresholds[-1])


def print_metrics(
    true_labels: pd.Series, spam_scores: npt.NDArray[np.float64], threshold: float
) -> None:
    """Print how good the model is when `threshold` decides what is spam."""
    is_flagged = spam_scores >= threshold
    # Keep only the normal messages; the mean of True/False is the share of True.
    normal_flagged_share = is_flagged[true_labels == 0].mean()

    print(f"THRESHOLD = {threshold}")
    print(classification_report(true_labels, is_flagged, digits=3))
    print(f"real messages flagged: {normal_flagged_share:.2%}")


def evaluate_train() -> None:
    """Pick a threshold using the train messages and print its metrics."""
    messages, true_labels = load_train_data()
    untrained_model = MODEL_BUILDERS[CHOSEN_MODEL]()

    # Scoring a message the model learned from would be cheating. So the messages
    # are cut in 5 parts, and each part is scored by a model that learned from
    # the other 4.
    both_scores = cross_val_predict(
        untrained_model, messages, true_labels, cv=5, method="predict_proba"
    )
    # Each row is [score for "not spam", score for "spam"]. Keep the second.
    spam_scores = both_scores[:, 1]

    print_metrics(true_labels, spam_scores, pick_threshold(true_labels, spam_scores))


def evaluate_test() -> None:
    """Print the saved model's metrics on messages never used to build it."""
    messages, true_labels = load_test_data()
    # [:, 1] is the "spam" column.
    spam_scores = load_model().predict_proba(messages)[:, 1]

    # The threshold comes from config: picking one here would be tuning on the test.
    print_metrics(true_labels, spam_scores, THRESHOLD)


def main() -> None:
    """Evaluate on the train messages, or on the test messages with --final."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="use the test messages")

    if parser.parse_args().final:
        evaluate_test()
    else:
        evaluate_train()


if __name__ == "__main__":
    main()
