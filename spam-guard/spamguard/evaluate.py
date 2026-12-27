"""Check how good the spam model is.

The model gives every message a spam score from 0 to 1.
The threshold is the cutoff: a score at or above it is flagged as spam.

    score   0.0 ------------|------------------------- 1.0
                        threshold
            "not spam"      |      "spam"

Two ways to run this file:

    python -m spamguard.evaluate           pick a threshold (train messages)
        messages -> spam scores -> threshold -> report, graph, mistakes

    python -m spamguard.evaluate --final   final exam (test messages)
        saved model -> spam scores -> metrics table

Words used in the code:
    label 1 = really spam, label 0 = really a normal message
    flagged = the model says "spam"
    false positive = normal message flagged by mistake
    false negative = spam that got through
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from spamguard.config import CHOSEN_MODEL, FIGURES_DIR, THRESHOLD
from spamguard.dataset import load_test_data, load_train_data
from spamguard.modeling.predict import load_model
from spamguard.modeling.train import MODEL_BUILDERS

# Business rule: at most 1% of normal messages may be flagged as spam.
MAX_FALSE_POSITIVE_RATE = 0.01
MISTAKES_SHOWN = 10


# --- Step 1: give every message a spam score ---------------------------------


def score_unseen_messages(
    model: Pipeline, messages: pd.Series, labels: pd.Series
) -> npt.NDArray[np.float64]:
    """Return a spam score for each message, from a model that never saw it."""
    # Scoring a message the model learned from is like giving students the exam
    # answers first. So the messages are cut in 5 parts, and each part is scored
    # by a model that learned from the other 4:
    #
    #   round 1:  [score] [learn] [learn] [learn] [learn]
    #   round 2:  [learn] [score] [learn] [learn] [learn]
    #   ...and so on until every part has been scored once.
    both_scores = cross_val_predict(
        model, messages, labels, cv=5, method="predict_proba"
    )
    # Each row is [score for "not spam", score for "spam"]. Keep the second.
    return both_scores[:, 1]


# --- Step 2: pick the cutoff -------------------------------------------------


def pick_threshold(labels: pd.Series, spam_scores: npt.NDArray[np.float64]) -> float:
    """Return the lowest threshold that still obeys the 1% rule."""
    # roc_curve tries every possible threshold, from high to low. For each one it
    # tells which fraction of normal messages would be wrongly flagged. The
    # middle value it returns (fraction of spam caught) is not needed here.
    wrongly_flagged_rates, _, thresholds = roc_curve(
        labels, spam_scores, drop_intermediate=False
    )
    allowed_thresholds = thresholds[wrongly_flagged_rates <= MAX_FALSE_POSITIVE_RATE]
    # The list goes from high to low, so the last one is the lowest: it catches
    # the most spam without breaking the rule.
    return float(allowed_thresholds[-1])


# --- Step 3: show the results ------------------------------------------------


def print_threshold_report(
    labels: pd.Series,
    spam_scores: npt.NDArray[np.float64],
    threshold: float,
) -> None:
    """Print the threshold and what it does to each kind of message."""
    # An array of True/False, one per message.
    is_flagged = spam_scores >= threshold

    # labels == 0 keeps only the normal messages. True counts as 1 and False as 0,
    # so the mean of True/False values is the fraction that is True.
    normal_flagged_fraction = is_flagged[labels == 0].mean()
    spam_caught_fraction = is_flagged[labels == 1].mean()

    # All the decimals are printed: rounding down can break the 1% rule.
    print(f"THRESHOLD = {threshold}")
    print(f"real messages flagged: {normal_flagged_fraction:.2%}")
    print(f"spam caught: {spam_caught_fraction:.2%}")


def save_threshold_graph(
    labels: pd.Series,
    spam_scores: npt.NDArray[np.float64],
    threshold: float,
) -> None:
    """Save a graph of precision and recall for every possible threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, spam_scores)

    figure, graph = plt.subplots()
    # sklearn returns one more precision and recall value than thresholds, so the
    # last one is dropped ([:-1]) to make the lists the same length.
    graph.plot(thresholds, precision[:-1], label="precision")
    graph.plot(thresholds, recall[:-1], label="recall")
    # Vertical dashed line where the chosen threshold is.
    graph.axvline(
        threshold, color="gray", linestyle="--", label=f"threshold {threshold:.3f}"
    )
    graph.set_xlabel("threshold")
    graph.set_ylabel("score")
    graph.set_title(f"{CHOSEN_MODEL}: precision and recall by threshold")
    graph.legend()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{CHOSEN_MODEL}_precision_recall.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def print_messages(title: str, messages: pd.Series, spam_scores: pd.Series) -> None:
    """Print the first few messages of a group, each after its spam score."""
    print(f"\n{title} ({len(spam_scores)} in total, showing {MISTAKES_SHOWN})")
    # The index is the message's row number, used to look up its text.
    for row_number, spam_score in spam_scores.head(MISTAKES_SHOWN).items():
        print(f"  {spam_score:.3f}  {messages[row_number]}")


def print_worst_mistakes(
    messages: pd.Series,
    labels: pd.Series,
    spam_scores: npt.NDArray[np.float64],
) -> None:
    """Print the mistakes the model was most sure about."""
    # Attach row numbers to the scores, so each score can find its message.
    scores_by_row = pd.Series(spam_scores, index=labels.index)
    # Uses the THRESHOLD saved in config.py, not the one just picked.
    is_flagged = scores_by_row >= THRESHOLD

    # & means "and", ~ means "not".
    false_positives = scores_by_row[is_flagged & (labels == 0)]
    false_negatives = scores_by_row[~is_flagged & (labels == 1)]

    # Worst first: a normal message with a high score, spam with a low score.
    print_messages(
        "False positives: real messages flagged as spam",
        messages,
        false_positives.sort_values(ascending=False),
    )
    print_messages(
        "False negatives: spam that got through",
        messages,
        false_negatives.sort_values(),
    )


# --- The two ways to run this file -------------------------------------------


def calculate_metrics(
    labels: pd.Series, spam_scores: npt.NDArray[np.float64]
) -> dict[str, float]:
    """Return the four metrics when THRESHOLD decides what is spam."""
    is_flagged = spam_scores >= THRESHOLD
    return {
        # Of the flagged messages, how many were really spam?
        "precision": float(precision_score(labels, is_flagged)),
        # Of all the spam, how much was flagged?
        "recall": float(recall_score(labels, is_flagged)),
        # One number combining precision and recall.
        "f1": float(f1_score(labels, is_flagged)),
        # Of all the normal messages, how many were flagged?
        "false positive rate": float(is_flagged[labels == 0].mean()),
    }


def run_threshold_analysis() -> None:
    """Pick a threshold using the train messages and show how it behaves."""
    messages, labels = load_train_data()
    # A new model that has not learned anything yet.
    model = MODEL_BUILDERS[CHOSEN_MODEL]()

    spam_scores = score_unseen_messages(model, messages, labels)
    threshold = pick_threshold(labels, spam_scores)

    print_threshold_report(labels, spam_scores, threshold)
    save_threshold_graph(labels, spam_scores, threshold)
    print_worst_mistakes(messages, labels, spam_scores)


def run_final_test() -> None:
    """Score the saved model on messages that were never used to build it."""
    train_messages, train_labels = load_train_data()
    test_messages, test_labels = load_test_data()

    # Practice exam: scores on the train messages.
    new_model = MODEL_BUILDERS[CHOSEN_MODEL]()
    train_scores = score_unseen_messages(new_model, train_messages, train_labels)
    train_metrics = calculate_metrics(train_labels, train_scores)

    # Real exam: the saved model on the test messages. [:, 1] is the spam column.
    test_scores = load_model().predict_proba(test_messages)[:, 1]
    test_metrics = calculate_metrics(test_labels, test_scores)

    # <22 pads the text to 22 characters on the left, >8 on the right.
    print(f"{'metric':<22}{'CV (train)':>12}{'test':>8}")
    for name, test_value in test_metrics.items():
        print(f"{name:<22}{train_metrics[name]:>12.3f}{test_value:>8.3f}")


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", action="store_true", help="score the saved model on the test split"
    )
    return parser.parse_args()


def main() -> None:
    """Run the threshold analysis, or the final test with --final."""
    if parse_args().final:
        run_final_test()
    else:
        run_threshold_analysis()


if __name__ == "__main__":
    main()
