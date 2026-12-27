"""Choose the spam threshold on the train split, or score the saved model.

Without options: pick the threshold and show its mistakes (train split only).
With --final: score the saved model on the test split.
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

# Business rule: at most 1% of real messages may be flagged as spam.
MAX_FALSE_POSITIVE_RATE = 0.01
MISTAKES_SHOWN = 10


def out_of_fold_probabilities(
    model: Pipeline, messages: pd.Series, labels: pd.Series
) -> npt.NDArray[np.float64]:
    """Return each message's spam probability from a model that never saw it."""
    probabilities = cross_val_predict(
        model, messages, labels, cv=5, method="predict_proba"
    )
    # Column 1 is the probability of label 1 (spam).
    return probabilities[:, 1]


def choose_threshold(
    labels: pd.Series, spam_probabilities: npt.NDArray[np.float64]
) -> float:
    """Return the lowest threshold that keeps false positives within the limit."""
    # The limit is a false positive rate, which roc_curve reports and
    # precision_recall_curve does not.
    false_positive_rates, _, thresholds = roc_curve(
        labels, spam_probabilities, drop_intermediate=False
    )
    # Thresholds go from high to low, so the last allowed one catches the most spam.
    allowed = thresholds[false_positive_rates <= MAX_FALSE_POSITIVE_RATE]
    return float(allowed[-1])


def save_threshold_plot(
    labels: pd.Series,
    spam_probabilities: npt.NDArray[np.float64],
    threshold: float,
) -> None:
    """Save precision and recall against the threshold as an image."""
    precision, recall, thresholds = precision_recall_curve(labels, spam_probabilities)

    figure, axes = plt.subplots()
    # precision and recall have one more value than thresholds: drop the last.
    axes.plot(thresholds, precision[:-1], label="precision")
    axes.plot(thresholds, recall[:-1], label="recall")
    axes.axvline(
        threshold, color="gray", linestyle="--", label=f"threshold {threshold:.3f}"
    )
    axes.set_xlabel("threshold")
    axes.set_ylabel("score")
    axes.set_title(f"{CHOSEN_MODEL}: precision and recall by threshold")
    axes.legend()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{CHOSEN_MODEL}_precision_recall.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def print_mistakes(title: str, messages: pd.Series, probabilities: pd.Series) -> None:
    """Print each wrongly classified message after its spam probability."""
    print(f"\n{title} ({len(probabilities)} in total, showing {MISTAKES_SHOWN})")
    for index, probability in probabilities.head(MISTAKES_SHOWN).items():
        print(f"  {probability:.3f}  {messages[index]}")


def print_worst_mistakes(
    messages: pd.Series,
    labels: pd.Series,
    spam_probabilities: npt.NDArray[np.float64],
) -> None:
    """Print the false positives and negatives the model was most wrong about."""
    probabilities = pd.Series(spam_probabilities, index=labels.index)
    is_flagged = probabilities >= THRESHOLD

    false_positives = probabilities[is_flagged & (labels == 0)]
    false_negatives = probabilities[~is_flagged & (labels == 1)]

    print_mistakes(
        "False positives: real messages flagged as spam",
        messages,
        false_positives.sort_values(ascending=False),
    )
    print_mistakes(
        "False negatives: spam that got through",
        messages,
        false_negatives.sort_values(),
    )


def scores_at_threshold(
    labels: pd.Series, spam_probabilities: npt.NDArray[np.float64]
) -> dict[str, float]:
    """Return each metric when THRESHOLD decides what is spam."""
    flagged = spam_probabilities >= THRESHOLD
    return {
        "precision": float(precision_score(labels, flagged)),
        "recall": float(recall_score(labels, flagged)),
        "f1": float(f1_score(labels, flagged)),
        "false positive rate": float(flagged[labels == 0].mean()),
    }


def print_final_scores() -> None:
    """Print test scores of the saved model beside cross-validation scores."""
    train_messages, train_labels = load_train_data()
    test_messages, test_labels = load_test_data()

    # Both columns use THRESHOLD, so they can be compared.
    cross_validated = scores_at_threshold(
        train_labels,
        out_of_fold_probabilities(
            MODEL_BUILDERS[CHOSEN_MODEL](), train_messages, train_labels
        ),
    )
    test = scores_at_threshold(
        test_labels, load_model().predict_proba(test_messages)[:, 1]
    )

    print(f"{'metric':<22}{'CV (train)':>12}{'test':>8}")
    for metric, score in test.items():
        print(f"{metric:<22}{cross_validated[metric]:>12.3f}{score:>8.3f}")


def analyse_threshold() -> None:
    """Pick the threshold, plot it and show the mistakes of the stored one."""
    messages, labels = load_train_data()
    model = MODEL_BUILDERS[CHOSEN_MODEL]()
    spam_probabilities = out_of_fold_probabilities(model, messages, labels)
    threshold = choose_threshold(labels, spam_probabilities)

    flagged = spam_probabilities >= threshold
    # Print the exact value: rounding it down can push the rate over the limit.
    print(f"THRESHOLD = {threshold}")
    print(f"real messages flagged: {flagged[labels == 0].mean():.2%}")
    print(f"spam caught: {flagged[labels == 1].mean():.2%}")
    save_threshold_plot(labels, spam_probabilities, threshold)
    print_worst_mistakes(messages, labels, spam_probabilities)


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", action="store_true", help="score the saved model on the test split"
    )
    return parser.parse_args()


def main() -> None:
    """Run the threshold analysis, or the final test score."""
    if parse_args().final:
        print_final_scores()
    else:
        analyse_threshold()


if __name__ == "__main__":
    main()
