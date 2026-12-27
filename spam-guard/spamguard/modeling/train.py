"""Compare models with cross-validation on the train split; save the chosen one."""

import argparse
from collections.abc import Callable

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from spamguard.config import CHOSEN_MODEL, FIGURES_DIR, MODEL_PATH, SEED
from spamguard.dataset import load_train_data
from spamguard.features import build_vectorizer


def build_baseline() -> Pipeline:
    """Always predicts the most frequent class: the score to beat."""
    return Pipeline([("classifier", DummyClassifier(strategy="most_frequent"))])


def build_logreg() -> Pipeline:
    """TF-IDF features into logistic regression."""
    return Pipeline(
        [
            ("vectorizer", build_vectorizer()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )


def build_multinomial_nb() -> Pipeline:
    """TF-IDF features into multinomial Naive Bayes."""
    return Pipeline(
        [
            ("vectorizer", build_vectorizer()),
            ("classifier", MultinomialNB()),
        ]
    )


def build_linear_svc() -> Pipeline:
    """TF-IDF features into linear SVM."""
    return Pipeline(
        [
            ("vectorizer", build_vectorizer()),
            ("classifier", LinearSVC(random_state=SEED)),
        ]
    )


MODEL_BUILDERS: dict[str, Callable[[], Pipeline]] = {
    "baseline": build_baseline,
    "logreg": build_logreg,
    "multinomial_nb": build_multinomial_nb,
    "linear_svc": build_linear_svc,
}


def cross_validate_model(
    model: Pipeline, messages: pd.Series, labels: pd.Series
) -> dict[str, float]:
    """Return each metric averaged over 5 folds."""
    metrics = ["precision", "recall", "f1"]
    results = cross_validate(model, messages, labels, cv=5, scoring=metrics)
    return {metric: float(results[f"test_{metric}"].mean()) for metric in metrics}


def save_confusion_matrix(
    model: Pipeline, name: str, messages: pd.Series, labels: pd.Series
) -> None:
    """Save the cross-validated confusion matrix as an image."""
    # Each message is predicted by the fold model that did not train on it.
    predictions = cross_val_predict(model, messages, labels, cv=5)
    display = ConfusionMatrixDisplay.from_predictions(
        labels, predictions, display_labels=["not spam", "spam"]
    )
    display.ax_.set_title(f"{name}: 5-fold cross-validation")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}_confusion_matrix.png"
    display.figure_.savefig(path, bbox_inches="tight")
    plt.close(display.figure_)
    print(f"Saved {path}")


def save_model(model: Pipeline) -> None:
    """Write a fitted pipeline to the file that predictions load."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODEL_BUILDERS, "all"], default="all")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    # predict.py needs probabilities and THRESHOLD was tuned for this model only.
    if args.save and args.model != CHOSEN_MODEL:
        parser.error(f"--save needs --model {CHOSEN_MODEL}")
    return args


def main() -> None:
    """Score the requested models and save the chosen one if asked."""
    args = parse_args()
    messages, labels = load_train_data()
    names = list(MODEL_BUILDERS) if args.model == "all" else [args.model]

    for name in names:
        model = MODEL_BUILDERS[name]()
        scores = cross_validate_model(model, messages, labels)
        print(name, {metric: round(score, 3) for metric, score in scores.items()})
        save_confusion_matrix(model, name, messages, labels)

        if args.save:
            # Cross-validation fits copies, so the model itself is still unfitted.
            save_model(model.fit(messages, labels))


if __name__ == "__main__":
    main()
