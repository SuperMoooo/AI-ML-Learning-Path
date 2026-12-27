"""Label one message as spam or not spam with the saved model."""

import argparse

import joblib
from sklearn.pipeline import Pipeline

from spamguard.config import MODEL_PATH, THRESHOLD


def load_model() -> Pipeline:
    """Read the fitted pipeline written by `make train`."""
    if not MODEL_PATH.exists():
        raise SystemExit(f"No model at {MODEL_PATH}. Run `make train` first.")
    # joblib files can run code when loaded: only load ones you trained.
    model: Pipeline = joblib.load(MODEL_PATH)
    return model


def spam_probability(model: Pipeline, message: str) -> float:
    """Return the model's probability that the message is spam."""
    # One row per message; column 1 is the probability of label 1 (spam).
    return float(model.predict_proba([message])[0, 1])


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="the text to check, in quotes")
    return parser.parse_args()


def main() -> None:
    """Print the label and spam probability of the given message."""
    args = parse_args()
    probability = spam_probability(load_model(), args.message)
    label = "spam" if probability >= THRESHOLD else "not spam"
    print(f"{label} (spam probability {probability:.3f})")


if __name__ == "__main__":
    main()
