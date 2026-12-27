from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # spam-guard/

# Directories and files
RAW = ROOT / "data" / "raw" / "SMSSpamCollection"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "spam_model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"

# Random seed and test size
SEED = 42
TEST_SIZE = 0.2

# The pipeline that gets saved and used for predictions.
CHOSEN_MODEL = "logreg"
# Lowest probability that counts as spam. Printed by `make evaluate`.
THRESHOLD = 0.22484115568712187
