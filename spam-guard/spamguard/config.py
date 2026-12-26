from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # spam-guard/

RAW = ROOT / "data" / "raw" / "SMSSpamCollection"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

SEED = 42
TEST_SIZE = 0.2
