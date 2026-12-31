from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# Directories and files
IMAGES = ROOT / "data" / "raw" / "PlantVillage"
PROCESSED = ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED / "train.csv"
VAL_CSV = PROCESSED / "val.csv"
TEST_CSV = PROCESSED / "test.csv"

CHECKPOINTS = ROOT / "checkpoints"
FIGURES = ROOT / "reports" / "figures"

TRAIN_CONFIG = ROOT / "configs" / "train.yaml"
