import pandas as pd
from configs.config import IMAGES, PROCESSED, ROOT
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SEED = 42


def list_images() -> pd.DataFrame:
    image_paths = sorted(
        path for path in IMAGES.glob("*/*") if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    images = pd.DataFrame(
        {
            "path": [path.relative_to(ROOT).as_posix() for path in image_paths],
            "label": [path.parent.name for path in image_paths],
        }
    )
    images["label_index"] = images["label"].astype("category").cat.codes
    return images


def save_splits() -> None:
    images = list_images()
    train, held_out = train_test_split(
        images, test_size=0.2, stratify=images["label"], random_state=SEED
    )
    val, test = train_test_split(
        held_out, test_size=0.5, stratify=held_out["label"], random_state=SEED
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED / "train.csv", index=False)
    val.to_csv(PROCESSED / "val.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)
    print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")


if __name__ == "__main__":
    save_splits()
