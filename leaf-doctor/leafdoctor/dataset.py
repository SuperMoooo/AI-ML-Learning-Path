from collections.abc import Callable
from pathlib import Path

import pandas as pd
from configs.config import ROOT
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

image_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


class LeafDataset(Dataset[tuple[Tensor, int]]):
    def __init__(
        self, csv_path: Path, transform: Callable[[Image.Image], Tensor]
    ) -> None:
        self.images = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.images.iloc[index]
        image = Image.open(ROOT / row["path"]).convert("RGB")
        return self.transform(image), int(row["label_index"])
