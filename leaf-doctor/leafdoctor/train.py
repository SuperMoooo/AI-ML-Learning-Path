import torch
import yaml
from configs.config import TRAIN_CONFIG, TRAIN_CSV, VAL_CSV
from torch.utils.data import DataLoader

from leafdoctor.dataset import LeafDataset, image_transform
from leafdoctor.models import build_model


def load_train_config():
    with open(TRAIN_CONFIG) as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(train_data, model, epochs, optimizer, loss_fn):
    return


N_CLASSES = 15


def main():
    train_config = load_train_config()
    model = build_model(train_config["model"], N_CLASSES, train_config["freeze"])
    device = get_device()
    model.to(device)
    train_loader = DataLoader(
        LeafDataset(TRAIN_CSV, image_transform),
        batch_size=train_config["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        LeafDataset(VAL_CSV, image_transform),
        batch_size=train_config["batch_size"],
        shuffle=False,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), train_config["lr"])


if __name__ == "__main__":
    main()
