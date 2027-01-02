import torch
from configs.config import CHECKPOINTS, TEST_CSV
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from leafdoctor.dataset import LeafDataset, image_transform
from leafdoctor.models import build_model
from leafdoctor.train import N_CLASSES, get_device, load_train_config


def main() -> None:
    config = load_train_config()
    device = get_device()
    model = build_model(config["model"], N_CLASSES, config["freeze"])
    model.load_state_dict(torch.load(CHECKPOINTS / "best.pt", map_location=device))
    model.to(device).eval()

    test_loader = DataLoader(LeafDataset(TEST_CSV, image_transform), batch_size=64)
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            predicted_labels += logits.argmax(dim=1).tolist()
            true_labels += labels.tolist()

    print(classification_report(true_labels, predicted_labels, zero_division=0))


if __name__ == "__main__":
    main()
