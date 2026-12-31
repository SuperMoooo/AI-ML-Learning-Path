import torch
import yaml
from configs.config import CHECKPOINTS, FIGURES, TRAIN_CONFIG, TRAIN_CSV, VAL_CSV
from torch.utils.data import DataLoader

from leafdoctor.dataset import LeafDataset, image_transform
from leafdoctor.models import build_model
from leafdoctor.visualizations import save_training_curves


def load_train_config():
    with open(TRAIN_CONFIG) as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(
    train_data: DataLoader[tuple[torch.Tensor, int]],
    val_data: DataLoader[tuple[torch.Tensor, int]],
    model: torch.nn.Module,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
) -> dict[str, list[float]]:
    device = next(model.parameters()).device
    best_accuracy = 0.0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x, y in train_data:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss: torch.Tensor = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        train_loss = epoch_loss / len(train_data)
        val_accuracy, val_loss = validate(val_data, model, loss_fn)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Accuracy: {val_accuracy:.2%}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), CHECKPOINTS / "best.pt")

    return history


def validate(
    val_data: DataLoader[tuple[torch.Tensor, int]],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
) -> tuple[float, float]:
    device = next(model.parameters()).device
    total_loss = 0.0
    correct_predictions = 0

    model.eval()
    with torch.no_grad():
        for x, y in val_data:
            x, y = x.to(device), y.to(device)
            score = model(x)
            total_loss += loss_fn(score, y).item()
            predictions = score.argmax(dim=1)
            correct_predictions += (predictions == y).sum().item()

    accuracy = correct_predictions / len(val_data.dataset)
    average_loss = total_loss / len(val_data)
    return accuracy, average_loss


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

    history = train(
        train_loader, val_loader, model, train_config["epochs"], optimizer, loss_fn
    )
    save_training_curves(history, FIGURES / "training_curves.png")


if __name__ == "__main__":
    main()
