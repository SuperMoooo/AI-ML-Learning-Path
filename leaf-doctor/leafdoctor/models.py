import torch
from torchvision import models


def build_model(name, n_classes, freeze) -> torch.nn.Module:
    model = None
    match name:
        case "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.requires_grad_(not freeze)
            model.fc = torch.nn.Linear(model.fc.in_features, n_classes)
        case _:
            raise ValueError()
    return model
