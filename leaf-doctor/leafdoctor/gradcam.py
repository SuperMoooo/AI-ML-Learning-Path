import matplotlib.pyplot as plt
import torch
from configs.config import CHECKPOINTS, FIGURES, TEST_CSV
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from leafdoctor.dataset import IMAGENET_MEAN, IMAGENET_STD, LeafDataset, image_transform
from leafdoctor.models import build_model
from leafdoctor.train import N_CLASSES, get_device, load_train_config


def main() -> None:
    config = load_train_config()
    device = get_device()
    # Grad-CAM needs gradients to reach layer4, so the backbone stays unfrozen.
    model = build_model(config["model"], N_CLASSES, freeze=False)
    model.load_state_dict(torch.load(CHECKPOINTS / "best.pt", map_location=device))
    model.to(device).eval()

    image, _ = LeafDataset(TEST_CSV, image_transform)[0]

    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        heatmap = cam(input_tensor=image.unsqueeze(0), targets=None)[0]

    rgb_image = image.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
    overlay = show_cam_on_image(rgb_image.clip(0, 1), heatmap, use_rgb=True)

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.imsave(FIGURES / "gradcam.png", overlay)


if __name__ == "__main__":
    main()
