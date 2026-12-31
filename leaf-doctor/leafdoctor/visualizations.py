from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, PercentFormatter

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"


def save_training_curves(history: dict[str, list[float]], figure_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, (loss_axes, accuracy_axes) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    loss_axes.plot(
        epochs, history["train_loss"], color=TRAIN_COLOR, marker="o", label="Train"
    )
    loss_axes.plot(
        epochs, history["val_loss"], color=VAL_COLOR, marker="o", label="Validation"
    )
    loss_axes.set_title("Loss", loc="left")
    loss_axes.set_ylim(bottom=0)
    loss_axes.legend(frameon=False, labelcolor=TEXT_COLOR)

    accuracy_axes.plot(epochs, history["val_accuracy"], color=VAL_COLOR, marker="o")
    accuracy_axes.set_title("Validation accuracy", loc="left")
    accuracy_axes.set_ylim(0, 1.02)
    accuracy_axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    for axes in (loss_axes, accuracy_axes):
        _style_epoch_axes(axes)

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)


def _style_epoch_axes(axes: Axes) -> None:
    axes.set_xlabel("Epoch", color=TEXT_COLOR)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes.tick_params(colors=TEXT_COLOR, length=0)
    axes.grid(axis="y", color=GRID_COLOR)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
