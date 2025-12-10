import os
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from .config import OUTPUT_DIR


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Iterable[str],
    title: str,
    filename: str,
) -> None:
    """
    Grafica y guarda una matriz de confusión como imagen PNG.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    class_names = list(class_names)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_ylabel("Etiqueta real")
    ax.set_xlabel("Etiqueta predicha")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    full_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(full_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Matriz de confusión guardada en: {full_path}")


def plot_feature_histograms(iris_data) -> None:
    """
    Genera histogramas de las características (solo train) y los guarda en un PNG.
    """
    import pandas as pd  # por si acaso

    df = iris_data.X_train.copy()
    df["target"] = iris_data.y_train.map(
        lambda idx: iris_data.target_names[idx]
    )

    num_features = len(iris_data.feature_names)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    for i, feature in enumerate(iris_data.feature_names):
        for class_idx, class_name in enumerate(iris_data.target_names):
            subset = df[df["target"] == class_name]
            axes[i].hist(
                subset[feature],
                alpha=0.5,
                label=class_name,
            )
        axes[i].set_title(feature)
        axes[i].legend()

    plt.tight_layout()
    hist_path = os.path.join(OUTPUT_DIR, "feature_histograms.png")
    plt.savefig(hist_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Histogramas de features guardados en: {hist_path}\n")
