"""
Visualisation du vanishing gradient : compare l'amplitude des gradients
par couche pour tanh / sigmoid / relu pendant un entraînement court.

Usage : python gradient_analysis.py --data by_class --epochs 2
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from net5 import (ACTIVATIONS, CLASS_SETS, LeNet5, NistByClassDataset,
                  TRAIN_TRANSFORM, build_class_map)


# Couches dont on suit le gradient (poids uniquement, pas les biais)
TRACKED_LAYERS = [
    ("C1 (conv1)", "features.0.weight"),
    ("C3 (conv2)", "features.3.weight"),
    ("C5 (fc1)",   "classifier.0.weight"),
    ("F6 (fc2)",   "classifier.2.weight"),
    ("Out (fc3)",  "classifier.4.weight"),
]


def train_and_log_gradients(activation, train_loader, device, epochs, lr, num_classes):
    """Entraîne brièvement et renvoie {nom_couche: [norme_grad par batch]}."""
    model = LeNet5(num_classes=num_classes, activation=activation).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    name_to_param = dict(model.named_parameters())
    history = defaultdict(list)

    model.train()
    for epoch in range(1, epochs + 1):
        for images, labels in tqdm(train_loader, desc=f"[{activation}] epoch {epoch}", leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()

            for display_name, param_name in TRACKED_LAYERS:
                grad = name_to_param[param_name].grad
                history[display_name].append(grad.norm().item())

            optimizer.step()

    return history


def plot_gradient_curves(all_histories, output_path):
    """Une courbe par couche, un subplot par activation, échelle log."""
    activations = list(all_histories.keys())
    fig, axes = plt.subplots(1, len(activations), figsize=(6 * len(activations), 5), sharey=True)
    if len(activations) == 1:
        axes = [axes]

    palette = sns.color_palette("viridis", n_colors=len(TRACKED_LAYERS))

    for ax, act in zip(axes, activations):
        history = all_histories[act]
        for color, (display_name, _) in zip(palette, TRACKED_LAYERS):
            ax.plot(history[display_name], label=display_name, color=color, linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xlabel("Batch")
        ax.set_title(f"Activation : {act}")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Norme L2 du gradient (log)")
    axes[-1].legend(loc="lower left", fontsize=9)
    fig.suptitle("Gradient par couche pendant l'entraînement", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")


def plot_mean_gradient_bars(all_histories, output_path):
    """Bar chart : norme moyenne du gradient par couche, groupée par activation."""
    activations = list(all_histories.keys())
    layers = [name for name, _ in TRACKED_LAYERS]

    means = np.array([
        [np.mean(all_histories[act][layer]) for layer in layers]
        for act in activations
    ])

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(layers))
    width = 0.8 / len(activations)
    palette = sns.color_palette("Set2", n_colors=len(activations))

    for i, (act, color) in enumerate(zip(activations, palette)):
        ax.bar(x + (i - len(activations) / 2 + 0.5) * width, means[i],
               width, label=act, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Norme L2 moyenne du gradient (log)")
    ax.set_yscale("log")
    ax.set_title("Amplitude moyenne du gradient par couche")
    ax.legend()
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")


def plot_layer_ratio(all_histories, output_path):
    """Ratio gradient(couche profonde) / gradient(dernière couche).

    Un ratio proche de 1 = pas de vanishing.
    Un ratio très petit (1e-3, 1e-4) = vanishing gradient avéré.
    """
    activations = list(all_histories.keys())
    last_layer = TRACKED_LAYERS[-1][0]
    layers = [name for name, _ in TRACKED_LAYERS]

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("Set2", n_colors=len(activations))

    for act, color in zip(activations, palette):
        ratios = []
        for layer in layers:
            num = np.mean(all_histories[act][layer])
            den = np.mean(all_histories[act][last_layer])
            ratios.append(num / den if den > 0 else 0.0)
        ax.plot(layers, ratios, marker="o", label=act, color=color, linewidth=2)

    ax.set_yscale("log")
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="même amplitude que la sortie")
    ax.set_ylabel("grad(couche) / grad(Out)  (log)")
    ax.set_title("Atténuation du gradient en remontant vers les premières couches")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Vanishing gradient : tanh vs sigmoid vs relu")
    parser.add_argument("--data", default="by_class")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="reports/gradients")
    parser.add_argument("--activations", nargs="+", default=["tanh", "sigmoid", "relu"],
                        choices=list(ACTIVATIONS))
    parser.add_argument("--classes", choices=list(CLASS_SETS), default="digits")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    chars, _ = build_class_map(args.classes)
    num_classes = len(chars)
    print(f"Classes : {args.classes} ({num_classes})")

    train_dataset = NistByClassDataset(Path(args.data), split="train",
                                       mode=args.classes, transform=TRAIN_TRANSFORM)
    print(f"Dataset train : {len(train_dataset):,} images")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    all_histories = {}
    for act in args.activations:
        print(f"\n=== Entraînement avec {act} ===")
        all_histories[act] = train_and_log_gradients(
            act, train_loader, device, args.epochs, args.lr, num_classes
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("\nGénération des graphiques :")
    plot_gradient_curves(all_histories, output_dir / "gradient_curves.png")
    plot_mean_gradient_bars(all_histories, output_dir / "gradient_mean_per_layer.png")
    plot_layer_ratio(all_histories, output_dir / "gradient_ratio.png")

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
