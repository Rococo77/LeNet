"""
Évaluation détaillée du LeNet-5 : précision par classe + matrice de confusion.

Lit la configuration (activation, classes) depuis le checkpoint.

Usage : python evaluate.py --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from net5 import (ACTIVATIONS, CLASS_SETS, LeNet5, NistByClassDataset,
                  TEST_TRANSFORM, build_class_map)


def evaluate_detailed(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Évaluation"):
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())

    return np.array(all_labels), np.array(all_preds)


def compute_metrics(labels, preds, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(labels, preds):
        matrix[true, pred] += 1

    tp = np.diag(matrix)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    support = tp + fn

    precision = np.divide(tp, tp + fp, out=np.zeros(num_classes, dtype=float), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(num_classes, dtype=float), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=float),
        where=(precision + recall) > 0,
    )

    return matrix, precision, recall, f1, support


def plot_confusion_matrix(matrix, labels, output_path, normalize=False):
    n = matrix.shape[0]
    # taille adaptative : ~0.25" par classe, min 7"
    size = max(7, 0.25 * n + 4)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        data = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums > 0)
        fmt = ".2f"
        title = "Matrice de confusion (normalisée par classe réelle)"
    else:
        data = matrix
        fmt = "d"
        title = "Matrice de confusion"

    # Annotations seulement si peu de classes
    annot = (n <= 12)

    sns.heatmap(
        data,
        annot=annot,
        fmt=fmt if annot else "",
        cmap="Blues",
        cbar=True,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")
    return fig


def plot_per_class_metrics(precision, recall, f1, labels, output_path):
    n = len(precision)
    classes = np.arange(n)
    width = 0.27
    size = max(10, 0.22 * n + 5)

    fig, ax = plt.subplots(figsize=(size, 5))
    ax.bar(classes - width, precision * 100, width, label="Précision", color="#4C72B0")
    ax.bar(classes, recall * 100, width, label="Rappel", color="#55A868")
    ax.bar(classes + width, f1 * 100, width, label="F1", color="#C44E52")

    ax.set_xticks(classes)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Métriques par classe")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")
    return fig


def plot_support(support, labels, output_path):
    n = len(support)
    size = max(10, 0.22 * n + 5)
    fig, ax = plt.subplots(figsize=(size, 4))
    sns.barplot(x=list(labels), y=support, ax=ax, color="#8172B2")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Support par classe (dataset de test)")
    # Annoter seulement si pas trop dense
    if n <= 20:
        for i, v in enumerate(support):
            ax.text(i, v, f"{int(v):,}", ha="center", va="bottom", fontsize=8)
    ax.margins(y=0.15)
    plt.setp(ax.get_xticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    print(f"  -> {output_path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Évaluation LeNet-5 NIST by_class")
    parser.add_argument("--data", default="by_class")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--activation", choices=list(ACTIVATIONS), default=None,
                        help="Override (sinon lit depuis le checkpoint, fallback tanh)")
    parser.add_argument("--classes", choices=list(CLASS_SETS), default=None,
                        help="Override (sinon lit depuis le checkpoint, fallback digits)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    activation = args.activation or checkpoint.get("activation", "tanh")
    classes_mode = args.classes or checkpoint.get("classes_mode", "digits")
    chars, _ = build_class_map(classes_mode)
    num_classes = len(chars)
    print(f"Activation : {activation}")
    print(f"Classes    : {classes_mode} ({num_classes})")

    model = LeNet5(num_classes=num_classes, activation=activation).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Checkpoint chargé — epoch {checkpoint['epoch']}, "
          f"acc enregistrée={checkpoint['test_acc']*100:.2f}%")

    test_dataset = NistByClassDataset(Path(args.data), split="test",
                                      mode=classes_mode, transform=TEST_TRANSFORM)
    print(f"Dataset test : {len(test_dataset):,} images")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    labels, preds = evaluate_detailed(model, test_loader, device)
    matrix, precision, recall, f1, support = compute_metrics(labels, preds, num_classes)
    global_acc = np.diag(matrix).sum() / matrix.sum()
    print(f"Précision globale : {global_acc*100:.2f}%")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    print("Génération des graphiques :")
    char_labels = list(chars)
    plot_confusion_matrix(matrix, char_labels, output_dir / "confusion_matrix.png")
    plot_confusion_matrix(matrix, char_labels, output_dir / "confusion_matrix_normalized.png", normalize=True)
    plot_per_class_metrics(precision, recall, f1, char_labels, output_dir / "per_class_metrics.png")
    plot_support(support, char_labels, output_dir / "support.png")

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
