"""
Génère les figures du rapport (docs/rapport/images/).

Lance depuis algo/ :
    python make_report_figures.py

Produit :
    accuracy_comparison.png   barres : exactitude par activation x jeu de classes
    confusion_digits.png      matrice de confusion 10 classes (meilleur modèle chiffres)
    confusion_all.png         matrice de confusion 62 classes (normalisée)
    per_class_digits.png      précision/rappel/F1 par chiffre
    support_digits.png        nombre d'images de test par chiffre
    misclassified_digits.png  exemples de chiffres mal classés
    lenet5_architecture.png   schéma de l'architecture LeNet-5
    resnet_block.png          schéma d'un bloc résiduel
    pipeline.png              chaîne de traitement données -> modèle -> webapp
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from net5 import LeNet5, NistByClassDataset, TEST_TRANSFORM, build_class_map
from evaluate import (compute_metrics, plot_confusion_matrix,
                      plot_per_class_metrics, plot_support, evaluate_detailed)

OUT = Path("../docs/rapport/images")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = Path("checkpoints")

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Comparaison d'exactitude par activation x jeu de classes
# ---------------------------------------------------------------------------

def fig_accuracy_comparison():
    files = {
        ("digits", "tanh"): "best_digits_tanh.pt",
        ("digits", "relu"): "best_digits_relu.pt",
        ("digits", "sigmoid"): "best_digits_sigmoid.pt",
        ("all", "tanh"): "best_all_tanh.pt",
        ("all", "relu"): "best_all_relu.pt",
        ("all", "sigmoid"): "best_all_sigmoid.pt",
    }
    acc = {}
    for key, fname in files.items():
        c = torch.load(CKPT / fname, map_location="cpu", weights_only=False)
        acc[key] = c.get("test_acc", 0.0) * 100

    activations = ["tanh", "relu", "sigmoid"]
    digits = [acc[("digits", a)] for a in activations]
    allc = [acc[("all", a)] for a in activations]

    x = np.arange(len(activations))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width / 2, digits, width, label="Chiffres (10 classes)", color="#4C72B0")
    b2 = ax.bar(x + width / 2, allc, width, label="Tous (62 classes)", color="#C44E52")

    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1,
                    f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in activations])
    ax.set_ylabel("Exactitude test (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Exactitude selon la fonction d'activation et le jeu de classes")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_comparison.png", dpi=130)
    plt.close(fig)
    print("  -> accuracy_comparison.png")


# ---------------------------------------------------------------------------
# 2. Évaluation détaillée d'un checkpoint
# ---------------------------------------------------------------------------

def eval_checkpoint(fname, classes_mode, activation):
    c = torch.load(CKPT / fname, map_location=DEVICE, weights_only=False)
    chars, _ = build_class_map(classes_mode)
    n = len(chars)
    model = LeNet5(num_classes=n, activation=activation).to(DEVICE)
    model.load_state_dict(c["model_state_dict"])
    ds = NistByClassDataset(Path("by_class"), split="test",
                            mode=classes_mode, transform=TEST_TRANSFORM)
    loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0,
                        pin_memory=(DEVICE.type == "cuda"))
    labels, preds = evaluate_detailed(model, loader, DEVICE)
    matrix, precision, recall, f1, support = compute_metrics(labels, preds, n)
    return chars, matrix, precision, recall, f1, support, model, loader


def fig_digits_detail():
    chars, matrix, precision, recall, f1, support, *_ = eval_checkpoint(
        "best_digits_tanh.pt", "digits", "tanh")
    labels = list(chars)
    plot_confusion_matrix(matrix, labels, OUT / "confusion_digits.png", normalize=True)
    plot_per_class_metrics(precision, recall, f1, labels, OUT / "per_class_digits.png")
    plot_support(support, labels, OUT / "support_digits.png")
    plt.close("all")


def fig_all_detail():
    chars, matrix, *_ = eval_checkpoint("best_all_tanh.pt", "all", "tanh")
    plot_confusion_matrix(matrix, list(chars), OUT / "confusion_all.png", normalize=True)
    plt.close("all")


# ---------------------------------------------------------------------------
# 3. Exemples mal classés (chiffres)
# ---------------------------------------------------------------------------

def fig_misclassified():
    chars, _, _, _, _, _, model, loader = eval_checkpoint(
        "best_digits_tanh.pt", "digits", "tanh")
    model.eval()
    # On collecte des erreurs réparties sur les classes (max 2 par vraie classe)
    # pour éviter une grille monotone (sinon que des "vrai 0").
    from collections import defaultdict
    per_true = defaultdict(list)
    cap_per_class = 2
    with torch.no_grad():
        for imgs, labs in loader:
            out = model(imgs.to(DEVICE))
            pred = out.argmax(1).cpu()
            wrong = (pred != labs).nonzero(as_tuple=True)[0]
            for i in wrong.tolist():
                t = int(labs[i])
                if len(per_true[t]) < cap_per_class:
                    per_true[t].append((imgs[i], int(pred[i]), t))
            if sum(len(v) for v in per_true.values()) >= 20 and len(per_true) >= 8:
                break

    flat = [item for t in sorted(per_true) for item in per_true[t]][:20]
    mis_imgs = [a for a, _, _ in flat]
    mis_p = [b for _, b, _ in flat]
    mis_t = [c for _, _, c in flat]

    cols, rows = 5, 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.8))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(mis_imgs):
            img = mis_imgs[k].squeeze(0).numpy() * 0.5 + 0.5
            ax.imshow(img, cmap="gray")
            ax.set_title(f"prédit {chars[mis_p[k]]} / vrai {chars[mis_t[k]]}",
                         fontsize=9, color="#C44E52")
    fig.suptitle("Exemples de chiffres mal classés (LeNet-5 tanh)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "misclassified_digits.png", dpi=130)
    plt.close(fig)
    print("  -> misclassified_digits.png")


# ---------------------------------------------------------------------------
# 4. Schémas d'architecture
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                linewidth=1.2, edgecolor="#333", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.1, color="#555"))


def fig_lenet_architecture():
    fig, ax = plt.subplots(figsize=(13, 3))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3); ax.axis("off")
    stages = [
        ("Entrée\n1×32×32", "#E8E8E8"),
        ("Conv 5×5\n6×28×28\n+ act", "#BBD3E8"),
        ("MaxPool\n6×14×14", "#D6E8BB"),
        ("Conv 5×5\n16×10×10\n+ act", "#BBD3E8"),
        ("MaxPool\n16×5×5", "#D6E8BB"),
        ("FC 120\n+ act", "#E8D0BB"),
        ("FC 84\n+ act", "#E8D0BB"),
        ("FC 10/62\n(logits)", "#E8BBBB"),
    ]
    w, h, gap = 1.35, 1.4, 0.25
    x = 0.2
    centers = []
    for text, color in stages:
        _box(ax, x, 0.8, w, h, text, color)
        centers.append(x + w)
        x += w + gap
    for i in range(len(stages) - 1):
        _arrow(ax, centers[i], 1.5, centers[i] + gap, 1.5)
    ax.set_title("Architecture LeNet-5 (extraction de caractéristiques → classifieur)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "lenet5_architecture.png", dpi=130)
    plt.close(fig)
    print("  -> lenet5_architecture.png")


def fig_resnet_block():
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 9); ax.set_ylim(0, 4); ax.axis("off")
    _box(ax, 0.3, 1.6, 1.1, 0.8, "x", "#E8E8E8")
    _box(ax, 2.0, 1.6, 1.5, 0.8, "Conv 3×3\nBN + act", "#BBD3E8")
    _box(ax, 4.0, 1.6, 1.5, 0.8, "Conv 3×3\nBN", "#BBD3E8")
    _box(ax, 6.2, 1.6, 1.0, 0.8, "+", "#D6E8BB")
    _box(ax, 7.6, 1.6, 1.1, 0.8, "act", "#E8D0BB")
    _arrow(ax, 1.4, 2.0, 2.0, 2.0)
    _arrow(ax, 3.5, 2.0, 4.0, 2.0)
    _arrow(ax, 5.5, 2.0, 6.2, 2.0)
    _arrow(ax, 7.2, 2.0, 7.6, 2.0)
    # raccourci (skip connection)
    ax.add_patch(FancyArrowPatch((0.85, 1.6), (0.85, 0.6), arrowstyle="-",
                                 linewidth=1.1, color="#C44E52"))
    ax.add_patch(FancyArrowPatch((0.85, 0.6), (6.7, 0.6), arrowstyle="-",
                                 linewidth=1.1, color="#C44E52"))
    ax.add_patch(FancyArrowPatch((6.7, 0.6), (6.7, 1.6), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.1, color="#C44E52"))
    ax.text(3.5, 0.35, "raccourci résiduel (identité ou projection 1×1)",
            ha="center", fontsize=8.5, color="#C44E52")
    ax.set_title("Bloc résiduel (ResNet compact)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "resnet_block.png", dpi=130)
    plt.close(fig)
    print("  -> resnet_block.png")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 2.8); ax.axis("off")
    blocks = [
        ("NIST SD19\nby_class\n(PNG)", "#E8E8E8"),
        ("Dataset +\ntransforms\n32×32, augment.", "#D6E8BB"),
        ("Entraînement\nLeNet-5 / ResNet\nactivations maison", "#BBD3E8"),
        ("Suivi\nTensorBoard\n+ checkpoints", "#E8D0BB"),
        ("Évaluation\nmatrices,\nmétriques", "#E8D0BB"),
        ("Interface web\nFlask (dessin /\nupload)", "#E8BBBB"),
    ]
    w, h, gap = 1.7, 1.3, 0.25
    x = 0.15
    centers = []
    for text, color in blocks:
        _box(ax, x, 0.8, w, h, text, color)
        centers.append(x + w)
        x += w + gap
    for i in range(len(blocks) - 1):
        _arrow(ax, centers[i], 1.45, centers[i] + gap, 1.45)
    ax.set_title("Chaîne de traitement du projet", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", dpi=130)
    plt.close(fig)
    print("  -> pipeline.png")


if __name__ == "__main__":
    print("Figures de schéma :")
    fig_lenet_architecture()
    fig_resnet_block()
    fig_pipeline()
    print("Comparaison d'exactitude :")
    fig_accuracy_comparison()
    print("Évaluation chiffres (10 classes) :")
    fig_digits_detail()
    fig_misclassified()
    print("Évaluation tous (62 classes) :")
    fig_all_detail()
    print(f"\nTerminé. Figures dans {OUT.resolve()}")
