"""
Figures complémentaires du rapport, alignées sur le cahier des charges :
    - robustesse au BRUIT (exigée : "motifs bruités présentés au réseau")
    - diagramme de Gantt (planification)
    - échantillons de chiffres bruités (gaussien + sel & poivre)
    - schéma du codage des caractères (image -> tenseur -> one-hot)

Lance depuis algo/ :
    python make_extra_figures.py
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

OUT = Path("../docs/rapport/images")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = Path("checkpoints")
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Bruitage (les tenseurs sont normalisés dans [-1, 1])
# ---------------------------------------------------------------------------

def add_gaussian(x, sigma):
    return torch.clamp(x + sigma * torch.randn_like(x), -1.0, 1.0)


def add_salt_pepper(x, p):
    out = x.clone()
    mask = torch.rand_like(x)
    out[mask < p / 2] = -1.0   # poivre (fond)
    out[mask > 1 - p / 2] = 1.0  # sel (encre)
    return out


# ---------------------------------------------------------------------------
# 1. Robustesse au bruit : exactitude vs niveau de bruit
# ---------------------------------------------------------------------------

def load_digit_model():
    c = torch.load(CKPT / "best_digits_tanh.pt", map_location=DEVICE, weights_only=False)
    model = LeNet5(num_classes=10, activation="tanh").to(DEVICE)
    model.load_state_dict(c["model_state_dict"])
    model.eval()
    return model


def get_test_batches(max_images=6000):
    ds = NistByClassDataset(Path("by_class"), split="test", mode="digits",
                            transform=TEST_TRANSFORM)
    loader = DataLoader(ds, batch_size=512, shuffle=True, num_workers=0)
    imgs, labs, n = [], [], 0
    for x, y in loader:
        imgs.append(x); labs.append(y); n += x.size(0)
        if n >= max_images:
            break
    return torch.cat(imgs), torch.cat(labs)


@torch.no_grad()
def accuracy(model, x, y):
    correct = 0
    for i in range(0, x.size(0), 1024):
        xb = x[i:i + 1024].to(DEVICE)
        pred = model(xb).argmax(1).cpu()
        correct += (pred == y[i:i + 1024]).sum().item()
    return 100.0 * correct / x.size(0)


def fig_noise_robustness():
    model = load_digit_model()
    x, y = get_test_batches()
    print(f"  bruit : {x.size(0)} images de test")

    sigmas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    ps = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]

    acc_g = [accuracy(model, add_gaussian(x, s) if s > 0 else x, y) for s in sigmas]
    acc_sp = [accuracy(model, add_salt_pepper(x, p) if p > 0 else x, y) for p in ps]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot([s for s in sigmas], acc_g, marker="o", color="#4C72B0", linewidth=2)
    for s, a in zip(sigmas, acc_g):
        axes[0].annotate(f"{a:.1f}", (s, a), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8)
    axes[0].set_xlabel("Écart-type du bruit gaussien (σ)")
    axes[0].set_ylabel("Exactitude (%)")
    axes[0].set_title("Robustesse au bruit gaussien")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot([p * 100 for p in ps], acc_sp, marker="s", color="#C44E52", linewidth=2)
    for p, a in zip(ps, acc_sp):
        axes[1].annotate(f"{a:.1f}", (p * 100, a), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8)
    axes[1].set_xlabel("Proportion de pixels altérés (%) — sel & poivre")
    axes[1].set_ylabel("Exactitude (%)")
    axes[1].set_title("Robustesse au bruit impulsionnel (sel & poivre)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Reconnaissance de motifs bruités (LeNet-5 tanh, chiffres)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "noise_robustness.png", dpi=130)
    plt.close(fig)
    print("  -> noise_robustness.png")
    return sigmas, acc_g, ps, acc_sp


# ---------------------------------------------------------------------------
# 2. Échantillons bruités (visuel)
# ---------------------------------------------------------------------------

def fig_noise_samples():
    x, y = get_test_batches(max_images=512)
    # un exemplaire de chaque chiffre 0..9
    chosen = {}
    for i in range(x.size(0)):
        c = int(y[i])
        if c not in chosen:
            chosen[c] = x[i]
        if len(chosen) == 10:
            break
    digits = [chosen[c] for c in range(10)]

    rows = [
        ("Original", [d for d in digits]),
        ("Gaussien σ=0.3", [add_gaussian(d, 0.3) for d in digits]),
        ("Gaussien σ=0.7", [add_gaussian(d, 0.7) for d in digits]),
        ("Sel & poivre 10%", [add_salt_pepper(d, 0.1) for d in digits]),
    ]

    fig, axes = plt.subplots(len(rows), 10, figsize=(12, 5))
    for r, (label, imgs) in enumerate(rows):
        for c in range(10):
            ax = axes[r, c]
            ax.axis("off")
            ax.imshow(imgs[c].squeeze(0).numpy() * 0.5 + 0.5, cmap="gray")
            if c == 0:
                ax.text(-0.6, 0.5, label, transform=ax.transAxes, ha="right",
                        va="center", fontsize=9, rotation=0)
            if r == 0:
                ax.set_title(str(c), fontsize=10)
    fig.suptitle("Chiffres dégradés présentés au réseau", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "noise_samples.png", dpi=130)
    plt.close(fig)
    print("  -> noise_samples.png")


# ---------------------------------------------------------------------------
# 3. Diagramme de Gantt (planification)
# ---------------------------------------------------------------------------

def fig_gantt():
    tasks = [
        ("Cadrage du besoin & état de l'art", 0, 1),
        ("Acquisition & préparation des données", 1, 1.5),
        ("Conception (topologie, codage)", 2, 1.5),
        ("Implémentation LeNet-5", 3, 2),
        ("Activations maison & étude gradient", 4, 2),
        ("Extension 62 classes & ResNet", 5, 2),
        ("Suivi TensorBoard & évaluation", 6, 2),
        ("Tests de robustesse au bruit", 7.5, 1.5),
        ("Interface web (Flask)", 7, 2),
        ("Rédaction du dossier & soutenance", 9, 2),
    ]
    palette = sns.color_palette("viridis", n_colors=len(tasks))
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (name, start, dur) in enumerate(tasks):
        ax.barh(i, dur, left=start, height=0.55, color=palette[i],
                edgecolor="#333", linewidth=0.6)
        ax.text(start + dur + 0.1, i, f"{name}", va="center", fontsize=9)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([f"T{i+1}" for i in range(len(tasks))], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Semaines")
    ax.set_xlim(0, 16)
    ax.set_title("Planification du projet (diagramme de Gantt)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "gantt.png", dpi=130)
    plt.close(fig)
    print("  -> gantt.png")


# ---------------------------------------------------------------------------
# 4. Schéma du codage des caractères
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                linewidth=1.2, edgecolor="#333", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.1, color="#555"))


def fig_encoding():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
    _box(ax, 0.2, 1.1, 2.0, 1.3, "Image PNG\nniveaux de gris\n(taille variable)", "#E8E8E8")
    _box(ax, 2.7, 1.1, 2.1, 1.3, "Entrée codée\ntenseur 1×32×32\npixels dans [-1, 1]", "#BBD3E8")
    _box(ax, 5.3, 1.1, 2.0, 1.3, "Réseau\n(LeNet-5)", "#D6E8BB")
    _box(ax, 7.8, 1.1, 2.0, 1.3, "Logits\n(N valeurs)\n+ softmax", "#E8D0BB")
    _box(ax, 10.0, 1.1, 1.8, 1.3, "Sortie codée\none-hot / indice\nde classe", "#E8BBBB")
    for x1, x2 in [(2.2, 2.7), (4.8, 5.3), (7.3, 7.8), (9.8, 10.0)]:
        _arrow(ax, x1, 1.75, x2, 1.75)
    ax.text(3.75, 0.7, "codage d'entrée", ha="center", fontsize=8, color="#356")
    ax.text(10.9, 0.7, "codage de sortie", ha="center", fontsize=8, color="#933")
    ax.set_title("Modèle de codage des caractères (entrée image → sortie classe)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "encoding.png", dpi=130)
    plt.close(fig)
    print("  -> encoding.png")


if __name__ == "__main__":
    print("Planification :")
    fig_gantt()
    print("Codage des caractères :")
    fig_encoding()
    print("Échantillons bruités :")
    fig_noise_samples()
    print("Robustesse au bruit :")
    res = fig_noise_robustness()
    print("\nRésumé robustesse (pour le rapport) :")
    sigmas, acc_g, ps, acc_sp = res
    print("  Gaussien :", {s: round(a, 1) for s, a in zip(sigmas, acc_g)})
    print("  Sel&poivre :", {p: round(a, 1) for p, a in zip(ps, acc_sp)})
    print(f"\nTerminé. Figures dans {OUT.resolve()}")
