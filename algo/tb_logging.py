"""TensorBoard logging helpers for net5 training.

All helpers are no-op if `writer is None` so the training loop can stay clean.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # backend non-interactif (pas de fenêtre)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.tensorboard import SummaryWriter


def build_run_name(classes: str, activation: str, lr: float) -> str:
    """Format: 2026-05-30_14-32-10__digits_tanh_lr0.001"""
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{ts}__{classes}_{activation}_lr{lr}"


def make_writer(args) -> Optional[SummaryWriter]:
    """Returns a SummaryWriter or None if --no-tensorboard."""
    if getattr(args, "no_tensorboard", False):
        return None
    run_name = args.run_name or build_run_name(args.classes, args.activation, args.lr)
    log_path = Path(args.logdir) / run_name
    log_path.mkdir(parents=True, exist_ok=True)
    print(f"TensorBoard: {log_path}")
    return SummaryWriter(log_dir=str(log_path))


def log_epoch_scalars(
    writer: Optional[SummaryWriter],
    epoch: int,
    train_loss: float,
    train_acc: float,
    test_loss: float,
    test_acc: float,
    lr: float,
) -> None:
    if writer is None:
        return
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/test", test_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    writer.add_scalar("Accuracy/test", test_acc, epoch)
    writer.add_scalar("Gap/loss", test_loss - train_loss, epoch)
    writer.add_scalar("Gap/accuracy", train_acc - test_acc, epoch)
    writer.add_scalar("LearningRate", lr, epoch)


def log_epoch_histograms(
    writer: Optional[SummaryWriter],
    model: torch.nn.Module,
    epoch: int,
) -> None:
    if writer is None:
        return
    for name, param in model.named_parameters():
        writer.add_histogram(f"weights/{name}", param.data, epoch)
        if param.grad is not None:
            writer.add_histogram(f"gradients/{name}", param.grad, epoch)


def log_confusion_matrix(
    writer: Optional[SummaryWriter],
    epoch: int,
    y_true: list[int],
    y_pred: list[int],
    chars: str,
) -> None:
    if writer is None or not y_true:
        return
    labels = list(range(len(chars)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    n = len(chars)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.4), max(5, n * 0.35)))
    sns.heatmap(
        cm, ax=ax, cmap="Blues", vmin=0, vmax=1,
        xticklabels=list(chars), yticklabels=list(chars),
        cbar=True, square=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (epoch {epoch})")
    fig.tight_layout()
    writer.add_figure("Confusion/test", fig, epoch)
    plt.close(fig)


def log_misclassified(
    writer: Optional[SummaryWriter],
    epoch: int,
    images: Optional[torch.Tensor],
    preds: Optional[list[int]],
    trues: Optional[list[int]],
    chars: str,
    max_items: int = 16,
) -> None:
    if writer is None or images is None or len(images) == 0:
        return
    n = min(max_items, len(images))
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(rows, cols)

    # images sont normalisées (-1,1), on déstandardise pour l'affichage
    imgs = images[:n].detach().cpu() * 0.5 + 0.5

    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        ax.axis("off")
        if i < n:
            ax.imshow(imgs[i].squeeze(0).numpy(), cmap="gray")
            ax.set_title(
                f"p={chars[preds[i]]} / t={chars[trues[i]]}",
                fontsize=8,
            )
    fig.suptitle(f"Misclassified (epoch {epoch})")
    fig.tight_layout()
    writer.add_figure("Errors/misclassified", fig, epoch)
    plt.close(fig)


def log_model_graph(
    writer: Optional[SummaryWriter],
    model: torch.nn.Module,
    sample_input: torch.Tensor,
) -> None:
    if writer is None:
        return
    try:
        writer.add_graph(model, sample_input)
    except Exception as exc:
        print(f"[tb] add_graph failed: {exc}")


def log_embeddings(
    writer: Optional[SummaryWriter],
    model: torch.nn.Module,
    loader,
    device,
    chars: str,
    max_samples: int = 1000,
) -> None:
    """Logs features from the penultimate linear layer (84-dim) for ~max_samples test images."""
    if writer is None:
        return

    # On hook la sortie de l'avant-dernière couche linéaire (Linear(120,84)).
    feats: list[torch.Tensor] = []

    def hook(_module, _inp, output):
        feats.append(output.detach().cpu())

    target_layer = model.classifier[2]  # Linear(120, 84) — voir LeNet5 definition
    handle = target_layer.register_forward_hook(hook)

    model.eval()
    collected_imgs: list[torch.Tensor] = []
    collected_labels: list[int] = []
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            if total >= max_samples:
                break
            imgs = imgs.to(device)
            model(imgs)
            collected_imgs.append(imgs.detach().cpu())
            collected_labels.extend(labels.tolist())
            total += imgs.size(0)
    handle.remove()

    if not feats:
        return

    features = torch.cat(feats, dim=0)[:max_samples]
    images = torch.cat(collected_imgs, dim=0)[:max_samples]
    images = images * 0.5 + 0.5  # déstandardiser pour l'affichage
    labels = collected_labels[:max_samples]
    metadata = [chars[l] for l in labels]

    writer.add_embedding(
        features,
        metadata=metadata,
        label_img=images,
        tag="test_features",
    )


def log_hparams(
    writer: Optional[SummaryWriter],
    args,
    best_test_acc: float,
    best_test_loss: float,
    final_gap_acc: float,
) -> None:
    if writer is None:
        return
    writer.add_hparams(
        hparam_dict={
            "lr": args.lr,
            "batch_size": args.batch_size,
            "activation": args.activation,
            "classes": args.classes,
            "epochs": args.epochs,
        },
        metric_dict={
            "hparam/best_test_acc": best_test_acc,
            "hparam/best_test_loss": best_test_loss,
            "hparam/final_gap_acc": final_gap_acc,
        },
    )
