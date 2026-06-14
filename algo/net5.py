"""
LeNet-5 pour la reconnaissance de caractères manuscrits NIST by_class.

Deux modes :
- digits : 10 classes (chiffres 0-9, dossiers 30-39)
- all    : 62 classes (chiffres + A-Z + a-z, dossiers 30-39 + 41-5A + 61-7A)

Entraînement : python net5.py --train --classes all
Évaluation   : python net5.py --eval --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from tb_logging import (
    make_writer,
    log_epoch_scalars,
    log_epoch_histograms,
    log_confusion_matrix,
    log_misclassified,
    log_model_graph,
    log_embeddings,
    log_hparams,
)

# ---------------------------------------------------------------------------
# Mapping classes
# ---------------------------------------------------------------------------

CLASS_SETS = {
    "digits": "0123456789",
    "all": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
}


def build_class_map(mode: str):
    """Renvoie (chars, folder_map) :
        chars       : str des caractères dans l'ordre des index de classe
        folder_map  : {index: nom_dossier_hex}
    """
    if mode not in CLASS_SETS:
        raise ValueError(f"Mode inconnu : {mode}. Choix : {list(CLASS_SETS)}")
    chars = CLASS_SETS[mode]
    folder_map = {i: f"{ord(c):x}" for i, c in enumerate(chars)}
    return chars, folder_map


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NistByClassDataset(Dataset):
    """Charge les images PNG NIST by_class pour un sous-ensemble de classes.

    Train  -> hsf_0
    Test   -> hsf_1
    """

    def __init__(self, root: str, split: str = "train", mode: str = "digits", transform=None):
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        self.chars, folder_map = build_class_map(mode)

        root_path = Path(root)
        subdir_name = "hsf_0" if split == "train" else "hsf_1"

        missing = []
        for label, folder_name in folder_map.items():
            class_dir = root_path / folder_name / subdir_name
            if not class_dir.exists():
                missing.append(str(class_dir))
                continue
            for img_path in class_dir.glob("*.png"):
                self.samples.append((str(img_path), label))

        if missing:
            print(f"[warn] {len(missing)} dossier(s) manquant(s), ex : {missing[:3]}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, label


# Alias rétro-compatibilité (ancien nom de classe)
NistDigitsDataset = NistByClassDataset


# ---------------------------------------------------------------------------
# Modèle LeNet-5
# ---------------------------------------------------------------------------

ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
}


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 10, activation: str = "tanh"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Activation inconnue : {activation}. "
                             f"Choix : {list(ACTIVATIONS)}")
        act = ACTIVATIONS[activation]

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            act(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            act(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            act(),
            nn.Linear(120, 84),
            act(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


# ---------------------------------------------------------------------------
# Entraînement / évaluation
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, collect_predictions: bool = False):
    """Évalue le modèle. Si collect_predictions=True, retourne aussi y_true,
    y_pred et un petit batch d'images mal classées pour le logging TB.

    Returns:
        (loss, acc) si collect_predictions=False
        (loss, acc, y_true, y_pred, mis_imgs, mis_preds, mis_trues) sinon
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    y_true: list[int] = []
    y_pred: list[int] = []
    mis_imgs: list[torch.Tensor] = []
    mis_preds: list[int] = []
    mis_trues: list[int] = []
    MAX_MIS = 16

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

        if collect_predictions:
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predicted.cpu().tolist())
            if len(mis_imgs) < MAX_MIS:
                wrong = predicted.ne(labels).nonzero(as_tuple=True)[0]
                for idx in wrong.tolist():
                    if len(mis_imgs) >= MAX_MIS:
                        break
                    mis_imgs.append(images[idx].detach().cpu())
                    mis_preds.append(int(predicted[idx].item()))
                    mis_trues.append(int(labels[idx].item()))

    loss_avg = running_loss / total
    acc = correct / total

    if not collect_predictions:
        return loss_avg, acc

    mis_tensor = torch.stack(mis_imgs) if mis_imgs else None
    return loss_avg, acc, y_true, y_pred, mis_tensor, mis_preds, mis_trues


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LeNet-5 sur NIST by_class")
    parser.add_argument("--data", default="by_class", help="Chemin vers by_class/")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--activation", choices=list(ACTIVATIONS), default="tanh")
    parser.add_argument("--classes", choices=list(CLASS_SETS), default="digits",
                        help="digits = 10 classes, all = 62 classes (chiffres + lettres)")
    parser.add_argument("--logdir", default="runs",
                        help="Dossier racine des logs TensorBoard")
    parser.add_argument("--run-name", default=None,
                        help="Nom du sous-dossier de run (auto si non fourni)")
    parser.add_argument("--no-tensorboard", action="store_true",
                        help="Désactive le logging TensorBoard")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    if device.type == "cuda":
        print(f"GPU        : {torch.cuda.get_device_name(0)}")

    chars, _ = build_class_map(args.classes)
    num_classes = len(chars)
    print(f"Classes    : {args.classes} ({num_classes})")
    print(f"Activation : {args.activation}")

    data_root = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model = LeNet5(num_classes=num_classes, activation=args.activation).to(device)
    criterion = nn.CrossEntropyLoss()

    if args.train:
        print("Chargement du dataset…")
        train_dataset = NistByClassDataset(data_root, split="train",
                                           mode=args.classes, transform=TRAIN_TRANSFORM)
        test_dataset = NistByClassDataset(data_root, split="test",
                                          mode=args.classes, transform=TEST_TRANSFORM)
        print(f"  Train : {len(train_dataset):,} images")
        print(f"  Test  : {len(test_dataset):,} images")

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
        )

        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        writer = make_writer(args)
        sample_input = next(iter(train_loader))[0][:1].to(device)
        log_model_graph(writer, model, sample_input)

        best_acc = 0.0
        best_loss_at_best_acc = float("inf")
        final_gap_acc = 0.0

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )

            collect = writer is not None
            if collect:
                (test_loss, test_acc, y_true, y_pred,
                 mis_imgs, mis_preds, mis_trues) = evaluate(
                    model, test_loader, criterion, device,
                    collect_predictions=True,
                )
            else:
                test_loss, test_acc = evaluate(
                    model, test_loader, criterion, device,
                )

            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()

            log_epoch_scalars(writer, epoch, train_loss, train_acc,
                              test_loss, test_acc, current_lr)
            log_epoch_histograms(writer, model, epoch)
            if collect:
                log_confusion_matrix(writer, epoch, y_true, y_pred, chars)
                log_misclassified(writer, epoch, mis_imgs, mis_preds,
                                  mis_trues, chars)

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train loss={train_loss:.4f} acc={train_acc*100:.2f}% | "
                f"Test  loss={test_loss:.4f} acc={test_acc*100:.2f}%"
            )

            if test_acc > best_acc:
                best_acc = test_acc
                best_loss_at_best_acc = test_loss
                final_gap_acc = train_acc - test_acc
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "test_acc": test_acc,
                    "activation": args.activation,
                    "classes_mode": args.classes,
                    "num_classes": num_classes,
                    "chars": chars,
                }, checkpoint_path)
                print(f"  -> Checkpoint sauvegardé (acc={best_acc*100:.2f}%)")

        log_embeddings(writer, model, test_loader, device, chars)
        log_hparams(writer, args, best_acc, best_loss_at_best_acc, final_gap_acc)
        if writer is not None:
            writer.close()

        print(f"\nEntraînement terminé. Meilleure précision test : {best_acc*100:.2f}%")

    elif args.eval:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Checkpoint chargé — epoch {checkpoint['epoch']}, "
              f"acc enregistrée={checkpoint['test_acc']*100:.2f}%")

        test_dataset = NistByClassDataset(data_root, split="test",
                                          mode=args.classes, transform=TEST_TRANSFORM)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"Test loss={test_loss:.4f} | Test acc={test_acc*100:.2f}%")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
