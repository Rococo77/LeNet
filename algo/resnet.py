"""
ResNet compact pour la reconnaissance de caractères manuscrits NIST by_class.

Seconde architecture (en complément de LeNet-5) pensée pour mieux tenir le cas
multiclasses (62 classes). Les connexions résiduelles atténuent le vanishing
gradient — voir gradient_analysis.py — et toutes les activations sont écrites à
la main (voir activations.py), pas issues du framework PyTorch.

Architecture (entrée 1x32x32) :
    stem   : Conv(1->16) + BatchNorm + activation
    stage1 : blocs résiduels  16 -> 16   (stride 1)
    stage2 : blocs résiduels  16 -> 32   (stride 2, downsample)
    stage3 : blocs résiduels  32 -> 64   (stride 2, downsample)
    tête   : AdaptiveAvgPool -> Linear(64, num_classes)

Entraînement : python resnet.py --train --classes all --activation leaky_relu
Évaluation   : python resnet.py --eval --checkpoint checkpoints/resnet_best.pt
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Dataset, transforms, mapping de classes et boucles génériques : réutilisés
# tels quels depuis net5 (aucune duplication).
from net5 import (
    CLASS_SETS,
    NistByClassDataset,
    TRAIN_TRANSFORM,
    TEST_TRANSFORM,
    build_class_map,
    train_one_epoch,
    evaluate,
)
from activations import ACTIVATIONS
from tb_logging import (
    make_writer,
    log_epoch_scalars,
    log_epoch_histograms,
    log_confusion_matrix,
    log_misclassified,
    log_model_graph,
    log_hparams,
)


# ---------------------------------------------------------------------------
# Modèle : ResNet compact
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    """Bloc résiduel à deux convolutions 3x3 (BatchNorm + activation maison).

    Le raccourci (skip) ajoute l'entrée à la sortie. Quand le nombre de canaux
    ou la résolution change (stride != 1), il passe par une projection 1x1.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int, act):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = act()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = act()

        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.act2(out)


class CompactResNet(nn.Module):
    def __init__(self, num_classes: int = 10, activation: str = "relu",
                 blocks_per_stage: int = 1):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Activation inconnue : {activation}. "
                             f"Choix : {list(ACTIVATIONS)}")
        act = ACTIVATIONS[activation]

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            act(),
        )
        self.stage1 = self._make_stage(16, 16, blocks_per_stage, stride=1, act=act)
        self.stage2 = self._make_stage(16, 32, blocks_per_stage, stride=2, act=act)
        self.stage3 = self._make_stage(32, 64, blocks_per_stage, stride=2, act=act)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    @staticmethod
    def _make_stage(in_ch, out_ch, n_blocks, stride, act):
        layers = [BasicBlock(in_ch, out_ch, stride, act)]
        for _ in range(n_blocks - 1):
            layers.append(BasicBlock(out_ch, out_ch, 1, act))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ResNet compact sur NIST by_class")
    parser.add_argument("--data", default="by_class", help="Chemin vers by_class/")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--checkpoint", default="checkpoints/resnet_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--activation", choices=list(ACTIVATIONS), default="relu")
    parser.add_argument("--blocks", type=int, default=1,
                        help="Nombre de blocs résiduels par étage (1 = léger, 2 = +capacité)")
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
    print(f"Modèle     : ResNet compact ({args.blocks} bloc(s)/étage)")
    print(f"Classes    : {args.classes} ({num_classes})")
    print(f"Activation : {args.activation} (maison)")

    data_root = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model = CompactResNet(num_classes=num_classes, activation=args.activation,
                          blocks_per_stage=args.blocks).to(device)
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
                    "model": "resnet",
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "test_acc": test_acc,
                    "activation": args.activation,
                    "blocks_per_stage": args.blocks,
                    "classes_mode": args.classes,
                    "num_classes": num_classes,
                    "chars": chars,
                }, checkpoint_path)
                print(f"  -> Checkpoint sauvegardé (acc={best_acc*100:.2f}%)")

        # log_embeddings est spécifique à LeNet (couche ciblée en dur) -> ignoré.
        log_hparams(writer, args, best_acc, best_loss_at_best_acc, final_gap_acc)
        if writer is not None:
            writer.close()

        print(f"\nEntraînement terminé. Meilleure précision test : {best_acc*100:.2f}%")

    elif args.eval:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        blocks = checkpoint.get("blocks_per_stage", args.blocks)
        activation = checkpoint.get("activation", args.activation)
        model = CompactResNet(num_classes=num_classes, activation=activation,
                              blocks_per_stage=blocks).to(device)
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
