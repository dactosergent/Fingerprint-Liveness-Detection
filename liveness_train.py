"""
liveness_train.py
------------------
Script 1: Data preprocessing and model training for the Fingerprint PAD module.

Loads dataset_split/train and dataset_split/val (created by prepare_dataset.py),
builds a MobileNetV3-Small transfer-learning classifier (LIVE=0, SPOOF=1),
trains it with Adam for >= 20 epochs, and saves the trained weights to
models/liveness_model.pth.

Usage:
    python liveness_train.py
    python liveness_train.py --epochs 30 --batch_size 16 --lr 0.001 --freeze_backbone
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# --------------------------------------------------------------------------
# Snippet 1: Data Preprocessing and Augmentation Pipeline
# --------------------------------------------------------------------------
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ]),
    'val_test': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])
}


# --------------------------------------------------------------------------
# Snippet 2: Model Architecture Setup (Transfer Learning)
# --------------------------------------------------------------------------
def build_liveness_model(pretrained=True, freeze_backbone=False):
    # Load lightweight MobileNetV3-Small model
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)

    if freeze_backbone:
        # Freeze all feature-extraction layers; only the new head will train.
        # Recommended when the dataset is very small (~60 images).
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace the classification head for binary classification (Live vs Spoof)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 2)

    return model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()

    running_loss = 0.0
    running_correct = 0
    total = 0

    torch.set_grad_enabled(train)
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        if train:
            optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        preds = torch.argmax(outputs, dim=1)
        running_loss += loss.item() * inputs.size(0)
        running_correct += torch.sum(preds == labels).item()
        total += inputs.size(0)

    return running_loss / total, running_correct / total


def main():
    parser = argparse.ArgumentParser(description="Train the fingerprint liveness (PAD) classifier.")
    parser.add_argument("--data_dir", type=str, default="dataset_split")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--freeze_backbone", action="store_true",
                         help="Freeze pretrained feature layers (recommended for very small datasets).")
    parser.add_argument("--model_out", type=str, default="models/liveness_model.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=data_transforms['train'])
    val_ds = datasets.ImageFolder(data_dir / "val", transform=data_transforms['val_test'])

    # ImageFolder assigns indices alphabetically -> 'live'=0, 'spoof'=1,
    # which matches the assignment convention (LIVE=0, SPOOF=1).
    print(f"Class mapping: {train_ds.class_to_idx}")
    assert train_ds.class_to_idx == {"live": 0, "spoof": 1}, (
        "Expected class_to_idx == {'live': 0, 'spoof': 1}. "
        "Check that dataset_split/train contains exactly 'live' and 'spoof' subfolders."
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_liveness_model(pretrained=True, freeze_backbone=args.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
    )

    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s. Best val_acc={best_val_acc:.4f}")

    # Save best weights
    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, model_out)
    print(f"Saved trained model to: {model_out.resolve()}")

    # Save training history + class mapping alongside the model for reference
    meta_path = model_out.parent / "train_meta.json"
    with open(meta_path, "w") as f:
        json.dump({
            "class_to_idx": train_ds.class_to_idx,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "best_val_acc": best_val_acc,
            "history": history,
        }, f, indent=2)
    print(f"Saved training metadata to: {meta_path.resolve()}")


if __name__ == "__main__":
    main()
