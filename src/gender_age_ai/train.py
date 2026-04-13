from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

try:
    from .data import GenderAgeDataset
    from .model import GenderAgeNet
except ImportError:  # pragma: no cover - allows running as a script
    from data import GenderAgeDataset
    from model import GenderAgeNet


def build_transforms(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def train_one_epoch(model, loader, optimizer, device, age_weight: float):
    model.train()
    gender_loss_fn = nn.BCEWithLogitsLoss()
    age_loss_fn = nn.SmoothL1Loss()
    running_loss = 0.0
    correct = 0
    total = 0
    age_error = 0.0

    for images, genders, ages in loader:
        images = images.to(device)
        genders = genders.to(device)
        ages = ages.to(device)

        optimizer.zero_grad()
        gender_logits, age_preds = model(images)

        gender_loss = gender_loss_fn(gender_logits, genders)
        age_loss = age_loss_fn(age_preds, ages)
        loss = gender_loss + age_weight * age_loss
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = (torch.sigmoid(gender_logits) >= 0.5).float()
        correct += (predictions == genders).sum().item()
        total += images.size(0)
        age_error += torch.abs(age_preds - ages).sum().item()

    return {
        "loss": running_loss / max(1, total),
        "gender_accuracy": correct / max(1, total),
        "age_mae": age_error / max(1, total),
    }


@torch.no_grad()
def evaluate(model, loader, device, age_weight: float):
    model.eval()
    gender_loss_fn = nn.BCEWithLogitsLoss()
    age_loss_fn = nn.SmoothL1Loss()
    running_loss = 0.0
    correct = 0
    total = 0
    age_error = 0.0

    for images, genders, ages in loader:
        images = images.to(device)
        genders = genders.to(device)
        ages = ages.to(device)

        gender_logits, age_preds = model(images)
        gender_loss = gender_loss_fn(gender_logits, genders)
        age_loss = age_loss_fn(age_preds, ages)
        loss = gender_loss + age_weight * age_loss

        running_loss += loss.item() * images.size(0)
        predictions = (torch.sigmoid(gender_logits) >= 0.5).float()
        correct += (predictions == genders).sum().item()
        total += images.size(0)
        age_error += torch.abs(age_preds - ages).sum().item()

    return {
        "loss": running_loss / max(1, total),
        "gender_accuracy": correct / max(1, total),
        "age_mae": age_error / max(1, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train gender prediction and age estimation model")
    parser.add_argument("--csv", required=True, help="CSV file with image_path, age, and gender columns")
    parser.add_argument("--image-root", default=".", help="Base directory for relative image paths")
    parser.add_argument("--output-dir", default="artifacts", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--age-weight", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision pretrained weights if available")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = GenderAgeDataset(args.csv, args.image_root, transform=build_transforms(args.image_size))
    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(indices, test_size=args.val_size, random_state=42, shuffle=True)

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = GenderAgeNet(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    checkpoint_path = output_dir / "gender_age_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args.age_weight)
        val_metrics = evaluate(model, val_loader, device, args.age_weight)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_metrics['loss']:.4f} train_gender_acc={train_metrics['gender_accuracy']:.4f} train_age_mae={train_metrics['age_mae']:.2f} | "
            f"val_loss={val_metrics['loss']:.4f} val_gender_acc={val_metrics['gender_accuracy']:.4f} val_age_mae={val_metrics['age_mae']:.2f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "pretrained": args.pretrained,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
