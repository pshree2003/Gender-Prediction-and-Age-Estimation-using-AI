"""
Quick start script: generate a sample checkpoint for demo purposes.
Trains on synthetic data for 5 epochs and saves to artifacts/gender_age_model.pt.
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.gender_age_ai.model import GenderAgeNet


def create_synthetic_dataset(num_samples: int = 64, temp_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate synthetic images and a CSV metadata file."""
    if temp_dir is None:
        temp_dir = Path("data_temp")
    temp_dir.mkdir(exist_ok=True)

    csv_path = temp_dir / "synthetic_data.csv"
    image_dir = temp_dir / "images"
    image_dir.mkdir(exist_ok=True)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gender", "age"])
        
        for i in range(num_samples):
            # Generate random image (RGB)
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            # Random gender (0 or 1) and age (18-65)
            gender = np.random.randint(0, 2)
            age = np.random.randint(18, 65)
            
            img_name = f"img_{i:04d}.jpg"
            img_path = image_dir / img_name
            img.save(img_path)
            
            # Use relative path: just the filename, image_dir is the root
            writer.writerow([img_name, gender, age])
    
    return csv_path, image_dir


def build_transforms(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def train_quick_checkpoint(checkpoint_path: Path = Path("artifacts/gender_age_model.pt")) -> None:
    """Train and save a checkpoint using synthetic data."""
    print("Generating synthetic dataset...")
    csv_path, image_dir = create_synthetic_dataset(num_samples=64)
    
    print("Loading dataset...")
    from src.gender_age_ai.data import GenderAgeDataset
    
    dataset = GenderAgeDataset(str(csv_path), str(image_dir), transform=build_transforms())
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = GenderAgeNet(pretrained=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    gender_loss_fn = nn.BCEWithLogitsLoss()
    age_loss_fn = nn.SmoothL1Loss()
    
    print("Training for 5 epochs...")
    for epoch in range(1, 6):
        model.train()
        epoch_loss = 0.0
        
        for images, genders, ages in loader:
            images = images.to(device)
            genders = genders.to(device).float()
            ages = ages.to(device).float()
            
            optimizer.zero_grad()
            gender_logits, age_preds = model(images)
            
            gender_loss = gender_loss_fn(gender_logits.squeeze(), genders)
            age_loss = age_loss_fn(age_preds.squeeze(), ages)
            loss = gender_loss + 0.25 * age_loss
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(loader)
        print(f"  Epoch {epoch}/5 - Loss: {avg_loss:.4f}")
    
    # Save checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": 224,
            "pretrained": False,
        },
        checkpoint_path,
    )
    print(f"Checkpoint saved to {checkpoint_path}")
    
    # Cleanup temporary data
    import shutil
    temp_dir = Path("data_temp")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        print("Temporary data cleaned up.")


if __name__ == "__main__":
    train_quick_checkpoint()
    print("\nQuickstart complete! The app is ready to use at http://localhost:8501")
