"""
Fast improved quickstart: Realistic synthetic data trained for 10 epochs.
Focus on quality over speed - should complete in ~2-3 minutes on CPU.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from src.gender_age_ai.utils import AGE_MAX, AGE_MIN, denormalize_age, normalize_age


def create_realistic_synthetic_dataset(num_samples: int = 96, temp_dir: Path | None = None) -> tuple[Path, Path]:
    """
    Generate realistic synthetic face-like images with patterns.
    Patterns correlate to gender and age for meaningful learning.
    """
    if temp_dir is None:
        temp_dir = Path("data_temp_v2")
    temp_dir.mkdir(exist_ok=True)

    csv_path = temp_dir / "synthetic_data.csv"
    image_dir = temp_dir / "images"
    image_dir.mkdir(exist_ok=True)

    np.random.seed(42)
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gender", "age"])
        
        for i in range(num_samples):
            gender = np.random.randint(0, 2)  # 0=male, 1=female
            age = np.random.randint(18, 75)
            age_norm = normalize_age(age)
            
            # Base colors: male=darker, female=lighter/warmer
            if gender == 0:
                base = np.array([60, 70, 80], dtype=np.float32) + age_norm * np.array([50, 40, 30], dtype=np.float32)
            else:
                base = np.array([130, 110, 120], dtype=np.float32) + age_norm * np.array([60, 50, 40], dtype=np.float32)
            
            # Create image
            img_array = np.zeros((224, 224, 3), dtype=np.uint8)
            for c in range(3):
                img_array[:, :, c] = int(np.clip(base[c], 0, 255))
            
            # Add age-dependent texture (older = more noise)
            noise = np.random.normal(0, age_norm * 35, (224, 224, 3))
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            
            # Add gender-dependent patterns
            if gender == 0:  # Male: vertical structure
                for y in range(224):
                    if y % 2 == 0:
                        pattern_mask = np.random.rand(224) > 0.7
                        img_array[y, pattern_mask, :] = np.clip(img_array[y, pattern_mask, :] * 0.6, 0, 255).astype(np.uint8)
            else:  # Female: warmer tones + horizontal softness
                img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 1.2, 0, 255).astype(np.uint8)
                img_array[:, :, 1] = np.clip(img_array[:, :, 1] * 0.9, 0, 255).astype(np.uint8)
                for y in range(224):
                    if y % 3 == 0:
                        img_array[y, :, :] = np.clip(img_array[y, :, :] * 0.95, 0, 255).astype(np.uint8)
            
            # Brightness varies with age (younger = brighter)
            brightness = 1.0 - age_norm * 0.25
            img_array = np.clip(img_array * brightness, 0, 255).astype(np.uint8)
            
            img = Image.fromarray(img_array)
            img_name = f"img_{i:04d}.jpg"
            img.save(image_dir / img_name, quality=85)
            writer.writerow([img_name, gender, age])
    
    return csv_path, image_dir


def build_transforms(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def train_fast_checkpoint(checkpoint_path: Path = Path("artifacts/gender_age_model.pt")) -> None:
    """Train on realistic synthetic data - fast version."""
    print("Generating realistic synthetic dataset...")
    csv_path, image_dir = create_realistic_synthetic_dataset(num_samples=96)
    
    print("Loading dataset...")
    from src.gender_age_ai.data import GenderAgeDataset
    from src.gender_age_ai.model import GenderAgeNet
    
    dataset = GenderAgeDataset(str(csv_path), str(image_dir), transform=build_transforms())
    loader = DataLoader(dataset, batch_size=12, shuffle=True, num_workers=0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    model = GenderAgeNet(pretrained=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    gender_loss_fn = nn.BCEWithLogitsLoss()
    age_loss_fn = nn.SmoothL1Loss()
    
    print("Training for 10 epochs on realistic synthetic data...")
    print("This teaches the model: darker/structured images → male, lighter/warm images → female")
    print("And: noisier images → older age, cleaner images → younger age\n")
    
    for epoch in range(1, 11):
        model.train()
        epoch_loss = 0.0
        epoch_gender_acc = 0.0
        epoch_age_mae = 0.0
        
        for images, genders, ages in loader:
            images = images.to(device)
            genders = genders.to(device).float()
            ages = ages.to(device).float()
            ages_norm = (ages - AGE_MIN) / (AGE_MAX - AGE_MIN)
            
            optimizer.zero_grad()
            gender_logits, age_preds = model(images)
            
            gender_loss = gender_loss_fn(gender_logits.squeeze(), genders)
            age_probs = torch.sigmoid(age_preds.squeeze())
            age_loss = age_loss_fn(age_probs, ages_norm)
            loss = gender_loss + 0.5 * age_loss
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            with torch.no_grad():
                gender_preds = (torch.sigmoid(gender_logits.squeeze()) >= 0.5).float()
                epoch_gender_acc += (gender_preds == genders).float().mean().item()
                age_estimates = denormalize_age(torch.sigmoid(age_preds.squeeze()))
                epoch_age_mae += torch.abs(age_estimates - ages).mean().item()
        
        avg_loss = epoch_loss / len(loader)
        avg_gender_acc = epoch_gender_acc / len(loader)
        avg_age_mae = epoch_age_mae / len(loader)
        
        print(f"Epoch {epoch:02d}/10 - Loss: {avg_loss:.3f} | Gender Acc: {avg_gender_acc:.1%} | Age MAE: {avg_age_mae:.1f} years")
    
    # Save checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "image_size": 224,
        "pretrained": False,
    }, checkpoint_path)
    print(f"\n✓ Checkpoint saved to {checkpoint_path}")
    
    # Cleanup
    import shutil
    temp_dir = Path("data_temp_v2")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    old_checkpoint = Path("artifacts/gender_age_model.pt")
    if old_checkpoint.exists():
        old_checkpoint.unlink()
    
    train_fast_checkpoint()
    print("\n" + "="*70)
    print("Training complete!")
    print("The model has learned patterns correlating visual features to gender/age.")
    print("Reload http://localhost:8501 to test with the improved checkpoint.")
    print("="*70)
