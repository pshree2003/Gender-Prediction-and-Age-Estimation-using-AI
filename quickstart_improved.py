"""
Improved quickstart: Generate realistic synthetic training data with patterns.
Creates images with features that correlate with gender and age labels.
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.gender_age_ai.utils import AGE_MAX, AGE_MIN, denormalize_age, normalize_age


def create_realistic_synthetic_dataset(num_samples: int = 128, temp_dir: Path | None = None) -> tuple[Path, Path]:
    """
    Generate realistic synthetic face-like images with patterns that correlate to gender/age.
    
    Gender patterns:
    - Male (0): Darker, more contrast, sharper features
    - Female (1): Lighter, softer, warmer tones
    
    Age patterns:
    - Younger: More vibrant colors, smoother
    - Older: More muted colors, texture/noise
    """
    if temp_dir is None:
        temp_dir = Path("data_temp_improved")
    temp_dir.mkdir(exist_ok=True)

    csv_path = temp_dir / "synthetic_data.csv"
    image_dir = temp_dir / "images"
    image_dir.mkdir(exist_ok=True)

    np.random.seed(42)  # For reproducibility
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gender", "age"])
        
        for i in range(num_samples):
            gender = np.random.randint(0, 2)  # 0=male, 1=female
            age = np.random.randint(18, 75)
            
            # Create base image (normalize age to 0-1 range for color variation)
            age_norm = normalize_age(age)
            
            # Generate base colors based on gender and age
            if gender == 0:  # Male: darker, more contrast
                base_color = (50 + int(age_norm * 50), 60 + int(age_norm * 40), 70 + int(age_norm * 35))
                contrast_mult = 1.3
            else:  # Female: lighter, warmer
                base_color = (120 + int(age_norm * 80), 100 + int(age_norm * 60), 110 + int(age_norm * 50))
                contrast_mult = 0.9
            
            # Create 224x224 image
            img_array = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # Fill with base color
            for c in range(3):
                img_array[:, :, c] = int(np.clip(base_color[c], 0, 255))
            
            # Add age-correlated noise (older = more texture/noise)
            noise_level = age_norm * 40  # 0-40 for age 18-75
            noise = np.random.normal(0, noise_level, (224, 224, 3))
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            
            # Add gender-correlated patterns
            if gender == 0:  # Male: add darker vertical lines for facial structure
                for x in range(50, 174, 20):
                    for y in range(224):
                        if y % 3 == 0:  # Sparse pattern
                            img_array[y, x:x+2, :] = np.clip(img_array[y, x:x+2, :] * 0.7, 0, 255).astype(np.uint8)
            else:  # Female: add softer horizontal patterns with pinkish tinge
                img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 1.15, 0, 255).astype(np.uint8)  # Boost red/pink
                for y in range(60, 164, 15):
                    for x in range(224):
                        if x % 4 == 0:
                            img_array[y, x, :] = np.clip(img_array[y, x, :] * 0.85, 0, 255).astype(np.uint8)
            
            # Add age-correlated brightness (younger = slightly brighter)
            brightness_adj = (1.0 - age_norm * 0.3)  # 1.0 for young, 0.7 for old
            img_array = np.clip(img_array * brightness_adj, 0, 255).astype(np.uint8)
            
            # Convert to PIL and save
            img = Image.fromarray(img_array)
            img_name = f"img_{i:04d}.jpg"
            img_path = image_dir / img_name
            img.save(img_path, quality=85)
            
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


def train_realistic_checkpoint(checkpoint_path: Path = Path("artifacts/gender_age_model.pt")) -> None:
    """Train and save a checkpoint using realistic synthetic data."""
    print("Generating realistic synthetic dataset...")
    csv_path, image_dir = create_realistic_synthetic_dataset(num_samples=128)
    print(f"  Created {128} synthetic images with patterns")
    
    print("Loading dataset...")
    from src.gender_age_ai.data import GenderAgeDataset
    
    dataset = GenderAgeDataset(str(csv_path), str(image_dir), transform=build_transforms())
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    from src.gender_age_ai.model import GenderAgeNet
    
    model = GenderAgeNet(pretrained=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    gender_loss_fn = nn.BCEWithLogitsLoss()
    age_loss_fn = nn.SmoothL1Loss()
    
    print("Training for 20 epochs on realistic synthetic data...")
    for epoch in range(1, 21):
        model.train()
        epoch_loss = 0.0
        epoch_gender_acc = 0.0
        epoch_age_mae = 0.0
        num_batches = 0
        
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
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        avg_gender_acc = epoch_gender_acc / num_batches
        avg_age_mae = epoch_age_mae / num_batches
        
        if (epoch - 1) % 5 == 0:
            print(f"  Epoch {epoch:02d}/20 - Loss: {avg_loss:.4f}, Gender Acc: {avg_gender_acc:.2%}, Age MAE: {avg_age_mae:.2f}")
    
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
    print(f"\nCheckpoint saved to {checkpoint_path}")
    
    # Cleanup temporary data
    import shutil
    temp_dir = Path("data_temp_improved")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        print("Temporary training data cleaned up.")


if __name__ == "__main__":
    # Remove old checkpoint to force retraining
    old_checkpoint = Path("artifacts/gender_age_model.pt")
    if old_checkpoint.exists():
        old_checkpoint.unlink()
        print("Removed old checkpoint.\n")
    
    train_realistic_checkpoint()
    print("\nImproved quickstart complete!")
    print("The model has learned patterns correlating image features to gender and age.")
    print("Visit http://localhost:8501 to test predictions.")
