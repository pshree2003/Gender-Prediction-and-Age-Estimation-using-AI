from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torchvision import transforms

try:
    from .model import GenderAgeNet
    from .utils import AGE_MAX, AGE_MIN, crop_face_or_keep_image, denormalize_age, gender_label_from_logits, load_image
except ImportError:  # pragma: no cover - allows running as a script
    from model import GenderAgeNet
    from utils import AGE_MAX, AGE_MIN, crop_face_or_keep_image, denormalize_age, gender_label_from_logits, load_image


def build_inference_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


@torch.no_grad()
def predict_image(checkpoint_path: str | Path, image_source: Any, device: str | None = None):
    if not str(checkpoint_path).strip():
        raise FileNotFoundError("Checkpoint path is empty. Train the model first or provide a valid .pt file.")

    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    image_size = int(checkpoint.get("image_size", 224))
    pretrained = bool(checkpoint.get("pretrained", False))

    model = GenderAgeNet(pretrained=pretrained)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    runtime_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(runtime_device)

    image = load_image(image_source)
    image = crop_face_or_keep_image(image)
    transform = build_inference_transform(image_size)
    tensor = transform(image).unsqueeze(0).to(runtime_device)

    gender_logits, age_prediction = model(tensor)
    gender_probability = torch.sigmoid(gender_logits).item()
    age_value = denormalize_age(torch.sigmoid(age_prediction).item())
    age_value = max(AGE_MIN, min(AGE_MAX, age_value))

    return {
        "gender": gender_label_from_logits(gender_logits.item()),
        "gender_probability": gender_probability,
        "age": age_value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict gender and age from a face image")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--image", required=True, help="Path to the input image")
    args = parser.parse_args()

    result = predict_image(args.checkpoint, args.image)
    print(f"Predicted gender: {result['gender']} ({result['gender_probability']:.2%})")
    print(f"Estimated age: {result['age']:.1f} years")


if __name__ == "__main__":
    main()
