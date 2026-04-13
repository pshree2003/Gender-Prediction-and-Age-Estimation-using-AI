from __future__ import annotations

from pathlib import Path
from typing import IO, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

ImageSource = Union[str, Path, IO[bytes], Image.Image]
AGE_MIN = 18.0
AGE_MAX = 75.0


def normalize_age(age: float) -> float:
    return (float(age) - AGE_MIN) / (AGE_MAX - AGE_MIN)


def denormalize_age(age_value: float) -> float:
    return AGE_MIN + age_value * (AGE_MAX - AGE_MIN)


def load_image(image_source: ImageSource) -> Image.Image:
    if isinstance(image_source, Image.Image):
        return image_source.convert("RGB")
    return Image.open(image_source).convert("RGB")


def detect_largest_face(image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    return int(x), int(y), int(w), int(h)


def crop_face_or_keep_image(image: Image.Image) -> Image.Image:
    rgb = np.array(image)
    face = detect_largest_face(rgb)
    if face is None:
        return image

    x, y, w, h = face
    margin_x = int(w * 0.15)
    margin_y = int(h * 0.20)

    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(rgb.shape[1], x + w + margin_x)
    bottom = min(rgb.shape[0], y + h + margin_y)

    return Image.fromarray(rgb[top:bottom, left:right])


def gender_label_from_logits(logit: float) -> str:
    return "Female" if logit >= 0 else "Male"
