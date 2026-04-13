from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import crop_face_or_keep_image, load_image


class GenderAgeDataset(Dataset):
    def __init__(self, csv_path: str | Path, image_root: str | Path, transform=None):
        self.records = pd.read_csv(csv_path)
        self.image_root = Path(image_root)
        self.transform = transform

        required_columns = {"image_path", "age", "gender"}
        missing = required_columns - set(self.records.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records.iloc[index]
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = self.image_root / image_path

        image = load_image(image_path)
        image = crop_face_or_keep_image(image)

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        age = torch.tensor(float(row["age"]), dtype=torch.float32)
        gender = torch.tensor(float(row["gender"]), dtype=torch.float32)
        return image, gender, age
