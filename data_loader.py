import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class DataConfig:
    images_dir: Optional[str] = None
    masks_dir: Optional[str] = None
    train_images_dir: Optional[str] = None
    train_masks_dir: Optional[str] = None
    test_images_dir: Optional[str] = None
    test_masks_dir: Optional[str] = None
    input_size: int = 128
    batch_size: int = 8
    num_workers: int = 0
    random_seed: int = 42
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def _scan_image_files(directory: str) -> Dict[str, str]:
    directory_path = Path(directory)
    if not directory_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = {}
    for path in directory_path.iterdir():
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            files[path.stem] = str(path)
    return files


def _pair_image_mask_files(images_dir: str, masks_dir: str) -> List[Tuple[str, str]]:
    image_files = _scan_image_files(images_dir)
    mask_files = _scan_image_files(masks_dir)
    common_keys = sorted(set(image_files.keys()) & set(mask_files.keys()))
    if not common_keys:
        raise RuntimeError(f"No matching image/mask pairs were found in: {images_dir} and {masks_dir}")
    return [(image_files[k], mask_files[k]) for k in common_keys]


def _split_train_val(
    pairs: List[Tuple[str, str]],
    val_ratio: float,
    random_seed: int,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    indices = np.arange(len(pairs))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=random_seed,
        shuffle=True,
    )
    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]
    return train_pairs, val_pairs


def create_splits(config: DataConfig) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    if config.images_dir is None or config.masks_dir is None:
        raise ValueError("images_dir and masks_dir must be provided for combined split mode.")

    pairs = _pair_image_mask_files(config.images_dir, config.masks_dir)
    indices = np.arange(len(pairs))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(config.val_ratio + config.test_ratio),
        random_state=config.random_seed,
        shuffle=True,
    )

    val_share_of_temp = config.val_ratio / (config.val_ratio + config.test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1 - val_share_of_temp),
        random_state=config.random_seed,
        shuffle=True,
    )

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]
    test_pairs = [pairs[i] for i in test_idx]
    return train_pairs, val_pairs, test_pairs


class SaliencyDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        input_size: int = 128,
        train_mode: bool = False,
    ) -> None:
        self.pairs = pairs
        self.input_size = input_size
        self.train_mode = train_mode

    def __len__(self) -> int:
        return len(self.pairs)

    def _resize(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        image_resized = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)
        return image_resized, mask_resized

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        if np.random.rand() < 0.5:
            alpha = 1.0 + np.random.uniform(-0.2, 0.2)
            beta = np.random.uniform(-0.1, 0.1)
            image = np.clip(image * alpha + beta, 0.0, 1.0)

        if np.random.rand() < 0.4:
            h, w = image.shape[:2]
            scale = np.random.uniform(0.85, 1.0)
            ch, cw = int(h * scale), int(w * scale)
            y0 = np.random.randint(0, h - ch + 1)
            x0 = np.random.randint(0, w - cw + 1)
            image = image[y0 : y0 + ch, x0 : x0 + cw]
            mask = mask[y0 : y0 + ch, x0 : x0 + cw]
            image, mask = self._resize(image, mask)

        return image, mask

    def __getitem__(self, idx: int):
        image_path, mask_path = self.pairs[idx]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError(f"Failed loading pair: {image_path}, {mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0

        image, mask = self._resize(image, mask)
        if self.train_mode:
            image, mask = self._augment(image, mask)

        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)
        mask = (mask > 0.5).astype(np.float32)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


def save_split_files(split_dir: str, train_pairs, val_pairs, test_pairs) -> None:
    os.makedirs(split_dir, exist_ok=True)
    mapping = {
        "train.txt": train_pairs,
        "val.txt": val_pairs,
        "test.txt": test_pairs,
    }
    for filename, pairs in mapping.items():
        with open(os.path.join(split_dir, filename), "w", encoding="utf-8") as f:
            for img, msk in pairs:
                f.write(f"{img}\t{msk}\n")


def load_split_file(path: str) -> List[Tuple[str, str]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            img, msk = line.strip().split("\t")
            pairs.append((img, msk))
    return pairs


def build_dataloaders(config: DataConfig, split_dir: str = "configs/splits"):
    train_pairs, val_pairs, test_pairs = create_splits(config)
    save_split_files(split_dir, train_pairs, val_pairs, test_pairs)

    train_set = SaliencyDataset(train_pairs, input_size=config.input_size, train_mode=True)
    val_set = SaliencyDataset(val_pairs, input_size=config.input_size, train_mode=False)
    test_set = SaliencyDataset(test_pairs, input_size=config.input_size, train_mode=False)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader, test_loader


def build_dataloaders_from_presplit(config: DataConfig, split_dir: str = "configs/splits"):
    if config.train_images_dir is None or config.train_masks_dir is None:
        raise ValueError("train_images_dir and train_masks_dir are required for pre-split mode.")
    if config.test_images_dir is None or config.test_masks_dir is None:
        raise ValueError("test_images_dir and test_masks_dir are required for pre-split mode.")

    train_all_pairs = _pair_image_mask_files(config.train_images_dir, config.train_masks_dir)
    test_pairs = _pair_image_mask_files(config.test_images_dir, config.test_masks_dir)
    train_pairs, val_pairs = _split_train_val(train_all_pairs, config.val_ratio, config.random_seed)

    save_split_files(split_dir, train_pairs, val_pairs, test_pairs)

    train_set = SaliencyDataset(train_pairs, input_size=config.input_size, train_mode=True)
    val_set = SaliencyDataset(val_pairs, input_size=config.input_size, train_mode=False)
    test_set = SaliencyDataset(test_pairs, input_size=config.input_size, train_mode=False)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader, test_loader
