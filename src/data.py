from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform, eval_transform


def create_imagefolder_datasets(
    data_root: Path, image_size: int
) -> Tuple[datasets.ImageFolder, datasets.ImageFolder, datasets.ImageFolder, List[str]]:
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"
    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("train, val ve test klasörleri beklenen konumda değil")
    train_transform, val_transform, test_transform = create_transforms(image_size)
    train_dataset = datasets.ImageFolder(root=str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(root=str(val_dir), transform=val_transform)
    test_dataset = datasets.ImageFolder(root=str(test_dir), transform=test_transform)
    class_names = train_dataset.classes
    return train_dataset, val_dataset, test_dataset, class_names


def create_dataloaders(
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    root_path = Path(data_root)
    train_dataset, val_dataset, test_dataset, class_names = create_imagefolder_datasets(root_path, image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader, class_names

