import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple
import shutil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="data\\split")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true")
    return parser.parse_args()


def validate_ratios(train: float, val: float, test: float) -> None:
    total = train + val + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train, val ve test oranlarının toplamı 1 olmalı")
    if train <= 0 or val <= 0 or test <= 0:
        raise ValueError("train, val ve test oranları pozitif olmalı")


def discover_class_dirs(data_root: Path) -> List[Path]:
    if not data_root.exists():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {data_root}")
    class_dirs = [p for p in data_root.iterdir() if p.is_dir()]
    if not class_dirs:
        raise RuntimeError(f"{data_root} altında sınıf klasörü bulunamadı")
    return sorted(class_dirs)


def normalize_class_name(name: str) -> str:
    parts = name.split(".")
    if len(parts) > 1:
        cleaned = parts[1]
    else:
        cleaned = name
    cleaned = cleaned.strip().lower().replace(" ", "_")
    return cleaned


def collect_images(class_dir: Path) -> List[Path]:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in class_dir.iterdir() if p.suffix.lower() in image_extensions and p.is_file()]
    if not images:
        raise RuntimeError(f"{class_dir} içinde görüntü dosyası bulunamadı")
    return images


def split_indices(n: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[List[int], List[int], List[int]]:
    indices = list(range(n))
    random.shuffle(indices)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    if not train_indices or not val_indices or not test_indices:
        raise RuntimeError("Oranlar bu sınıf için boş bir bölüme yol açtı")
    return train_indices, val_indices, test_indices


def prepare_split_structure(output_dir: Path, class_names: List[str]) -> Dict[str, Dict[str, Path]]:
    splits = ["train", "val", "test"]
    mapping: Dict[str, Dict[str, Path]] = {}
    for split in splits:
        mapping[split] = {}
        split_root = output_dir / split
        split_root.mkdir(parents=True, exist_ok=True)
        for cls in class_names:
            class_root = split_root / cls
            class_root.mkdir(parents=True, exist_ok=True)
            mapping[split][cls] = class_root
    return mapping


def distribute_images(
    class_dirs: List[Path],
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    copy_mode: bool,
) -> None:
    class_names = [normalize_class_name(p.name) for p in class_dirs]
    split_dirs = prepare_split_structure(output_dir, class_names)
    for class_dir, class_name in zip(class_dirs, class_names):
        images = collect_images(class_dir)
        train_idx, val_idx, test_idx = split_indices(len(images), train_ratio, val_ratio, test_ratio)
        for split, indices in zip(["train", "val", "test"], [train_idx, val_idx, test_idx]):
            target_root = split_dirs[split][class_name]
            for idx in indices:
                src = images[idx]
                dst = target_root / src.name
                if copy_mode:
                    shutil.copy2(src, dst)
                else:
                    shutil.move(str(src), dst)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)
    random.seed(args.seed)
    data_root = Path(args.data_root)
    output_root = Path(args.output_dir)
    class_dirs = discover_class_dirs(data_root)
    distribute_images(
        class_dirs=class_dirs,
        output_dir=output_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        copy_mode=args.copy,
    )


if __name__ == "__main__":
    main()

