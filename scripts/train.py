import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.data import create_dataloaders
from src.model import create_model, create_optimizer_and_scheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data\\split")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=str, default="models")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    preds = output.argmax(dim=1)
    correct = (preds == target).sum().item()
    total = target.size(0)
    return correct / total


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> Tuple[float, float]:
    model.train(optimizer is not None)
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    num_batches = len(loader)
    for batch_idx, (images, targets) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        if optimizer is not None:
            optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        acc = accuracy(outputs.detach(), targets)
        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        running_acc += acc * batch_size
        total_samples += batch_size
        if batch_idx == 1 or batch_idx == num_batches or batch_idx % 10 == 0:
            avg_loss = running_loss / total_samples
            avg_acc = running_acc / total_samples
            phase = "Train" if optimizer is not None else "Val/Test"
            print(
                f"{phase} | Batch {batch_idx}/{num_batches} "
                f"Anlik Loss: {loss.item():.4f} "
                f"Ort Loss: {avg_loss:.4f} "
                f"Ort Acc: {avg_acc:.4f}"
            )
    epoch_loss = running_loss / total_samples
    epoch_acc = running_acc / total_samples
    return epoch_loss, epoch_acc


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure()
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Val Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=300)
    plt.close()
    plt.figure()
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train vs Val Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=300)
    plt.close()


def train() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_available = torch.cuda.is_available()
    cuda_device_count = torch.cuda.device_count() if cuda_available else 0
    cuda_version = getattr(torch.version, "cuda", None)
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = create_model(num_classes=len(class_names), pretrained=args.pretrained)
    model.to(device)
    optimizer, scheduler = create_optimizer_and_scheduler(
        model=model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        t_max=args.epochs,
    )
    criterion = nn.CrossEntropyLoss()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    print("Egitim basliyor")
    print(f"Cihaz: {device}")
    print(f"CUDA available: {cuda_available}, device_count: {cuda_device_count}, cuda_version: {cuda_version}")
    if cuda_available and cuda_device_count > 0:
        print(f"GPU[0]: {torch.cuda.get_device_name(0)}")
    print(f"Siniflar: {class_names}")
    print(
        f"Ayarlar -> epochs: {args.epochs}, batch_size: {args.batch_size}, "
        f"lr: {args.learning_rate}, weight_decay: {args.weight_decay}, "
        f"image_size: {args.image_size}"
    )
    best_val_acc = 0.0
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    best_model_path = output_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 50)
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion, None)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        scheduler.step()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "class_names": class_names,
                    "image_size": args.image_size,
                },
                best_model_path,
            )
        print(
            f"Epoch Sonucu -> "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} "
            f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, results_dir)
    print("\nTest degerlendirmesi basliyor")
    test_loss, test_acc = run_epoch(model, test_loader, device, criterion, None)
    print(f"Test Sonucu -> Loss: {test_loss:.4f} Acc: {test_acc:.4f}")


if __name__ == "__main__":
    train()

