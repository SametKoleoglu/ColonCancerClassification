import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.inference import load_model_from_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data\\split")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default="models\\best_model.pt")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def create_test_loader(
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, List[str]]:
    root_path = Path(data_root)
    test_dir = root_path / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Test klasoru bulunamadi: {test_dir}")
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    dataset = datasets.ImageFolder(root=str(test_dir), transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, dataset.classes


def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    all_logits: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_paths: List[str] = []
    softmax = nn.Softmax(dim=1)
    dataset = loader.dataset
    samples = dataset.samples
    current_index = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            batch_size = labels.size(0)
            batch_paths = [samples[i][0] for i in range(current_index, current_index + batch_size)]
            current_index += batch_size
            logits = model(images)
            probs = softmax(logits)
            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_paths.extend(batch_paths)
    logits_array = np.concatenate(all_logits, axis=0)
    probs_array = np.concatenate(all_probs, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    return logits_array, probs_array, labels_array, all_paths


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
) -> dict:
    preds = probs.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds)
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    metrics: dict = {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    num_classes = probs.shape[1]
    if num_classes == 2:
        positive_probs = probs[:, 1]
        try:
            auc = roc_auc_score(labels, positive_probs)
            fpr, tpr, thresholds = roc_curve(labels, positive_probs)
            metrics["roc_auc"] = float(auc)
            metrics["roc_curve"] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist(),
            }
        except ValueError:
            pass
    elif num_classes > 2:
        try:
            auc_macro_ovr = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
            metrics["roc_auc_macro_ovr"] = float(auc_macro_ovr)
        except ValueError:
            pass
    return metrics


def save_metrics(metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "test_metrics.txt"
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write(f"Accuracy: {metrics.get('accuracy'):.4f}\n")
        if "roc_auc" in metrics:
            f.write(f"ROC AUC: {metrics.get('roc_auc'):.4f}\n")
        if "roc_auc_macro_ovr" in metrics:
            f.write(f"ROC AUC macro OVR: {metrics.get('roc_auc_macro_ovr'):.4f}\n")
        f.write("\nClassification Report:\n")
        report = metrics.get("classification_report", {})
        for label, values in report.items():
            if isinstance(values, dict) and "precision" in values:
                f.write(
                    f"{label}: precision={values['precision']:.4f}, "
                    f"recall={values['recall']:.4f}, "
                    f"f1={values['f1-score']:.4f}, "
                    f"support={values['support']}\n"
                )
        f.write("\nConfusion Matrix:\n")
        cm = metrics.get("confusion_matrix")
        if cm is not None:
            for row in cm:
                f.write(" ".join(str(x) for x in row) + "\n")


def save_predictions(
    paths: List[str],
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "test_predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["path", "true_label", "pred_label"] + [f"prob_{cls}" for cls in class_names]
        writer.writerow(header)
        preds = probs.argmax(axis=1)
        for path, label_idx, pred_idx, prob_row in zip(paths, labels, preds, probs):
            row = [path, class_names[label_idx], class_names[pred_idx]] + [f"{p:.6f}" for p in prob_row]
            writer.writerow(row)


def plot_confusion_matrix(
    metrics: dict,
    class_names: List[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_list = metrics.get("confusion_matrix")
    if cm_list is None:
        return
    cm = np.array(cm_list)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader, class_names = create_test_loader(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    checkpoint_path = Path(args.checkpoint)
    model, saved_class_names, saved_image_size = load_model_from_checkpoint(
        checkpoint_path=str(checkpoint_path),
        device=device,
    )
    if saved_class_names and saved_class_names != class_names:
        print(f"Uyari: checkpoint class_names {saved_class_names}, dataset class_names {class_names}")
    if saved_image_size and saved_image_size != args.image_size:
        print(f"Uyari: checkpoint image_size {saved_image_size}, arg image_size {args.image_size}")
    print("Test degerlendirmesi basliyor")
    print(f"Cihaz: {device}")
    print(f"Test ornek sayisi: {len(test_loader.dataset)}")
    logits, probs, labels, paths = run_inference(model, test_loader, device)
    metrics = compute_metrics(probs, labels, class_names)
    print(f"Test Accuracy: {metrics.get('accuracy'):.4f}")
    if "roc_auc" in metrics:
        print(f"Test ROC AUC: {metrics.get('roc_auc'):.4f}")
    if "roc_auc_macro_ovr" in metrics:
        print(f"Test ROC AUC macro OVR: {metrics.get('roc_auc_macro_ovr'):.4f}")
    print("Classification report, confusion matrix ve tahminler dosyaya kaydedildi")
    output_dir = Path(args.output_dir)
    save_metrics(metrics, output_dir)
    save_predictions(paths, labels, probs, class_names, output_dir)
    plot_confusion_matrix(metrics, class_names, output_dir)


if __name__ == "__main__":
    main()

