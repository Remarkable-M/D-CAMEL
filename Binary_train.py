from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import build_model_config
from src.data import get_dataset
from src.models import Teacher_Binary


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the binary teacher model")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--bert-model", type=Path, default=PROJECT_ROOT / "models" / "bert-base-uncased")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "weights" / "teacher.pt")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "runs" / "binary")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--binary-setting",
        choices=("negative_nonnegative", "negative_positive"),
        default="negative_nonnegative",
        help="Whether zero labels are included as non-negative or excluded.",
    )
    parser.add_argument(
        "--classification-weight",
        type=float,
        default=0.5,
        help="Weight of BCE in the BCE/L1 hybrid objective.",
    )
    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_pickle(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def build_loaders(data_dir: Path, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    train = get_dataset(load_pickle(data_dir / "mosei_pro_train.pkl"))
    dev = get_dataset(load_pickle(data_dir / "mosei_pro_dev.pkl"))
    test = get_dataset(load_pickle(data_dir / "mosei_pro_test.pkl"))
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(dev, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


def move_batch(batch, device: torch.device):
    tensors = tuple(t.to(device) for t in batch)
    input_ids, input_mask, my_mask, segment_ids, visual, audio, labels = tensors
    return (
        input_ids.squeeze(1),
        input_mask.squeeze(1),
        my_mask.squeeze(1),
        segment_ids.squeeze(1),
        visual.squeeze(1),
        audio.squeeze(1),
        labels,
    )


def hybrid_binary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    setting: str,
    classification_weight: float,
) -> tuple[torch.Tensor, int]:
    predictions = logits.reshape(-1)
    raw_labels = labels.reshape(-1)
    binary_labels = (raw_labels >= 0).float()
    valid = torch.ones_like(raw_labels, dtype=torch.bool)
    if setting == "negative_positive":
        valid = raw_labels != 0

    if not torch.any(valid):
        return predictions.sum() * 0.0, 0

    bce = F.binary_cross_entropy_with_logits(predictions, binary_labels, reduction="none")
    regression = F.l1_loss(predictions, raw_labels, reduction="none")
    per_sample = classification_weight * bce + (1.0 - classification_weight) * regression
    return per_sample[valid].mean(), int(valid.sum().item())


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    setting: str,
    classification_weight: float,
    optimizer: AdamW | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(loader, desc="train" if training else "dev"):
            inputs = move_batch(batch, device)
            labels = inputs[-1]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs[:-1])
            loss, count = hybrid_binary_loss(logits, labels, setting, classification_weight)
            if training and count:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * count
            total_items += count

    if total_items == 0:
        raise RuntimeError("No valid samples were available for this binary setting")
    return total_loss / total_items


def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="test"):
            inputs = move_batch(batch, device)
            predictions.append(model(*inputs[:-1]).reshape(-1).cpu().numpy())
            labels.append(inputs[-1].reshape(-1).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(labels)


def binary_metrics(predictions: np.ndarray, labels: np.ndarray, setting: str) -> tuple[float, float]:
    valid = np.ones(labels.shape, dtype=bool)
    if setting == "negative_positive":
        valid = labels != 0
    pred_classes = predictions[valid] >= 0
    true_classes = labels[valid] >= 0
    return (
        accuracy_score(true_classes, pred_classes),
        f1_score(true_classes, pred_classes, average="weighted"),
    )


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.classification_weight <= 1.0:
        raise ValueError("--classification-weight must be between 0 and 1")

    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; seed: {args.seed}; setting: {args.binary_setting}")

    train_loader, dev_loader, test_loader = build_loaders(args.data_dir.resolve(), args.batch_size)
    model = Teacher_Binary(build_model_config(args.bert_model), dropout=0.3).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    best_dev_loss = float("inf")
    with SummaryWriter(str(args.log_dir)) as writer:
        for epoch in range(1, args.epochs + 1):
            train_loss = run_epoch(
                model, train_loader, device, args.binary_setting, args.classification_weight, optimizer
            )
            dev_loss = run_epoch(model, dev_loader, device, args.binary_setting, args.classification_weight)
            scheduler.step(dev_loss)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/dev", dev_loss, epoch)
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
            print(f"Epoch {epoch:03d} | train={train_loss:.6f} | dev={dev_loss:.6f}")
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                torch.save(model.state_dict(), args.output)

    state = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(state)
    predictions, labels = predict(model, test_loader, device)
    accuracy, weighted_f1 = binary_metrics(predictions, labels, args.binary_setting)
    print(f"Best dev loss: {best_dev_loss:.6f}")
    print(f"Test Acc-2: {accuracy:.6f}; weighted F1: {weighted_f1:.6f}")
    print(f"Checkpoint: {args.output.resolve()}")


if __name__ == "__main__":
    main()

