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
from src.metrics import multiclass_acc
from src.models import Student, Teacher_Binary


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the distilled regression student")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--bert-model", type=Path, default=PROJECT_ROOT / "models" / "bert-base-uncased")
    parser.add_argument("--teacher-weights", type=Path, default=PROJECT_ROOT / "weights" / "teacher.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "weights" / "student.pt")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "runs" / "regression")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight of the ground-truth regression loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--binary-setting",
        choices=("negative_nonnegative", "negative_positive"),
        default="negative_nonnegative",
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


def load_models(config: dict, checkpoint_path: Path, device: torch.device) -> tuple[Teacher_Binary, Student]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Teacher checkpoint not found: {checkpoint_path}\n"
            "Train Binary_train.py first or pass --teacher-weights."
        )

    teacher = Teacher_Binary(config, dropout=0.3).to(device)
    student = Student(config, dropout=0.3).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    teacher.load_state_dict(state, strict=True)

    backbone_state = {key: value for key, value in state.items() if key.startswith("BaseNetwork.")}
    if not backbone_state:
        raise RuntimeError("The teacher checkpoint contains no BaseNetwork.* parameters")
    load_result = student.load_state_dict(backbone_state, strict=False)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys while loading the student backbone: {load_result.unexpected_keys}")

    teacher.requires_grad_(False)
    teacher.eval()
    return teacher, student


def distillation_loss(
    student_output: torch.Tensor,
    teacher_output: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    student_values = student_output.reshape(-1)
    hard_loss = F.smooth_l1_loss(student_values, labels.reshape(-1))
    distill_loss = F.l1_loss(student_values, teacher_output.reshape(-1))
    return alpha * hard_loss + (1.0 - alpha) * distill_loss


def run_epoch(
    teacher: Teacher_Binary,
    student: Student,
    loader: DataLoader,
    device: torch.device,
    alpha: float,
    optimizer: AdamW | None = None,
) -> float:
    training = optimizer is not None
    teacher.eval()
    student.train(training)
    total_loss = 0.0
    total_items = 0
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in tqdm(loader, desc="train" if training else "dev"):
            inputs = move_batch(batch, device)
            labels = inputs[-1]
            if training:
                optimizer.zero_grad(set_to_none=True)
            student_output = student(*inputs[:-1])
            with torch.no_grad():
                teacher_output = teacher(*inputs[:-1])
            loss = distillation_loss(student_output, teacher_output, labels, alpha)
            if training:
                loss.backward()
                optimizer.step()
            count = labels.numel()
            total_loss += loss.item() * count
            total_items += count
    return total_loss / total_items


def predict(model: Student, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="test"):
            inputs = move_batch(batch, device)
            predictions.append(model(*inputs[:-1]).reshape(-1).cpu().numpy())
            labels.append(inputs[-1].reshape(-1).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(labels)


def regression_metrics(predictions: np.ndarray, labels: np.ndarray, setting: str) -> dict[str, float]:
    clipped_predictions = np.clip(predictions, -3.0, 3.0)
    clipped_labels = np.clip(labels, -3.0, 3.0)
    valid = np.ones(labels.shape, dtype=bool)
    if setting == "negative_positive":
        valid = labels != 0
    pred_binary = predictions[valid] >= 0
    label_binary = labels[valid] >= 0
    return {
        "mae": float(np.mean(np.abs(predictions - labels))),
        "corr": float(np.corrcoef(predictions, labels)[0, 1]),
        "acc7": float(multiclass_acc(clipped_predictions, clipped_labels)),
        "acc2": float(accuracy_score(label_binary, pred_binary)),
        "f1": float(f1_score(label_binary, pred_binary, average="weighted")),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1")

    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; seed: {args.seed}")

    train_loader, dev_loader, test_loader = build_loaders(args.data_dir.resolve(), args.batch_size)
    config = build_model_config(args.bert_model)
    teacher, student = load_models(config, args.teacher_weights.resolve(), device)
    optimizer = AdamW(student.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    best_dev_loss = float("inf")
    with SummaryWriter(str(args.log_dir)) as writer:
        for epoch in range(1, args.epochs + 1):
            train_loss = run_epoch(teacher, student, train_loader, device, args.alpha, optimizer)
            dev_loss = run_epoch(teacher, student, dev_loader, device, args.alpha)
            scheduler.step(dev_loss)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/dev", dev_loss, epoch)
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
            print(f"Epoch {epoch:03d} | train={train_loss:.6f} | dev={dev_loss:.6f}")
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                torch.save(student.state_dict(), args.output)

    state = torch.load(args.output, map_location=device, weights_only=True)
    student.load_state_dict(state)
    predictions, labels = predict(student, test_loader, device)
    metrics = regression_metrics(predictions, labels, args.binary_setting)
    print(f"Best dev loss: {best_dev_loss:.6f}")
    print(" | ".join(f"{name}={value:.6f}" for name, value in metrics.items()))
    print(f"Checkpoint: {args.output.resolve()}")


if __name__ == "__main__":
    main()

