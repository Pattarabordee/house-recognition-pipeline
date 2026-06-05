from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import timm


ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "train.csv"
AUX_CSV = ROOT / "train" / "train" / ".csv"
TRAIN_DIR = ROOT / "train" / "train"
TEST_DIR = ROOT / "test" / "test"
SAMPLE_SUBMISSION = ROOT / "sample_submission.csv"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "house_cuda_run"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class ModelConfig:
    timm_name: str
    image_size: int
    batch_size: int
    lr: float
    weight_decay: float = 1e-4
    dropout: float = 0.2


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "tf_efficientnetv2_s": ModelConfig(
        timm_name="tf_efficientnetv2_s.in21k_ft_in1k",
        image_size=384,
        batch_size=8,
        lr=2e-4,
    ),
    "convnext_tiny": ModelConfig(
        timm_name="convnext_tiny.fb_in22k_ft_in1k",
        image_size=384,
        batch_size=8,
        lr=1e-4,
        weight_decay=5e-5,
        dropout=0.25,
    ),
    "efficientnet_b3": ModelConfig(
        timm_name="efficientnet_b3.ra2_in1k",
        image_size=320,
        batch_size=16,
        lr=2e-4,
    ),
    "smoke_efficientnet_b0": ModelConfig(
        timm_name="efficientnet_b0",
        image_size=224,
        batch_size=8,
        lr=5e-4,
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def read_train_frame() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    if list(df.columns) != ["image_name", "class"]:
        raise ValueError(f"{TRAIN_CSV} must have columns image_name,class")
    df = df.copy()
    df["binary_label"] = df["class"].astype(int)
    if sorted(df["binary_label"].unique().tolist()) != [0, 1]:
        raise ValueError("train.csv must be binary labels only: 0/1")

    aux = pd.read_csv(AUX_CSV)
    if list(aux.columns) != ["image_name", "class"]:
        raise ValueError(f"{AUX_CSV} must have columns image_name,class")
    aux_map = aux.set_index("image_name")["class"].astype(int)
    if set(aux_map.index) != set(df["image_name"]):
        raise ValueError("Auxiliary label file does not match train.csv image names")

    df["aux_label"] = df["image_name"].map(aux_map).astype(int)
    mapped_binary = (df["aux_label"] > 0).astype(int)
    if not np.array_equal(mapped_binary.to_numpy(), df["binary_label"].to_numpy()):
        raise ValueError("Auxiliary labels do not collapse to train.csv binary labels")

    df["path"] = df["image_name"].map(lambda name: str(TRAIN_DIR / name))
    missing = [path for path in df["path"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing train images: {missing[:5]}")
    return df.reset_index(drop=True)


def read_test_frame() -> pd.DataFrame:
    sub = pd.read_csv(SAMPLE_SUBMISSION)
    if list(sub.columns) != ["id", "answer"]:
        raise ValueError("sample_submission.csv must have columns id,answer")
    df = sub[["id"]].copy()
    df["path"] = df["id"].map(lambda image_id: str(TEST_DIR / f"{image_id}.jpg"))
    missing = [path for path in df["path"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing test images: {missing[:5]}")
    return df.reset_index(drop=True)


class HouseDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform, is_test: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        image = self.transform(image)
        if self.is_test:
            return image, torch.tensor(index, dtype=torch.long)
        binary = torch.tensor(float(row["binary_label"]), dtype=torch.float32)
        aux = torch.tensor(int(row["aux_label"]), dtype=torch.long)
        return image, binary, aux, torch.tensor(index, dtype=torch.long)


def build_train_transform(image_size: int):
    resize = int(round(image_size * 1.15))
    return transforms.Compose(
        [
            transforms.Resize(resize, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.72, 1.0),
                ratio=(0.9, 1.1),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.08, hue=0.02)],
                p=0.75,
            ),
            transforms.RandomRotation(degrees=7, interpolation=InterpolationMode.BILINEAR, fill=0),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int, crop: bool = False, hflip: bool = False):
    ops = []
    if crop:
        ops.extend(
            [
                transforms.Resize(int(round(image_size * 1.15)), interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
            ]
        )
    else:
        ops.append(transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC))
    if hflip:
        ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def build_tta_transforms(image_size: int):
    return [
        build_eval_transform(image_size, crop=False, hflip=False),
        build_eval_transform(image_size, crop=False, hflip=True),
        build_eval_transform(image_size, crop=True, hflip=False),
        build_eval_transform(image_size, crop=True, hflip=True),
    ]


class HouseModel(nn.Module):
    def __init__(self, backbone_name: str, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        features = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.binary_head = nn.Linear(features, 1)
        self.aux_head = nn.Linear(features, 6)

    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)
        return {
            "binary": self.binary_head(features).squeeze(1),
            "aux": self.aux_head(features),
        }


def set_backbone_trainable(model: HouseModel, trainable: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = trainable


def make_loader(
    frame: pd.DataFrame,
    transform,
    batch_size: int,
    workers: int,
    is_test: bool = False,
    shuffle: bool = False,
    device: torch.device | None = None,
) -> DataLoader:
    dataset = HouseDataset(frame, transform=transform, is_test=is_test)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(device is not None and device.type == "cuda"),
        persistent_workers=workers > 0,
    )


def autocast_context(device: torch.device, amp: bool):
    if device.type == "cuda" and amp:
        return torch.amp.autocast("cuda")
    return nullcontext()


def smoothed_binary_target(target: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing <= 0:
        return target
    return target * (1.0 - smoothing) + 0.5 * smoothing


def compute_loss(outputs, binary, aux, label_smoothing: float, aux_weight: float) -> torch.Tensor:
    binary_target = smoothed_binary_target(binary, label_smoothing)
    binary_loss = F.binary_cross_entropy_with_logits(outputs["binary"], binary_target)
    aux_loss = F.cross_entropy(outputs["aux"], aux, label_smoothing=label_smoothing)
    return binary_loss + aux_weight * aux_loss


def train_one_epoch(
    model: HouseModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    amp: bool,
    label_smoothing: float,
    aux_weight: float,
    grad_clip: float,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, binary, aux, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        binary = binary.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp):
            outputs = model(images)
            loss = compute_loss(outputs, binary, aux, label_smoothing, aux_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        probs = torch.sigmoid(outputs["binary"].detach())
        preds = (probs >= 0.5).float()
        total_correct += (preds == binary).sum().item()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return {"loss": total_loss / total, "acc": total_correct / total}


@torch.no_grad()
def evaluate_epoch(
    model: HouseModel,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    label_smoothing: float,
    aux_weight: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, binary, aux, _ in tqdm(loader, desc="valid", leave=False):
        images = images.to(device, non_blocking=True)
        binary = binary.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        with autocast_context(device, amp):
            outputs = model(images)
            loss = compute_loss(outputs, binary, aux, label_smoothing, aux_weight)
        probs = torch.sigmoid(outputs["binary"])
        preds = (probs >= 0.5).float()
        total_correct += (preds == binary).sum().item()
        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return {"loss": total_loss / total, "acc": total_correct / total}


@torch.no_grad()
def predict_frame(
    model: HouseModel,
    frame: pd.DataFrame,
    image_size: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    amp: bool,
    is_test: bool,
    use_tta: bool,
) -> np.ndarray:
    model.eval()
    transforms_to_run = build_tta_transforms(image_size) if use_tta else [build_eval_transform(image_size)]
    probs_sum = np.zeros(len(frame), dtype=np.float64)
    for transform_index, transform in enumerate(transforms_to_run, start=1):
        loader = make_loader(
            frame,
            transform=transform,
            batch_size=batch_size,
            workers=workers,
            is_test=is_test,
            shuffle=False,
            device=device,
        )
        local_probs = np.zeros(len(frame), dtype=np.float64)
        desc = f"predict tta {transform_index}/{len(transforms_to_run)}"
        for batch in tqdm(loader, desc=desc, leave=False):
            if is_test:
                images, indices = batch
            else:
                images, _, _, indices = batch
            images = images.to(device, non_blocking=True)
            with autocast_context(device, amp):
                outputs = model(images)
            probs = torch.sigmoid(outputs["binary"]).detach().cpu().numpy()
            local_probs[indices.numpy()] = probs
        probs_sum += local_probs
    return probs_sum / len(transforms_to_run)


def tune_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(probs)
    if valid.sum() == 0:
        raise ValueError("No valid OOF probabilities available for threshold tuning")
    thresholds = np.linspace(0.01, 0.99, 981)
    labels = labels[valid].astype(int)
    probs = probs[valid]
    scores = np.array([accuracy_score(labels, (probs >= threshold).astype(int)) for threshold in thresholds])
    best_score = float(scores.max())
    best_thresholds = thresholds[np.where(scores == best_score)[0]]
    threshold = float(best_thresholds[np.argmin(np.abs(best_thresholds - 0.5))])
    return threshold, best_score


def write_submission(test_probs: np.ndarray, threshold: float, output_path: Path) -> None:
    sample = pd.read_csv(SAMPLE_SUBMISSION)
    if len(sample) != len(test_probs):
        raise ValueError("test_probs length does not match sample_submission.csv")
    answers = (test_probs >= threshold).astype(int)
    if set(np.unique(answers).tolist()) - {0, 1}:
        raise ValueError("Submission answers must be binary")
    sample["answer"] = answers
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_completed_fold(model_dir: Path, fold: int):
    fold_dir = model_dir / f"fold_{fold}"
    val_path = fold_dir / "val_probs.npy"
    test_path = fold_dir / "test_probs.npy"
    metrics_path = fold_dir / "metrics.json"
    if not (val_path.is_file() and test_path.is_file() and metrics_path.is_file()):
        return None
    metrics = load_json(metrics_path)
    best = metrics.get("best", {})
    best_acc = best.get("acc")
    if best_acc is None:
        print(f"Reusing completed fold {fold}")
    else:
        print(f"Reusing completed fold {fold}: best_val_acc={best_acc:.4f}")
    return np.load(val_path), np.load(test_path), metrics


def train_fold(
    args,
    model_key: str,
    config: ModelConfig,
    fold: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    model_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict]:
    fold_dir = model_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_df = train_frame.iloc[train_idx].reset_index(drop=True)
    val_df = train_frame.iloc[val_idx].reset_index(drop=True)
    train_loader = make_loader(
        train_df,
        transform=build_train_transform(config.image_size),
        batch_size=args.batch_size or config.batch_size,
        workers=args.workers,
        shuffle=True,
        device=device,
    )
    val_loader = make_loader(
        val_df,
        transform=build_eval_transform(config.image_size),
        batch_size=args.batch_size or config.batch_size,
        workers=args.workers,
        shuffle=False,
        device=device,
    )

    model = HouseModel(config.timm_name, pretrained=not args.no_pretrained, dropout=config.dropout).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best = {"acc": -1.0, "loss": math.inf, "epoch": -1, "phase": ""}
    checkpoint_path = fold_dir / "best.pt"
    history = []

    phases = []
    if args.warmup_epochs > 0:
        phases.append(("warmup", args.warmup_epochs, False, config.lr * 3.0))
    phases.append(("finetune", args.epochs, True, config.lr))

    for phase_name, phase_epochs, backbone_trainable, lr in phases:
        set_backbone_trainable(model, backbone_trainable)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=lr,
            weight_decay=config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, phase_epochs))
        bad_epochs = 0
        for epoch in range(1, phase_epochs + 1):
            train_metrics = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scaler,
                device,
                args.amp,
                args.label_smoothing,
                args.aux_weight,
                args.grad_clip,
            )
            val_metrics = evaluate_epoch(
                model,
                val_loader,
                device,
                args.amp,
                args.label_smoothing,
                args.aux_weight,
            )
            scheduler.step()
            row = {
                "phase": phase_name,
                "epoch": epoch,
                "lr": scheduler.get_last_lr()[0],
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["acc"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
            }
            history.append(row)
            print(
                f"{model_key} fold {fold} {phase_name} epoch {epoch}: "
                f"train_acc={train_metrics['acc']:.4f} val_acc={val_metrics['acc']:.4f} "
                f"val_loss={val_metrics['loss']:.4f}"
            )
            improved = (
                val_metrics["acc"] > best["acc"]
                or (val_metrics["acc"] == best["acc"] and val_metrics["loss"] < best["loss"])
            )
            if improved:
                best = {
                    "acc": val_metrics["acc"],
                    "loss": val_metrics["loss"],
                    "epoch": epoch,
                    "phase": phase_name,
                }
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_key": model_key,
                        "config": asdict(config),
                        "best": best,
                    },
                    checkpoint_path,
                )
                bad_epochs = 0
            else:
                bad_epochs += 1
                if phase_name == "finetune" and bad_epochs >= args.patience:
                    print(f"{model_key} fold {fold}: early stopping after {bad_epochs} stale epochs")
                    break

    checkpoint = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["state_dict"])
    val_probs = predict_frame(
        model,
        val_df,
        config.image_size,
        args.batch_size or config.batch_size,
        args.workers,
        device,
        args.amp,
        is_test=False,
        use_tta=args.tta,
    )
    test_probs = predict_frame(
        model,
        test_frame,
        config.image_size,
        args.batch_size or config.batch_size,
        args.workers,
        device,
        args.amp,
        is_test=True,
        use_tta=args.tta,
    )
    np.save(fold_dir / "val_probs.npy", val_probs)
    np.save(fold_dir / "test_probs.npy", test_probs)
    save_json(
        fold_dir / "metrics.json",
        {
            "best": best,
            "history": history,
            "val_indices": val_idx.tolist(),
        },
    )
    return val_probs, test_probs, {"best": best, "history": history}


def run_train(args) -> None:
    set_seed(args.seed)
    device = get_device(require_cuda=args.require_cuda)
    train_frame = read_train_frame()
    test_frame = read_test_frame()
    labels = train_frame["binary_label"].to_numpy().astype(int)
    model_keys = list(MODEL_CONFIGS.keys())[:3] if args.model_key == "all" else [args.model_key]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_key in model_keys:
        config = MODEL_CONFIGS[model_key]
        model_dir = out_dir / model_key
        model_dir.mkdir(parents=True, exist_ok=True)
        save_json(model_dir / "config.json", {"model_key": model_key, "config": asdict(config), "args": vars(args)})

        oof_probs = np.full(len(train_frame), np.nan, dtype=np.float64)
        test_fold_probs = []
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = list(skf.split(np.zeros(len(labels)), labels))
        if args.max_folds is not None:
            splits = splits[: args.max_folds]
        for fold, (train_idx, val_idx) in enumerate(splits):
            if args.only_fold is not None and fold != args.only_fold:
                continue
            completed = load_completed_fold(model_dir, fold) if args.resume else None
            if completed is None:
                val_probs, test_probs, _ = train_fold(
                    args,
                    model_key,
                    config,
                    fold,
                    train_idx,
                    val_idx,
                    train_frame,
                    test_frame,
                    model_dir,
                    device,
                )
            else:
                val_probs, test_probs, _ = completed
            oof_probs[val_idx] = val_probs
            test_fold_probs.append(test_probs)
            np.save(model_dir / "oof_probs_partial.npy", oof_probs)
            np.save(model_dir / "test_probs_partial.npy", np.mean(test_fold_probs, axis=0))

        if not test_fold_probs:
            raise RuntimeError(f"No folds were trained for {model_key}")
        test_probs = np.mean(test_fold_probs, axis=0)
        threshold, oof_acc = tune_threshold(oof_probs, labels)
        preds = (oof_probs[np.isfinite(oof_probs)] >= threshold).astype(int)
        oof_labels = labels[np.isfinite(oof_probs)]
        report = classification_report(oof_labels, preds, output_dict=True, zero_division=0)
        matrix = confusion_matrix(oof_labels, preds).tolist()
        np.save(model_dir / "oof_probs.npy", oof_probs)
        np.save(model_dir / "test_probs.npy", test_probs)
        write_submission(test_probs, threshold, model_dir / f"submission_{model_key}.csv")
        save_json(
            model_dir / "summary.json",
            {
                "threshold": threshold,
                "oof_accuracy": oof_acc,
                "classification_report": report,
                "confusion_matrix": matrix,
                "trained_folds": len(test_fold_probs),
                "submission": str(model_dir / f"submission_{model_key}.csv"),
            },
        )
        print(f"{model_key}: OOF acc={oof_acc:.5f}, threshold={threshold:.3f}")


def run_ensemble(args) -> None:
    run_dir = Path(args.run_dir)
    labels = read_train_frame()["binary_label"].to_numpy().astype(int)
    keys = args.model_keys.split(",")
    oofs = []
    tests = []
    for key in keys:
        model_dir = run_dir / key
        oof_path = model_dir / "oof_probs.npy"
        test_path = model_dir / "test_probs.npy"
        if not oof_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(f"Missing {key} predictions under {model_dir}")
        oofs.append(np.load(oof_path))
        tests.append(np.load(test_path))
    ens_oof = np.mean(oofs, axis=0)
    ens_test = np.mean(tests, axis=0)
    threshold, oof_acc = tune_threshold(ens_oof, labels)
    name = "ensemble_" + "_".join(keys)
    out_dir = run_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "oof_probs.npy", ens_oof)
    np.save(out_dir / "test_probs.npy", ens_test)
    write_submission(ens_test, threshold, out_dir / f"submission_{name}.csv")
    save_json(
        out_dir / "summary.json",
        {
            "model_keys": keys,
            "threshold": threshold,
            "oof_accuracy": oof_acc,
            "submission": str(out_dir / f"submission_{name}.csv"),
        },
    )
    print(f"{name}: OOF acc={oof_acc:.5f}, threshold={threshold:.3f}")


def run_make_submission(args) -> None:
    probs = np.load(args.test_probs)
    write_submission(probs, args.threshold, Path(args.output))
    print(f"Wrote {args.output}")


def get_device(require_cuda: bool = False) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_cuda:
        raise RuntimeError("CUDA is required but torch.cuda.is_available() is False")
    return torch.device("cpu")


def run_env_check(args) -> None:
    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__}")
    print(f"torchvision={__import__('torchvision').__version__}")
    print(f"timm={timm.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
        print(f"cuda_runtime={torch.version.cuda}")
        conv = nn.Conv2d(3, 8, kernel_size=3).cuda()
        x = torch.randn(4, 3, 64, 64, device="cuda")
        with torch.amp.autocast("cuda"):
            y = conv(x)
        print(f"amp_smoke_shape={tuple(y.shape)}")
    elif args.require_cuda:
        raise RuntimeError("CUDA check failed")


def run_validate_data(_: argparse.Namespace) -> None:
    train = read_train_frame()
    test = read_test_frame()
    print(f"train_rows={len(train)}")
    print(train["binary_label"].value_counts().sort_index().to_dict())
    print(f"aux_counts={train['aux_label'].value_counts().sort_index().to_dict()}")
    print(f"test_rows={len(test)}")
    if len(train) != 2953:
        raise ValueError(f"Expected 2953 train rows, found {len(train)}")
    if len(test) != 1550:
        raise ValueError(f"Expected 1550 test rows, found {len(test)}")
    sample_ids = pd.read_csv(SAMPLE_SUBMISSION)["id"].tolist()
    test_ids = test["id"].tolist()
    if sample_ids != test_ids:
        raise ValueError("Test frame does not preserve sample_submission.csv id order")
    print("data_validation=ok")


def run_smoke_overfit(args) -> None:
    set_seed(args.seed)
    device = get_device(require_cuda=args.require_cuda)
    frame = read_train_frame()
    subset = pd.concat(
        [
            frame[frame["binary_label"] == 0].sample(args.samples_per_class, random_state=args.seed),
            frame[frame["binary_label"] == 1].sample(args.samples_per_class, random_state=args.seed),
        ],
        ignore_index=True,
    )
    config = MODEL_CONFIGS["smoke_efficientnet_b0"]
    loader = make_loader(
        subset,
        transform=build_eval_transform(config.image_size),
        batch_size=config.batch_size,
        workers=args.workers,
        shuffle=True,
        device=device,
    )
    model = HouseModel(config.timm_name, pretrained=not args.no_pretrained, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(
            model,
            loader,
            optimizer,
            scaler,
            device,
            args.amp,
            label_smoothing=0.0,
            aux_weight=0.0,
            grad_clip=args.grad_clip,
        )
        print(f"smoke epoch {epoch}: train_acc={metrics['acc']:.4f} loss={metrics['loss']:.4f}")
    final = evaluate_epoch(model, loader, device, args.amp, label_smoothing=0.0, aux_weight=0.0)
    if final["acc"] < args.min_acc:
        raise RuntimeError(f"Smoke overfit failed: acc={final['acc']:.4f} < {args.min_acc}")
    print(f"smoke_overfit=ok acc={final['acc']:.4f}")


def add_common_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-cuda", action="store_true", default=False)
    parser.add_argument("--no-pretrained", action="store_true", default=False)
    parser.add_argument("--grad-clip", type=float, default=1.0)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="House Recognition binary classification pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    env_check = sub.add_parser("env-check")
    env_check.add_argument("--require-cuda", action="store_true")

    sub.add_parser("validate-data")

    smoke = sub.add_parser("smoke-overfit")
    add_common_train_args(smoke)
    smoke.add_argument("--epochs", type=int, default=8)
    smoke.add_argument("--samples-per-class", type=int, default=16)
    smoke.add_argument("--min-acc", type=float, default=0.85)

    train = sub.add_parser("train")
    add_common_train_args(train)
    train.add_argument("--model-key", choices=["all", *MODEL_CONFIGS.keys()], default="all")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--max-folds", type=int, default=None)
    train.add_argument("--only-fold", type=int, default=None)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--warmup-epochs", type=int, default=1)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--label-smoothing", type=float, default=0.03)
    train.add_argument("--aux-weight", type=float, default=0.2)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    ensemble = sub.add_parser("ensemble")
    ensemble.add_argument("--run-dir", default=str(DEFAULT_OUTPUT_DIR))
    ensemble.add_argument(
        "--model-keys",
        default="tf_efficientnetv2_s,convnext_tiny,efficientnet_b3",
        help="Comma-separated trained model keys to average",
    )

    make_submission = sub.add_parser("make-submission")
    make_submission.add_argument("--test-probs", required=True)
    make_submission.add_argument("--threshold", type=float, required=True)
    make_submission.add_argument("--output", default="submission.csv")

    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    start = time.time()
    if args.command == "env-check":
        run_env_check(args)
    elif args.command == "validate-data":
        run_validate_data(args)
    elif args.command == "smoke-overfit":
        run_smoke_overfit(args)
    elif args.command == "train":
        run_train(args)
    elif args.command == "ensemble":
        run_ensemble(args)
    elif args.command == "make-submission":
        run_make_submission(args)
    else:
        raise ValueError(args.command)
    print(f"elapsed_sec={time.time() - start:.1f}")


if __name__ == "__main__":
    main()
