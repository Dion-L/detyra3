import argparse
import os
import random
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data_loader import DataConfig, build_dataloaders, build_dataloaders_from_presplit
from sod_model import SODNet


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def iou_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    pred_bin = (pred > 0.5).float()
    inter = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    return ((inter + eps) / (union + eps)).mean()


def soft_iou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    iou = (inter + eps) / (union + eps)
    return 1.0 - iou.mean()


def combined_loss(pred: torch.Tensor, target: torch.Tensor):
    bce = nn.BCELoss()(pred, target)
    iou_term = soft_iou_loss(pred, target)
    return bce + 0.5 * iou_term, bce.detach(), iou_term.detach()


def save_checkpoint(path, model, optimizer, epoch, best_val_loss):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    torch.save(payload, path)
    print(f"[Checkpoint] Saved to {path} at epoch {epoch}")


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    start_epoch = ckpt["epoch"] + 1
    best_val_loss = ckpt["best_val_loss"]
    print(f"[Checkpoint] Resumed from {path} at epoch {start_epoch}")
    return start_epoch, best_val_loss


def run_epoch(model, loader, device, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_loss = 0.0
    total_bce = 0.0
    total_iou_loss = 0.0
    total_iou_metric = 0.0

    with torch.set_grad_enabled(train_mode):
        for images, masks in tqdm(loader, leave=False):
            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)
            loss, bce, iou_l = combined_loss(preds, masks)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_bce += bce.item()
            total_iou_loss += iou_l.item()
            total_iou_metric += iou_score(preds.detach(), masks).item()

    n = len(loader)
    return {
        "loss": total_loss / n,
        "bce": total_bce / n,
        "iou_loss": total_iou_loss / n,
        "iou_metric": total_iou_metric / n,
    }


def parse_args():
    parser = argparse.ArgumentParser("Train SOD model from scratch")
    parser.add_argument("--images_dir", type=str, default=None)
    parser.add_argument("--masks_dir", type=str, default=None)
    parser.add_argument("--train_images_dir", type=str, default=None)
    parser.add_argument("--train_masks_dir", type=str, default=None)
    parser.add_argument("--test_images_dir", type=str, default=None)
    parser.add_argument("--test_masks_dir", type=str, default=None)
    parser.add_argument("--use_presplit", action="store_true")
    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=4, choices=[3, 4])
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--use_bn", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/last.pt")
    parser.add_argument("--best_path", type=str, default="checkpoints/best.pt")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data_config = DataConfig(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        train_images_dir=args.train_images_dir,
        train_masks_dir=args.train_masks_dir,
        test_images_dir=args.test_images_dir,
        test_masks_dir=args.test_masks_dir,
        input_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_seed=args.seed,
    )
    print(f"Data config: {asdict(data_config)}")

    if args.use_presplit:
        train_loader, val_loader, _ = build_dataloaders_from_presplit(data_config)
    else:
        train_loader, val_loader, _ = build_dataloaders(data_config)
    model = SODNet(
        base_channels=args.base_channels,
        depth=args.depth,
        use_bn=args.use_bn,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume and os.path.exists(args.checkpoint_path):
        start_epoch, best_val_loss = load_checkpoint(args.checkpoint_path, model, optimizer, device)

    no_improve_epochs = 0
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_stats = run_epoch(model, train_loader, device, optimizer=optimizer)
        val_stats = run_epoch(model, val_loader, device, optimizer=None)

        print(
            "Train: loss={loss:.4f}, bce={bce:.4f}, iou_loss={iou_loss:.4f}, iou={iou_metric:.4f}".format(
                **train_stats
            )
        )
        print(
            "Val:   loss={loss:.4f}, bce={bce:.4f}, iou_loss={iou_loss:.4f}, iou={iou_metric:.4f}".format(
                **val_stats
            )
        )

        save_checkpoint(args.checkpoint_path, model, optimizer, epoch, best_val_loss)

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            save_checkpoint(args.best_path, model, optimizer, epoch, best_val_loss)
            print(f"[Best] New best validation loss: {best_val_loss:.4f}")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= args.patience:
                print("[Early Stop] Validation loss did not improve.")
                break


if __name__ == "__main__":
    main()
