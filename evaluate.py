import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_loader import DataConfig, build_dataloaders, build_dataloaders_from_presplit
from sod_model import SODNet


def compute_metrics(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-7):
    tp = np.sum((pred_bin == 1) & (target_bin == 1))
    fp = np.sum((pred_bin == 1) & (target_bin == 0))
    fn = np.sum((pred_bin == 0) & (target_bin == 1))
    tn = np.sum((pred_bin == 0) & (target_bin == 0))

    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * precision * recall + eps) / (precision + recall + eps)
    mae = np.mean(np.abs(pred_bin.astype(np.float32) - target_bin.astype(np.float32)))
    _ = tn
    return iou, precision, recall, f1, mae


def visualize_sample(image, gt_mask, pred_mask, output_path):
    overlay = image.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + pred_mask * 0.6, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_mask, cmap="gray")
    axes[2].set_title("Predicted")
    axes[3].imshow(overlay)
    axes[3].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser("Evaluate SOD model")
    parser.add_argument("--images_dir", type=str, default=None)
    parser.add_argument("--masks_dir", type=str, default=None)
    parser.add_argument("--train_images_dir", type=str, default=None)
    parser.add_argument("--train_masks_dir", type=str, default=None)
    parser.add_argument("--test_images_dir", type=str, default=None)
    parser.add_argument("--test_masks_dir", type=str, default=None)
    parser.add_argument("--use_presplit", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    parser.add_argument("--depth", type=int, default=4, choices=[3, 4])
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--use_bn", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SODNet(
        base_channels=args.base_channels,
        depth=args.depth,
        use_bn=args.use_bn,
        dropout=args.dropout,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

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
    )
    if args.use_presplit:
        _, _, test_loader = build_dataloaders_from_presplit(data_config)
    else:
        _, _, test_loader = build_dataloaders(data_config)

    all_iou, all_p, all_r, all_f1, all_mae, all_time = [], [], [], [], [], []

    with torch.no_grad():
        vis_counter = 0
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            start = time.perf_counter()
            preds = model(images)
            batch_time = time.perf_counter() - start
            per_image_time = batch_time / images.shape[0]

            pred_np = preds.cpu().numpy()
            mask_np = masks.cpu().numpy()
            img_np = images.cpu().numpy()

            for i in range(pred_np.shape[0]):
                pred_mask = (pred_np[i, 0] > args.threshold).astype(np.uint8)
                gt_mask = (mask_np[i, 0] > 0.5).astype(np.uint8)
                image = np.transpose(img_np[i], (1, 2, 0))

                iou, p, r, f1, mae = compute_metrics(pred_mask, gt_mask)
                all_iou.append(iou)
                all_p.append(p)
                all_r.append(r)
                all_f1.append(f1)
                all_mae.append(mae)
                all_time.append(per_image_time)

                if vis_counter < 20:
                    out_path = os.path.join(args.output_dir, f"sample_{vis_counter:03d}.png")
                    visualize_sample(image, gt_mask, pred_mask, out_path)
                    vis_counter += 1

    print("\nTest Results")
    print(f"IoU:       {np.mean(all_iou):.4f}")
    print(f"Precision: {np.mean(all_p):.4f}")
    print(f"Recall:    {np.mean(all_r):.4f}")
    print(f"F1 Score:  {np.mean(all_f1):.4f}")
    print(f"MAE:       {np.mean(all_mae):.4f}")
    print(f"Inference Time / image (s): {np.mean(all_time):.5f}")

    metrics_txt = os.path.join(args.output_dir, "metrics.txt")
    with open(metrics_txt, "w", encoding="utf-8") as f:
        f.write(f"IoU: {np.mean(all_iou):.4f}\n")
        f.write(f"Precision: {np.mean(all_p):.4f}\n")
        f.write(f"Recall: {np.mean(all_r):.4f}\n")
        f.write(f"F1: {np.mean(all_f1):.4f}\n")
        f.write(f"MAE: {np.mean(all_mae):.4f}\n")
        f.write(f"Inference Time / image (s): {np.mean(all_time):.5f}\n")
    print(f"Saved metrics to {metrics_txt}")


if __name__ == "__main__":
    main()
