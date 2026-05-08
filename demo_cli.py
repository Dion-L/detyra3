import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sod_model import SODNet


def preprocess(image_path: str, input_size: int):
    image = Image.open(image_path).convert("RGB")
    np_img = np.array(image).astype(np.float32) / 255.0
    resized = cv2.resize(np_img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.tensor(np.transpose(resized, (2, 0, 1)), dtype=torch.float32).unsqueeze(0)
    return np_img, resized, tensor


def overlay_mask(image: np.ndarray, mask: np.ndarray):
    overlay = image.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + mask * 0.6, 0, 1)
    return overlay


def parse_args():
    parser = argparse.ArgumentParser("Run single-image SOD inference without Streamlit")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output_dir", type=str, default="outputs/demo")
    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--depth", type=int, default=4, choices=[3, 4])
    parser.add_argument("--base_channels", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SODNet(base_channels=args.base_channels, depth=args.depth).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    original_image, resized_image, input_tensor = preprocess(args.image, args.input_size)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        start = time.perf_counter()
        pred = model(input_tensor)[0, 0].cpu().numpy()
        elapsed = time.perf_counter() - start

    pred_mask = (pred > args.threshold).astype(np.float32)
    overlay = overlay_mask(resized_image, pred_mask)

    mask_path = os.path.join(args.output_dir, "pred_mask.png")
    overlay_path = os.path.join(args.output_dir, "overlay.png")
    cv2.imwrite(mask_path, (pred_mask * 255).astype(np.uint8))
    cv2.imwrite(overlay_path, (overlay[:, :, ::-1] * 255).astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original_image)
    axes[0].set_title("Input")
    axes[1].imshow(pred_mask, cmap="gray")
    axes[1].set_title("Predicted Mask")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    panel_path = os.path.join(args.output_dir, "demo_panel.png")
    fig.savefig(panel_path, dpi=120)

    print(f"Inference time: {elapsed:.5f} seconds")
    print(f"Saved mask: {mask_path}")
    print(f"Saved overlay: {overlay_path}")
    print(f"Saved panel: {panel_path}")


if __name__ == "__main__":
    main()
