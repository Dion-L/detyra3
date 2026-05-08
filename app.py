import io
import time

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from sod_model import SODNet


@st.cache_resource
def load_model(checkpoint_path: str, input_size: int, depth: int, base_channels: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SODNet(base_channels=base_channels, depth=depth).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device, input_size


def preprocess(image: Image.Image, input_size: int):
    image = image.convert("RGB")
    np_img = np.array(image).astype(np.float32) / 255.0
    resized = cv2.resize(np_img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.tensor(np.transpose(resized, (2, 0, 1)), dtype=torch.float32).unsqueeze(0)
    return np_img, resized, tensor


def overlay_mask(image: np.ndarray, mask: np.ndarray):
    overlay = image.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + mask * 0.6, 0, 1)
    return overlay


def main():
    st.title("Salient Object Detection Demo")
    st.write("Upload an image to generate saliency mask, overlay, and inference time.")

    checkpoint_path = st.sidebar.text_input("Checkpoint Path", "checkpoints/best.pt")
    input_size = st.sidebar.selectbox("Input Size", [128, 224], index=0)
    depth = st.sidebar.selectbox("Depth", [3, 4], index=1)
    base_channels = st.sidebar.selectbox("Base Channels", [16, 32, 64], index=1)
    threshold = st.sidebar.slider("Mask Threshold", 0.1, 0.9, 0.5, 0.05)

    if checkpoint_path:
        try:
            model, device, input_size = load_model(checkpoint_path, input_size, depth, base_channels)
        except Exception as exc:
            st.error(f"Failed to load model: {exc}")
            return

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if not uploaded:
        return

    image = Image.open(io.BytesIO(uploaded.read()))
    original_image, resized_image, input_tensor = preprocess(image, input_size)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        start = time.perf_counter()
        pred = model(input_tensor)[0, 0].cpu().numpy()
        elapsed = time.perf_counter() - start

    pred_mask = (pred > threshold).astype(np.float32)
    overlay = overlay_mask(resized_image, pred_mask)

    col1, col2 = st.columns(2)
    with col1:
        st.image(original_image, caption="Input Image", use_container_width=True)
        st.image(pred_mask, caption="Predicted Saliency Mask", use_container_width=True, clamp=True)
    with col2:
        st.image(overlay, caption="Overlayed Visualization", use_container_width=True)
        st.write(f"Inference time: `{elapsed:.5f}` seconds")


if __name__ == "__main__":
    main()
