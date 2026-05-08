# Salient Object Detection (SOD) From Scratch

This project implements an end-to-end Salient Object Detection pipeline using:

- Python 3.9+
- PyTorch
- NumPy, OpenCV, Matplotlib, scikit-learn, tqdm
- Streamlit (optional demo)

## Project Structure

- `data_loader.py` - dataset preparation, split, preprocessing, augmentation, dataloaders.
- `sod_model.py` - CNN encoder-decoder SOD model from scratch.
- `train.py` - training and validation loops with combined loss and checkpointing.
- `evaluate.py` - test metrics and visualization generation.
- `app.py` - interactive Streamlit demo for single-image inference.
- `demo_cli.py` - terminal demo for single-image inference (no Streamlit).
- `demo_notebook.ipynb` - Jupyter/Colab inference demo (no Streamlit).
- `configs/` - saved split files.
- `checkpoints/` - model checkpoints.
- `outputs/` - evaluation images and metrics.

## 1) Install Dependencies

```bash
pip install -r requirements.txt
```

## 2) Dataset Layout

### Preferred (already pre-split dataset)

```text
data/
  TR-image/
  TR-mask/
  TE-image/
  TE-mask/
```

Use `--use_presplit` to train on `TR-*` and evaluate on `TE-*`.

Prepare dataset folders like:

```text
data/
  images/
    xxx.jpg
    yyy.jpg
  masks/
    xxx.png
    yyy.png
```

Image and mask filenames must match by stem (example: `xxx.jpg` with `xxx.png`).

## 3) Train

```bash
python train.py --images_dir data/images --masks_dir data/masks --epochs 20 --input_size 128 --batch_size 8
```

### Train with pre-split folders (recommended for TR/TE datasets)

```bash
python train.py --use_presplit --train_images_dir data/TR-image --train_masks_dir data/TR-mask --test_images_dir data/TE-image --test_masks_dir data/TE-mask --epochs 20 --input_size 128 --batch_size 8
```

### Resume training from last checkpoint

```bash
python train.py --images_dir data/images --masks_dir data/masks --resume
```

With pre-split:

```bash
python train.py --use_presplit --train_images_dir data/TR-image --train_masks_dir data/TR-mask --test_images_dir data/TE-image --test_masks_dir data/TE-mask --resume
```

## 4) Evaluate

```bash
python evaluate.py --images_dir data/images --masks_dir data/masks --checkpoint checkpoints/best.pt --output_dir outputs/eval
```

With pre-split:

```bash
python evaluate.py --use_presplit --train_images_dir data/TR-image --train_masks_dir data/TR-mask --test_images_dir data/TE-image --test_masks_dir data/TE-mask --checkpoint checkpoints/best.pt --output_dir outputs/eval
```

This prints and saves:
- IoU
- Precision
- Recall
- F1 Score
- MAE (optional metric included)
- Inference time per image

## 5) Demo Options

### Option A - Streamlit (interactive app)

```bash
streamlit run app.py
```

### Option B - Terminal/Jupyter friendly (no Streamlit)

```bash
python demo_cli.py --image data/images/sample.jpg --checkpoint checkpoints/best.pt --input_size 128
```

This command saves:
- predicted mask image
- overlay image
- combined panel image
- prints inference time

### Option C - Notebook / Colab (no Streamlit)

- Open `demo_notebook.ipynb`.
- Set `checkpoint_path` and `image_path`.
- Run all cells.

All demo options display:
- Input image
- Predicted saliency mask
- Overlayed visualization
- Inference time per image

## Experiments to Run

Use baseline first, then compare at least two improvements:

1. Baseline:
   - `--depth 4 --base_channels 32`
2. Improvement A (BatchNorm + Dropout):
   - `--use_bn --dropout 0.1`
3. Improvement B (deeper/wider model):
   - `--base_channels 64` or tuned learning rate.

Record each run's metrics in a comparison table for your report.
