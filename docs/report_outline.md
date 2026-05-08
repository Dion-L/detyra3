# SOD Project Report Outline (6-10 pages)

## 1. Introduction
- Problem definition and motivation for salient object detection.
- Difference between SOD and generic object detection.

## 2. Dataset and Preprocessing
- Dataset choice and reasoning.
- Train/validation/test split.
- Resize, normalization, augmentations.

## 3. Model Architecture
- Custom encoder-decoder CNN design.
- Output saliency map and sigmoid activation.

## 4. Training Setup
- Combined loss: BCE + 0.5 * (1 - IoU).
- Optimizer, learning rate, epochs, early stopping.
- Checkpoint/resume mechanism.

## 5. Evaluation and Results
- Metrics: IoU, Precision, Recall, F1, MAE.
- Quantitative baseline results.
- Qualitative visual results (input, GT, prediction, overlay).

## 6. Experiments and Improvements
- Improvement A and B settings.
- Baseline vs improved comparison table.
- Discussion of gains/trade-offs.

## 7. Challenges and Lessons Learned
- Data quality, overfitting/underfitting observations.
- Debugging process and key insights.

## 8. Conclusion and Future Work
- Final summary and potential extensions.
