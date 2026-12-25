# Lung Segmentation in Chest X-rays

A residual U-Net, written from scratch in PyTorch, that outlines the lungs in a chest X-ray. Finding the lung area is a common first step before screening for disease.

## How it works

1. **Data:** 704 chest X-rays with matching lung masks, resized to 512 × 512 and normalized with Albumentations.
2. **Model:** an encoder-decoder with residual blocks, skip connections and transposed convolutions for upsampling.
3. **Loss:** binary cross-entropy + Dice + Jaccard, so the model learns both per-pixel accuracy and overall shape.
4. **Training:** Adam at a learning rate of 1e-4, a scheduler that lowers it when progress stalls, and 20 epochs.

## Results

Scores on the **training images** after 20 epochs:

| Metric | Score |
|---|---|
| Dice | 0.96 |
| IoU | 0.93 |
| Pixel accuracy | 0.98 |

> **Note:** the notebook's `valid_dl` loader reads the training set by mistake, so its "val" scores are not from unseen images. The 15% validation split already exists as `valid_ds`. The next step is to load that split and train again.

## Run it

```bash
pip install torch torchvision albumentations numpy pillow matplotlib tqdm jupyter
jupyter notebook LungCancer.ipynb
```

Put the images in `Lung Segmentation/CXR_png` and the masks in `Lung Segmentation/masks`. A GPU is recommended.

*A learning project. Not for medical use.*
