# -*- coding: utf-8 -*-
"""
Cellpose segmentation for 3D Phalloidin-stained Botryllus embryo (4-cell stage)
Simple, GPU-based, and avoids diameter estimation errors.
"""

from cellpose import models
import tifffile as tf
import numpy as np
from skimage.exposure import rescale_intensity
from tqdm import tqdm
import torch

# --- GPU check ---
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Using:", torch.cuda.get_device_name(0))

# --- Load and normalize data ---
data = tf.imread('PJ44_Phalloidin.tif')
print("Data shape:", data.shape)

# Reduce saturation effects from the chorion
data = np.clip(data, 0, np.percentile(data, 99.5))
data = rescale_intensity(data, out_range=(0, 1))

# --- Initialize model ---
model = models.CellposeModel(model_type='cyto', gpu=True)

# --- Known diameter (approximate for 4-cell embryo) ---
mean_diameter = 25  # in pixels; adjust if needed (50–80 typical for 40×)

# --- Segment slice by slice ---
masks_all = []
for i in tqdm(range(data.shape[0]), desc="Segmenting slices", unit="z"):
    mask, _, _ = model.eval(
        data[i],
        diameter=mean_diameter,
        channels=[0, 0],       # single-channel input
        flow_threshold=10,    # increase for stricter boundary detection
        cellprob_threshold=0.3,
        normalize=False,
        resample=True,
    )
    masks_all.append(mask.astype(np.uint16))

masks_all = np.stack(masks_all)

# --- Save result ---
tf.imwrite('PJ44_Phalloidin_mask_2D.tif', masks_all)
print("✅ Done! Saved as PJ44_Phalloidin_mask_2D.tif")

