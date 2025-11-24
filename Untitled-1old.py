# -*- coding: utf-8 -*-
"""
Optimized Cellpose segmentation for 3D Phalloidin-stained Botryllus embryo
Runs slice-by-slice on GPU with progress bar and fixed diameter
"""

from cellpose import models
from tqdm import tqdm
import numpy as np
import tifffile as tf
from skimage.exposure import rescale_intensity
import torch

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU mode")

# Load data
data = tf.imread('PJ44_phalloidin.tif')
print("Data shape:", data.shape)

# Clip chorion saturation
data = np.clip(data, 0, np.percentile(data, 99.8))
data = rescale_intensity(data, out_range=(0, 1))

# Initialize model
model = models.CellposeModel(model_type='cyto', gpu=True)

# ---- FIXED DIAMETER ----
mean_diameter = 30      # ← Works for Botryllus phalloidin 40x
print("Using manual diameter:", mean_diameter)

# Segment
masks_all = []
for i in tqdm(range(data.shape[0]), desc="Segmenting slices", unit="slice"):
    mask_i, flows, styles = model.eval(
        data[i],
        diameter=mean_diameter,
        channels=[0, 0],
        flow_threshold=1.5,
        cellprob_threshold=0.2,
        resample=True,
        normalize=True,
    )
    masks_all.append(mask_i.astype(np.uint16))

masks_all = np.stack(masks_all)
tf.imwrite('PJ44_phalloidin_1.tif', masks_all)

print("✅ Segmentation complete!")
