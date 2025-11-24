# -*- coding: utf-8 -*-
"""
Optimized Cellpose segmentation for 3D Phalloidin-stained Botryllus embryo
Runs slice-by-slice on GPU with progress bar and adaptive diameter
"""

from cellpose import models,metrics
from tqdm import tqdm
import numpy as np
import tifffile as tf
from skimage.measure import regionprops
from skimage.exposure import rescale_intensity
import torch

# GPU check
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU mode")

# Load data
data = tf.imread('PJ44_Phalloidin.tif')
print("Data shape:", data.shape)

# Normalize & clip saturated pixels (reduces chorion dominance)
data = np.clip(data, 0, np.percentile(data, 99.8))
data = rescale_intensity(data, out_range=(0, 1))

# Initialize Cellpose model
model = models.CellposeModel(model_type='cyto', gpu=True)

# Estimate diameter from a middle slice (optional)
mask_sample, flows, styles = model.eval(data[data.shape[0] // 2], diameter=None)
props = regionprops(mask_sample)
diameters = [p.equivalent_diameter for p in props]
mean_diameter = np.mean(diameters)
print("Estimated mean cell diameter:", mean_diameter)


masks = tf.imread('PJ44_Phalloidin.tif')
def merge_masks_3D(masks, overlap_thresh=0.5, min_size=200):
    """
    Merge 2D slice-by-slice masks into a 3D mask.
    Skips tiny regions (< min_size pixels per slice).

    Args:
        masks : 3D np.array (Z, Y, X)
        overlap_thresh : float, overlap ratio required to merge labels
        min_size : int, minimum pixel count per object to be considered

    Returns:
        merged : 3D np.array with consistent labeling across Z
    """
    merged = np.zeros_like(masks, dtype=np.int32)
    z_slices = masks.shape[0]
    current_max = 0

    # first slice
    merged[0] = masks[0]
    current_max = merged[0].max()

    for z in range(1, z_slices):
        prev = merged[z - 1]
        curr = masks[z]
        new_slice = np.zeros_like(curr)

        # measure each label’s size
        props = regionprops(curr)
        for p in props:
            if p.area < min_size:
                continue  # skip small blobs entirely

            curr_mask = curr == p.label
            overlap_vals, counts = np.unique(prev[curr_mask], return_counts=True)

            valid_mask = overlap_vals > 0
            overlap_ids = overlap_vals[valid_mask]
            overlap_counts = counts[valid_mask]

            if len(overlap_ids) == 0:
                # new label
                current_max += 1
                new_slice[curr_mask] = current_max
            else:
                # best matching previous label
                best_prev = overlap_ids[np.argmax(overlap_counts)]
                overlap_ratio = overlap_counts.max() / p.area
                if overlap_ratio > overlap_thresh:
                    new_slice[curr_mask] = best_prev
                else:
                    current_max += 1
                    new_slice[curr_mask] = current_max

        merged[z] = new_slice

    return merged

# threshold determines how much overlap is required to merge objects across Z
merged_masks = merge_masks_3D(masks[40:230], overlap_thresh=0.85, min_size=50)
tf.imwrite('PJ44_mask_3D_merged.tif', merged_masks.astype(np.uint16))
print('Bro333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333')


# You can override if you already know the approximate diameter
# mean_diameter = 60   # manually set in pixels if desired

# Run 2D segmentation slice-by-slice with progress bar
masks_all = []
for i in tqdm(range(data.shape[0]), desc="Segmenting slices", unit="slice"):
    mask_i, flows, styles = model.eval(
        data[i],
        diameter=mean_diameter,
        channels=[0, 0],  # single-channel
        flow_threshold=1.5,  # filter weak detections
        cellprob_threshold=0.2,
        resample=True,
        normalize=True,
    )
    masks_all.append(mask_i.astype(np.uint16))

masks_all = np.stack(masks_all)
tf.imwrite('PJ44mask.tif', masks_all)

print("✅ Segmentation complete! Saved as PJ44_mask_2D.tif")
