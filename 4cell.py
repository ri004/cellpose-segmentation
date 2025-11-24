# -*- coding: utf-8 -*-

#Simplified Cellpose segmentation for 4-cell-stage Botryllus embryo
#Focuses on detecting cell boundaries, ignoring bright chorion


from cellpose import models
from tqdm import tqdm
import numpy as np
import tifffile as tf
from skimage.exposure import rescale_intensity
from skimage.filters import gaussian
import torch

# ==== CONFIG ====
input_file = 'PJ44_phalloidin.tif'
output_file = 'PJ44phalloidinmask.tif'
z_start, z_end = 50, 270  # <-- run only these slices (adjust as needed)


# Estimate diameter from a middle slice (optional)
mask_sample, flows, styles = models.CellposeModel(data[data.shape[0] // 2], diameter=None)
props = regionprops(mask_sample)
diameters = [p.equivalent_diameter for p in props]
mean_diameter = np.mean(diameters)
print("Estimated mean cell diameter:", mean_diameter)
#approx_diameter = 35       # <-- in pixels, adjust if needed (40x obj)
gpu_enabled = torch.cuda.is_available()

# ==== LOAD & PREPROCESS ====
print("GPU available:", gpu_enabled)
if gpu_enabled:
    print("GPU:", torch.cuda.get_device_name(0))

data = tf.imread(input_file)
print("Full data shape:", data.shape)
data = data[z_start:z_end]  # select only part of the z-stack
print(f"Running segmentation on slices {z_start}–{z_end}")


# Normalize & suppress the bright chorion
data = np.clip(data, 0, np.percentile(data, 95))
data[data > np.percentile(data, 90)] = np.percentile(data, 90)
#data = rescale_intensity(data, out_range=(0, 1))
#data = gaussian(data, sigma=1)  # slight smoothing helps edge clarity


# ==== MODEL INIT ====
model = models.CellposeModel(model_type='cyto2', gpu=gpu_enabled)

# ==== SEGMENTATION ====
masks_all = []
for i in tqdm(range(data.shape[0]), desc="Segmenting slices", unit="slice"):
    mask_i, flows, styles = model.eval(
        data[i],
        diameter=approx_diameter,
        channels=[0, 0],
        flow_threshold=1.5,
        cellprob_threshold=0.2,  # slightly higher threshold filters weak false edges
        normalize=True,
    )
    masks_all.append(mask_i.astype(np.uint16))

# ==== SAVE ====
masks_all = np.stack(masks_all)
tf.imwrite(output_file, masks_all)
print(f"✅ Done! Saved as {output_file}")


"""
Fast Cellpose segmentation for 4-cell-stage Botryllus embryo
Focuses on cell membranes (phalloidin) while ignoring bright chorion


from cellpose import models
from tqdm import tqdm
import numpy as np
import tifffile as tf
from skimage.exposure import rescale_intensity
from skimage.filters import gaussian
import torch

# ==== CONFIG ====
input_file = "PJ44_phalloidin.tif"
output_file = "PJ44_phalloidin1.tif"
z_start, z_end = 30, 260
approx_diameter = 35
gpu_enabled = torch.cuda.is_available()

print("GPU available:", gpu_enabled)
if gpu_enabled:
    print("GPU:", torch.cuda.get_device_name(0))

# ==== LOAD DATA ====
data = tf.imread(input_file)
data = data[z_start:z_end]
print("Subset shape:", data.shape)

# Normalize & suppress the bright chorion
data = np.clip(data, 0, np.percentile(data, 95))
data[data > np.percentile(data, 90)] = np.percentile(data, 90)
#data = rescale_intensity(data, out_range=(0, 1))
#data = gaussian(data, sigma=1)  # slight smoothing helps edge clarity

# ==== PREPROCESS ====
# Normalize and suppress the bright chorion
data = np.clip(data, 0, np.percentile(data, 99.5))
data = rescale_intensity(data, out_range=(0, 1))
data = gaussian(data, sigma=1)

# Suppress extremely bright outer ring (chorion)
data[data > 0.8] = 0.3

# ==== SEGMENTATION ====
model = models.CellposeModel(model_type="cyto2", gpu=gpu_enabled)

masks_all = []
for i in tqdm(range(data.shape[0]), desc="Segmenting slices", unit="slice"):
    mask_i, flows, styles = model.eval(
        data[i],
        diameter=approx_diameter,
        channels=[0, 0],
        flow_threshold=1.5,
        cellprob_threshold=0.2,  # slightly higher threshold filters weak false edges
        normalize=True,
        z_axis=0,
        batch_size=8,  # much faster on GPU
        do_3D=True,
    )
    masks_all.append(mask_i.astype(np.uint16))


masks_all = np.stack(masks_all)
tf.imwrite(output_file, masks_all)
print(f"✅ Done! Saved as {output_file}")

"""
