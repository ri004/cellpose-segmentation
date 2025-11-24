from cellpose import models
from tqdm import tqdm
import numpy as np
import tifffile as tf
from skimage.measure import regionprops

# Run on CPU only: avoid using torch.cuda
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

# LOADING DATA
data = tf.imread('stack.tif')
print('data shape', data.shape)

# FINDING CELL DIAMETER (use smaller batch sizes for CPU)
model = models.CellposeModel(model_type='cyto3', gpu=False)
mask = model.eval(data[150], diameter=None, batch_size=4)[0]
props = regionprops(mask)
diameters = [p.equivalent_diameter for p in props]
mean_diam = np.mean(diameters) if diameters else 30.0
print('Mean cell diameter:', mean_diam)

print('Running full 3D segmentation on CPU... please wait')
# reduce batch size for CPU
masks = model.eval(data, diameter=mean_diam, do_3D=True, z_axis=0, batch_size=2)[0]
print('Segmentation done!')

tf.imwrite('stack_test2_mask.tif', masks)
print('Saved masks as stack_test2_mask.tif')


