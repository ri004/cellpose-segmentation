from cellpose import models
from tqdm import tqdm
import numpy as np, tifffile as tf, os, torch
from skimage.measure import regionprops

infile = 'stack.tif'
if not os.path.exists(infile):
	raise SystemExit(f"Input file not found: {infile}")

print('CUDA:', torch.cuda.is_available())
data = tf.imread(infile)
print('shape:', data.shape)

# create Cellpose model (handle common constructor names)
model = None
for cls in ('CellposeModel', 'Cellpose'):
	if hasattr(models, cls):
		Model = getattr(models, cls)
		try:
			model = Model(gpu=torch.cuda.is_available(), model_type='cyto')
		except Exception:
			model = Model(model_type='cyto', gpu=torch.cuda.is_available())
		break
if model is None:
	raise SystemExit('Cannot create Cellpose model')

# estimate diameter from middle slice
sample = data[data.shape[0]//2] if data.ndim == 3 else data
res = model.eval(sample, diameter=None, batch_size=8, channels=[0,0])
mask = (res[0] if isinstance(res, (list, tuple)) else res).astype(np.int32)
props = regionprops(mask); diameters = [p.equivalent_diameter for p in props] if props else []
mean_diam = float(np.mean(diameters)) if diameters else 30.0
print('mean diam:', mean_diam)

# run segmentation: try 3D, else per-slice with progress bar
if data.ndim == 3:
	try:
		out = model.eval(data, diameter=mean_diam, do_3D=True, z_axis=0, batch_size=16, channels=[0,0])
		masks = out[0] if isinstance(out, (list, tuple)) else out
	except Exception:
		masks = np.zeros_like(data, dtype=np.uint16)
		for i in tqdm(range(data.shape[0]), desc='slices'):
			r = model.eval(data[i], diameter=mean_diam, batch_size=8, channels=[0,0])
			m = r[0] if isinstance(r, (list, tuple)) else r
			masks[i] = m.astype(np.uint16)
else:
	r = model.eval(data, diameter=mean_diam, batch_size=16, channels=[0,0])
	masks = r[0] if isinstance(r, (list, tuple)) else r

tf.imwrite('stack_mask.tif', masks.astype(np.uint16))
print('Saved: stack_mask.tif')


