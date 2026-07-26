from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

base = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B.Q4_K_M.gguf')
it = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B-it.Q4_K_M.gguf')

base_dict = {t.name: t for t in base.tensors}
it_dict = {t.name: t for t in it.tensors}

layer_tensors = [
    'attn_norm', 'attn_q', 'attn_q_norm', 'attn_k', 'attn_k_norm',
    'attn_v', 'attn_output', 'post_attention_norm',
    'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_down', 'post_ffw_norm',
    'post_norm', 'proj', 'inp_gate', 'layer_output_scale',
]

LAYER = 0

def load_tensor(name):
    bt = base_dict[name]
    it_t = it_dict[name]
    b_data = bt.data
    it_data = it_t.data
    if bt.tensor_type == np.float32:
        b_f32 = b_data; it_f32 = it_data
    else:
        b_f32 = dequantize(b_data, bt.tensor_type)
        it_f32 = dequantize(it_data, it_t.tensor_type)
    return b_f32, it_f32

images = []
labels = []
shapes = []

for ttype in layer_tensors:
    name = f'blk.{LAYER}.{ttype}.weight'
    if name not in base_dict:
        continue
    b_f32, it_f32 = load_tensor(name)
    base_abs = np.abs(b_f32)
    base_abs[base_abs < 1e-8] = 1e-8
    rel = (it_f32 - b_f32) / base_abs

    labels.append(ttype.replace('_', ' '))
    shapes.append(b_f32.shape)
    images.append(rel)

fig, axes = plt.subplots(1, len(images), figsize=(42, 8),
                         gridspec_kw={'wspace': 0.15})
fig.suptitle(f'Layer {LAYER} — Relative Weight Change (IT - Base) / |Base|',
             fontsize=16, y=0.96)

all_vals = np.concatenate([im.ravel() for im in images])
all_vals = all_vals[np.isfinite(all_vals)]
p95 = np.percentile(np.abs(all_vals), 95)
p05 = np.percentile(np.abs(all_vals), 5)
# use both 5th and 95th to see detail; clip 5% outliers
vmax = max(p95, 1e-8)
vmin_val = np.percentile(np.abs(all_vals), 5)
print(f'Layer {LAYER} relative change: 5%ile={vmin_val:.4f}  50%ile={np.percentile(np.abs(all_vals),50):.4f}  95%ile={p95:.4f}')

norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
cmap = 'RdBu_r'

for i, (ax, img, label, shape) in enumerate(zip(axes, images, labels, shapes)):
    if img.ndim == 1:
        side = int(np.ceil(np.sqrt(img.size)))
        tmp = np.zeros(side * side)
        tmp[:img.size] = img
        img = tmp.reshape(side, side)
    elif img.ndim == 0:
        img = np.array([[float(img)]])
    ax.imshow(img, cmap=cmap, norm=norm, interpolation='nearest', aspect='auto')
    ax.set_title(f'{label}\n{shape}', fontsize=6, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])

cbar_ax = fig.add_axes([0.91, 0.2, 0.005, 0.6])
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
             cax=cbar_ax, label='Relative change')

outpath = f'/mnt/raid0/llms/models/gemma4/e2bcompare/layer{LAYER}_relative.png'
plt.savefig(outpath, dpi=200, bbox_inches='tight')
print(f'Saved to {outpath}')
