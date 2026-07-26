from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.ticker as ticker

base = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B.Q4_K_M.gguf')
it = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B-it.Q4_K_M.gguf')

base_dict = {t.name: t for t in base.tensors}
it_dict = {t.name: t for t in it.tensors}

layer_ids = sorted(set(int(n.split('.')[1]) for n in base_dict if n.startswith('blk.')))
layer_tensor_types = ['attn_k', 'attn_k_norm', 'attn_norm', 'attn_output', 'attn_q',
                      'attn_q_norm', 'attn_v', 'ffn_down', 'ffn_gate', 'ffn_norm',
                      'ffn_up', 'inp_gate', 'layer_output_scale',
                      'post_attention_norm', 'post_ffw_norm', 'post_norm', 'proj']

def get_signed_diff_img(name, max_pixels=64*64):
    bt = base_dict[name]
    it_t = it_dict[name]
    b_data = bt.data
    it_data = it_t.data
    if bt.tensor_type == np.float32:
        b_f32 = b_data; it_f32 = it_data
    else:
        b_f32 = dequantize(b_data, bt.tensor_type)
        it_f32 = dequantize(it_data, it_t.tensor_type)

    diff = (it_f32 - b_f32)
    n = diff.size

    if n == 0:
        return np.array([[0.0]]), 0.0, 0.0, 0

    block = max(1, int(np.sqrt(n / max_pixels)))
    if block > 1:
        orig_shape = diff.shape
        if len(orig_shape) == 1:
            trimmed = diff[: (n // block) * block]
            pooled = trimmed.reshape(-1, block).mean(axis=1)
        else:
            h, w = orig_shape
            hb = max(1, h // int(np.sqrt(max_pixels * h / max(1, w))))
            wb = max(1, w // int(np.sqrt(max_pixels * w / max(1, h))))
            hb = max(1, min(hb, h))
            wb = max(1, min(wb, w))
            h_trim = (h // hb) * hb
            w_trim = (w // wb) * wb
            trimmed = diff[:h_trim, :w_trim]
            if h_trim == 0 or w_trim == 0:
                pooled = diff.ravel()
            else:
                pooled = trimmed.reshape(h_trim // hb, hb, w_trim // wb, wb).mean(axis=(1, 3))
    else:
        pooled = diff.ravel()

    if pooled.ndim == 0:
        return np.array([[float(pooled)]]), float(diff.min()), float(diff.max()), 1

    if pooled.ndim == 1:
        side = int(np.ceil(np.sqrt(len(pooled))))
        tmp = np.zeros(side * side)
        tmp[:len(pooled)] = pooled
        pooled = tmp.reshape(side, side)

    return pooled, float(diff.min()), float(diff.max()), n

global_names = [n for n in sorted(base_dict) if not n.startswith('blk.')]
global_data = {}
for name in global_names:
    img, mn, mx, ne = get_signed_diff_img(name)
    global_data[name] = (img, mn, mx, ne)

layer_data = {}
for lid in layer_ids:
    for ttype in layer_tensor_types:
        name = f'blk.{lid}.{ttype}'
        if name not in base_dict:
            continue
        img, mn, mx, ne = get_signed_diff_img(name)
        layer_data[(lid, ttype)] = (img, mn, mx, ne)

# Compute percentiles for choosing good thresholds
all_vals = []
for img, _, _, _ in list(global_data.values()) + list(layer_data.values()):
    all_vals.append(img.ravel())
all_vals = np.concatenate(all_vals)
all_vals = all_vals[np.isfinite(all_vals)]

non_zero = np.abs(all_vals[all_vals != 0])
p01 = np.percentile(non_zero, 1) if len(non_zero) > 0 else 0.001
p50 = np.percentile(non_zero, 50) if len(non_zero) > 0 else 0.01
p95 = np.percentile(np.abs(all_vals), 95)
p99 = np.percentile(np.abs(all_vals), 99)
p999 = np.percentile(np.abs(all_vals), 99.9)
abs_max = np.abs(all_vals).max()

print(f'|diff| percentiles:  1%={p01:.6f}  50%={p50:.6f}  95%={p95:.4f}  99%={p99:.4f}  99.9%={p999:.4f}  max={abs_max:.4f}')

# Use signed power-law: expand small values, compress large ones
# gamma=0.3 makes structure visible across 4+ orders of magnitude
gamma = 0.3

# Transform all images
def power_transform(img):
    return np.sign(img) * (np.abs(img) ** gamma)

for key in list(global_data.keys()):
    img, mn, mx, ne = global_data[key]
    global_data[key] = (power_transform(img), mn, mx, ne)
for key in list(layer_data.keys()):
    img, mn, mx, ne = layer_data[key]
    layer_data[key] = (power_transform(img), mn, mx, ne)

# Recompute percentiles on transformed data
all_transformed = []
for img, _, _, _ in list(global_data.values()) + list(layer_data.values()):
    all_transformed.append(img.ravel())
all_transformed = np.concatenate(all_transformed)
all_transformed = all_transformed[np.isfinite(all_transformed)]

tp99 = np.percentile(np.abs(all_transformed), 99)
vmax = max(tp99, 1e-8)
norm = Normalize(vmin=-vmax, vmax=vmax)

print(f'PowerNorm: gamma={gamma}')
print(f'Raw p50={p50:.6f} -> transformed p50={np.percentile(np.abs(all_transformed), 50):.6f}')
print(f'Transformed vmax (99th %ile): {vmax:.4f}')

n_ttypes = len(layer_tensor_types)
n_layers = len(layer_ids)
fig_width = 60
fig_height = 32

gs = plt.GridSpec(n_layers + 1, n_ttypes + 1,
                  width_ratios=[0.3] + [1]*n_ttypes,
                  height_ratios=[0.5] + [1]*n_layers,
                  hspace=0.05, wspace=0.05)

fig = plt.figure(figsize=(fig_width, fig_height))

cmap = plt.cm.RdBu_r

for gi, name in enumerate(global_names):
    img, _, _, _ = global_data[name]
    ax = fig.add_subplot(gs[0, 1 + gi % n_ttypes])
    ax.imshow(img, cmap=cmap, norm=norm, interpolation='nearest', aspect='auto')
    ax.set_title(name.replace('_', ' '), fontsize=5, pad=1)
    ax.axis('off')

for li, lid in enumerate(layer_ids):
    row_idx = li + 1
    label_ax = fig.add_subplot(gs[row_idx, 0])
    label_ax.text(0.5, 0.5, f'Layer {lid}', transform=label_ax.transAxes,
                  fontsize=6, ha='center', va='center')
    label_ax.axis('off')

    for ti, ttype in enumerate(layer_tensor_types):
        key = (lid, ttype)
        if key not in layer_data:
            continue
        img, _, _, _ = layer_data[key]
        ax = fig.add_subplot(gs[row_idx, 1 + ti])
        ax.imshow(img, cmap=cmap, norm=norm, interpolation='nearest', aspect='auto')
        if li == 0:
            ax.set_title(ttype.replace('_', ' '), fontsize=5, pad=1)
        ax.axis('off')

cbar_ax = fig.add_axes([0.92, 0.2, 0.008, 0.6])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, cax=cbar_ax, label='Weight change (IT - Base)')

# Show original-scale tick labels on the colorbar
raw_ticks = np.array([-0.5, -0.2, -0.1, -0.05, -0.01, -0.001, 0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5])
power_ticks = np.sign(raw_ticks) * (np.abs(raw_ticks) ** gamma)
# Only keep ticks within range
valid = (power_ticks >= -vmax) & (power_ticks <= vmax)
power_ticks = power_ticks[valid]
raw_ticks = raw_ticks[valid]
cb.set_ticks(power_ticks)
cb.set_ticklabels([f'{t:.4f}' if abs(t) >= 0.001 else f'{t:.6f}' for t in raw_ticks])

fig.suptitle('Model Weight Difference Map: E2B-IT vs E2B Base\n'
             f'Signed power scale (gamma={gamma}) — Red = increased, Blue = decreased',
             fontsize=14, y=0.98)

outpath = '/mnt/raid0/llms/models/gemma4/e2bcompare/weight_diff_map.png'
plt.savefig(outpath, dpi=200, bbox_inches='tight')
print(f'Saved to {outpath}')
