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

layer_ids = sorted(set(int(n.split('.')[1]) for n in base_dict if n.startswith('blk.')))
layer_tensor_types = ['attn_k', 'attn_k_norm', 'attn_norm', 'attn_output', 'attn_q',
                      'attn_q_norm', 'attn_v', 'ffn_down', 'ffn_gate', 'ffn_norm',
                      'ffn_up', 'inp_gate', 'layer_output_scale',
                      'post_attention_norm', 'post_ffw_norm', 'post_norm', 'proj']

# All these have .weight suffix in the actual gguf names
def tensor_name(lid, ttype):
    return f'blk.{lid}.{ttype}.weight'

def get_rel_img(name):
    bt = base_dict[name]
    it_t = it_dict[name]
    b_data = bt.data
    it_data = it_t.data
    if bt.tensor_type == np.float32:
        b_f32 = b_data; it_f32 = it_data
    else:
        b_f32 = dequantize(b_data, bt.tensor_type)
        it_f32 = dequantize(it_data, it_t.tensor_type)

    # signed relative change: (IT - Base) / |Base|
    # clamp base near zero to avoid div-by-zero
    base_abs = np.abs(b_f32)
    base_abs[base_abs < 1e-6] = 1e-6
    rel = (it_f32 - b_f32) / base_abs
    return rel, rel.min(), rel.max()

# Build per-tensor downsampled images (layers only)
layer_data = {}
for lid in layer_ids:
    for ttype in layer_tensor_types:
        name = tensor_name(lid, ttype)
        if name not in base_dict:
            continue
            continue
        diff, mn, mx = get_rel_img(tensor_name(lid, ttype))
        n = diff.size

        # downsample
        max_px = 48 * 48
        block = max(1, int(np.sqrt(n / max_px)))
        if block > 1:
            orig = diff.shape
            if len(orig) == 1:
                trimmed = diff[: (n // block) * block]
                pooled = trimmed.reshape(-1, block).mean(axis=1)
            else:
                h, w = orig
                hb = max(1, h // int(np.sqrt(max_px * h / max(1, w))))
                wb = max(1, w // int(np.sqrt(max_px * w / max(1, h))))
                hb = max(1, min(hb, h))
                wb = max(1, min(wb, w))
                ht = (h // hb) * hb
                wt = (w // wb) * wb
                if ht > 0 and wt > 0:
                    trimmed = diff[:ht, :wt]
                    pooled = trimmed.reshape(ht // hb, hb, wt // wb, wb).mean(axis=(1, 3))
                else:
                    pooled = diff.ravel()
        else:
            pooled = diff.ravel()

        if pooled.ndim == 0:
            pooled = np.array([[float(pooled)]])
        elif pooled.ndim == 1:
            side = int(np.ceil(np.sqrt(len(pooled))))
            tmp = np.zeros(side * side)
            tmp[:len(pooled)] = pooled
            pooled = tmp.reshape(side, side)

        layer_data[(lid, ttype)] = (pooled, float(mn), float(mx), n)

# Color range from pooled data
all_vals = np.concatenate([d[0].ravel() for d in layer_data.values()])
all_vals = all_vals[np.isfinite(all_vals)]
p99 = np.percentile(np.abs(all_vals), 99)
p95 = np.percentile(np.abs(all_vals), 95)


p10 = np.percentile(np.abs(all_vals), 10)
p50 = np.percentile(np.abs(all_vals), 50)
p90 = np.percentile(np.abs(all_vals), 90)
print(f'Relative change |val| percentiles: 10%={p10:.4f}  50%={p50:.4f}  90%={p90:.4f}  95%={p95:.4f}  99%={p99:.4f}')
print(f'Relative change min={all_vals.min():.4f}  max={all_vals.max():.4f}')
vmax = max(p95, 1e-8)
norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
print(f'Using vmax={vmax:.4f} (95th percentile, clipping {100-95}% extreme outliers)')

n_ttypes = len(layer_tensor_types)
n_layers = len(layer_ids)

fig_height = max(8, n_layers * 0.55)
fig, axes = plt.subplots(n_layers, n_ttypes, figsize=(36, fig_height),
                         gridspec_kw={'hspace': 0.08, 'wspace': 0.05})
fig.suptitle('Relative Weight Change per Layer/Tensor: (IT - Base) / |Base|\n'
             'Red = fraction increased, Blue = fraction decreased',
             fontsize=14, y=0.98)

for li, lid in enumerate(layer_ids):
    for ti, ttype in enumerate(layer_tensor_types):
        ax = axes[li, ti]
        key = (lid, ttype)
        if key in layer_data:
            img, _, _, ne = layer_data[key]
            ax.imshow(img, cmap='RdBu_r', norm=norm, interpolation='nearest', aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        if li == 0:
            ax.set_title(ttype.replace('_', ' '), fontsize=5, pad=1)
        if ti == 0:
            ax.set_ylabel(f'L{lid}', fontsize=5)

cbar_ax = fig.add_axes([0.91, 0.15, 0.005, 0.7])
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'),
             cax=cbar_ax, label='Relative change')

outpath = '/mnt/raid0/llms/models/gemma4/e2bcompare/weight_diff_relative.png'
plt.savefig(outpath, dpi=200, bbox_inches='tight')
print(f'Saved to {outpath}')
