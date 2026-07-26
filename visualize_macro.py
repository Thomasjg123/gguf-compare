from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

base = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B.Q4_K_M.gguf')
it = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B-it.Q4_K_M.gguf')

base_dict = {t.name: t for t in base.tensors}
it_dict = {t.name: t for t in it.tensors}

layer_ids = sorted(set(int(n.split('.')[1]) for n in base_dict if n.startswith('blk.')))
layer_tensor_types = ['attn_k', 'attn_k_norm', 'attn_norm', 'attn_output', 'attn_q',
                      'attn_q_norm', 'attn_v', 'ffn_down', 'ffn_gate', 'ffn_norm',
                      'ffn_up', 'inp_gate', 'layer_output_scale',
                      'post_attention_norm', 'post_ffw_norm', 'post_norm', 'proj']

# Compute mean signed diff per tensor
stats = []
for name in sorted(base_dict):
    bt = base_dict[name]
    it_t = it_dict[name]
    b_data = bt.data
    it_data = it_t.data
    if bt.tensor_type == np.float32:
        b_f32 = b_data; it_f32 = it_data
    else:
        b_f32 = dequantize(b_data, bt.tensor_type)
        it_f32 = dequantize(it_data, it_t.tensor_type)
    diff = it_f32 - b_f32
    stats.append((name, bt.n_elements, float(diff.mean()), float(np.abs(diff).mean())))

# Normalize sizes
max_n = max(s[1] for s in stats)
min_n = min(s[1] for s in stats)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(48, 28), gridspec_kw={'width_ratios': [1, 0.03]})

# Get global color range from mean signed diffs
all_means = np.array([s[2] for s in stats])
vmax = max(np.percentile(np.abs(all_means), 99), 1e-8)
norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)

# Layout: columns = tensor types, rows = layers + globals
n_ttypes = len(layer_tensor_types)
n_layers = len(layer_ids)

# Build position map
pos_map = {}
for name, n, mn, ma in stats:
    if name.startswith('blk.'):
        parts = name.split('.')
        lid = int(parts[1])
        tname = '.'.join(parts[2:])
        if tname in layer_tensor_types and lid in layer_ids:
            pos_map[(lid, tname)] = (lid, tname, n, mn, ma)

# Draw as a grid of rectangles sized by param count
max_w = max(s[1] for s in stats if not s[0].startswith('blk.'))
max_h = max_w
max_layer_w = max(pos_map[(lid, layer_tensor_types[0])][2] if (lid, layer_tensor_types[0]) in pos_map else 0
                  for lid in layer_ids)

scale = 80  # pixels per unit of sqrt(n_elements)

y_offset = 0

# Draw global tensors
x = 0
for name in sorted(base_dict):
    if name.startswith('blk.'):
        continue
    n = base_dict[name].n_elements
    size_pt = np.sqrt(n) / scale
    mn = [s[2] for s in stats if s[0] == name][0]
    color = norm(mn)
    rect = FancyBboxPatch((x, y_offset), size_pt, size_pt * 0.3,
                          boxstyle="round,pad=0.02",
                          facecolor=plt.cm.RdBu_r(color), edgecolor='0.3', linewidth=0.5)
    ax1.add_patch(rect)
    ax1.text(x + size_pt/2, y_offset + size_pt * 0.15, name.replace('_', ' '),
             fontsize=5, ha='center', va='center')
    x += size_pt + 0.5

y_offset += max(0.3 * np.sqrt(max_w) / scale, 4) + 1

# Draw layer rows
for lid in layer_ids:
    x = 0
    for ttype in layer_tensor_types:
        key = (lid, ttype)
        if key not in pos_map:
            continue
        n = pos_map[key][2]
        mn = pos_map[key][3]
        size_pt = np.sqrt(n) / scale
        if n <= 64:
            # Very small tensor (like layer_output_scale) - still show it
            size_pt = max(size_pt, 0.8)
        color = norm(mn)
        rect = FancyBboxPatch((x, y_offset), size_pt, size_pt * 0.4,
                              boxstyle="round,pad=0.02",
                              facecolor=plt.cm.RdBu_r(color), edgecolor='0.3', linewidth=0.3)
        ax1.add_patch(rect)
        if lid == layer_ids[0]:
            ax1.text(x + size_pt/2, y_offset - 0.3, ttype.replace('_', ' '),
                     fontsize=4, ha='center', va='top', rotation=30)
        x += size_pt + 0.15

    # Layer label
    ref_name = f'blk.{lid}.attn_norm.weight' if f'blk.{lid}.attn_norm.weight' in base_dict else f'blk.{lid}.attn_k.weight'
    ref_h = np.sqrt(base_dict[ref_name].n_elements) / scale * 0.4
    ax1.text(-0.5, y_offset + ref_h / 2,
             f'L{lid}', fontsize=5, ha='right', va='center')
    y_offset += ref_h + 0.5

ax1.set_xlim(-1, x + 1)
ax1.set_ylim(0, y_offset + 2)
ax1.set_aspect('equal')
ax1.axis('off')

cmap = plt.cm.RdBu_r
cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax2,
                     label='Mean signed weight change')
fig.suptitle('Macro View: Each tensor is a bubble sized by parameter count, colored by mean signed change',
             fontsize=14, y=0.98)

outpath = '/mnt/raid0/llms/models/gemma4/e2bcompare/weight_diff_macro.png'
plt.savefig(outpath, dpi=200, bbox_inches='tight')
print(f'Saved to {outpath}')
