from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np
import sys

base = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B.Q4_K_M.gguf')
it = GGUFReader('/mnt/raid0/llms/models/gemma4/e2bcompare/mradermachergemma-4-E2B-it.Q4_K_M.gguf')

base_dict = {t.name: t for t in base.tensors}
it_dict = {t.name: t for t in it.tensors}

abs_diffs = []
rel_diffs = []
per_tensor = []

for name in sorted(base_dict.keys()):
    bt = base_dict[name]
    it_t = it_dict[name]
    if bt.tensor_type != it_t.tensor_type:
        print(f"Type mismatch for {name}: {bt.tensor_type.name} vs {it_t.tensor_type.name}", file=sys.stderr)
        continue
    if not np.array_equal(bt.shape, it_t.shape):
        print(f"Shape mismatch for {name}: {bt.shape} vs {it_t.shape}", file=sys.stderr)
        continue

    b_data = bt.data
    it_data = it_t.data

    if bt.tensor_type == np.float32:
        b_f32 = b_data
        it_f32 = it_data
    else:
        b_f32 = dequantize(b_data, bt.tensor_type)
        it_f32 = dequantize(it_data, it_t.tensor_type)

    diff = np.abs(b_f32 - it_f32)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    n_elems = b_f32.size

    b_norm = np.abs(b_f32).mean()
    if b_norm > 0:
        rel = mean_diff / b_norm
    else:
        rel = 0.0

    abs_diffs.append(mean_diff)
    rel_diffs.append(rel)
    per_tensor.append((name, n_elems, mean_diff, max_diff, rel, bt.tensor_type.name))

total_elems = sum(t[1] for t in per_tensor)
print(f"Total elements compared: {total_elems}")
print(f"{'tensor':50s} {'elements':12s} {'mean_abs_diff':15s} {'max_abs_diff':15s} {'rel_diff':12s} {'type':8s}")
print("-" * 115)
for name, n, md, xd, rd, tt in per_tensor:
    print(f"{name:50s} {n:12d} {md:15.8f} {xd:15.8f} {rd:12.6f} {tt:8s}")

grand_mean = np.mean(abs_diffs)
grand_max = max(t[3] for t in per_tensor)
print(f"\nOverall mean absolute difference: {grand_mean:.8f}")
print(f"Overall max absolute difference: {grand_max:.8f}")
print(f"Overall mean relative difference: {np.mean(rel_diffs):.8f}")
