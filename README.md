# Gemma 4 E2B vs E2B-IT Weight Comparison

Comparing `mradermachergemma-4-E2B.Q4_K_M.gguf` (base) against `mradermachergemma-4-E2B-it.Q4_K_M.gguf` (instruction-tuned) — both Q4_K_M quantized Gemma 4 9B models.

## Results Summary

- **601 tensors compared** across both models (identical structure, same shapes and quantization types)
- **4,647,450,147 parameters** compared element-wise
- **Overall mean absolute difference**: 0.084
- **Overall mean relative difference**: ~47%
- Some tensors are **completely unchanged** (rope_freqs, attn_k_norm, attn_q_norm — frozen during fine-tuning)
- Largest changes in per-layer norms and layer_output_scale (scaling factors that gate sublayer outputs)
- Deeper layers show progressively more change

## Visualization Files

| File | Description |
|---|---|
| `weight_diff_map.png` | 42-layer grid, each cell a downsampled bitmap of signed absolute change. Power-law scaled (gamma=0.3) to reveal detail across 4+ orders of magnitude. |
| `weight_diff_relative.png` | Same layout, but shows **relative** change `(IT-Base)/\|Base\|`. Clipped at ±95th percentile. |
| `weight_diff_macro.png` | Overview bubble chart: each tensor sized by parameter count, colored by mean signed change. |
| `layer0_relative.png` | Detailed view of a single layer (layer 0) with relative change. |
| `compare_weights.py` | Script that computes per-tensor absolute/relative difference statistics. |

## Color Interpretation

- **Red**: weights increased (more positive) after instruction tuning
- **Blue**: weights decreased (more negative) after instruction tuning
- **White/neutral**: no change

## Problems Encountered Rendering Pixel-Level Weight Maps

### 1. Dynamic Range Problem (Linear Scale Washes Out Detail)

The absolute differences span many orders of magnitude: most weights change by ~0.0001–0.1, but a few outliers change by up to 26. With a linear colorscale, the tiny-but-numerous changes become invisible — only the extreme outliers show up, making the image look almost blank.

*Solution*: A signed power-law transform `sign(x) * |x|^gamma` (gamma=0.3) expanded the small-value range while compressing large values. This made structure visible across the full dynamic range. SymLogNorm was also considered but the power-law transform gave more control.

### 2. Relative Change Blowup from Near-Zero Base Weights

Relative change `(IT-Base)/|Base|` produces extreme values (up to ±920) when the base weight is near zero. A weight of 0.001 that shifts to 0.01 shows as a 900% change, even though the absolute shift is tiny.

*Solution*: Clipped the colormap at the 95th percentile (±14.77), sacrificing 5% extreme outliers to reveal the meaningful middle range.

### 3. Quantized Weight Storage (Q4_K / Q6_K)

The models are stored in GGUF format with block quantization (Q4_K, Q6_K). Weight values aren't stored as floats — they're reconstructed from block-level scale/min parameters. Dequantization introduces its own noise at ~0.5–1% of the weight magnitude, which can be confused with fine-tuning signal for very small changes.

*Mitigation*: The power-law scaling and relative-change views help distinguish quantization noise from real shifts.

### 4. Large Tensor Visualization (Downsampling Trade-offs)

Tensors like `per_layer_token_embd.weight` (2.3B elements) need aggressive downsampling to render as pixels. Each pixel in the output image represents the average of hundreds of thousands of individual weights. This smoothing hides fine-grained patterns within each tensor.

*Approach*: Each tensor is average-pooled to fit within a target pixel budget (~4096 pixels per tensor). The block size is computed per-tensor based on its element count.

### 5. 1D Tensors in imshow

Norm vectors (shape [N], e.g., `attn_norm.weight` with shape [1536]) are 1D arrays. Matplotlib's `imshow` requires 2D input. These were reshaped to a square grid, padding with zeros where needed.

### 6. Python Dequantization Performance

Dequantizing 4.6B parameters through the Python gguf-py library is slow - each tensor is dequantized block-by-block in pure Python/numpy. The full comparison takes several minutes to run.

###### 7. Considerations for running your self

###### This is not optimized in the slightest. It took about 50gb or ram to run this program. I also do not know how to make a good visualization without possibly store all the difference in a format like q_8 but also I do not know how so it might have been store in f32 which would be a lot of data to generate.

## Scripts

- `compare_weights.py` — computes per-tensor and overall statistics (mean abs diff, max, relative diff)
- `visualize_diff.py` — generates the detailed heatmap grid with power-law scaling
- `visualize_relative.py` — generates the relative-change heatmap grid
- `visualize_layer.py` — single-layer deep-dive visualization
- `visualize_macro.py` — bubble-chart overview

Dependencies: `gguf-py` (from llama.cpp), `numpy`, `matplotlib`.
