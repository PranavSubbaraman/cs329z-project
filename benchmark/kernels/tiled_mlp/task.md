# Kernel `tiled_mlp`: tiled SwiGLU MLP (Liger-Kernel)

Liger-Kernel's memory-efficient tiled MLP: the input is split into shards along the sequence dimension, the MLP is
applied to each shard, and the forward computation of each shard is recomputed during backward instead of storing
its activations. The MLP here is the SwiGLU MLP of Llama-style models, whose activation product is a Liger Triton
kernel. Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## Entry point and implementation
- `task/entry.py: kernel(x, gate_weight, up_weight, down_weight, num_shards=None)` builds a
  `liger_kernel.transformers.tiled_mlp.LigerTiledSwiGLUMLP` (hidden size H and intermediate size I taken from
  `gate_weight`, activation "silu", `num_shards` passed through), makes its three bias-free projections
  (`gate_proj`, `up_proj`, `down_proj`) use the given weight tensors themselves (the module's own freshly initialized
  parameters are removed, so gradients flow to the caller's tensors), and returns `mlp(x)`.
  Under the CPU interpreter only, entry.py first applies one compatibility patch (documented in entry.py; no Liger
  source is changed): Python-float kernel arguments are passed as fp32 scalars, as compiled Triton does.
- Source: `liger/src/liger_kernel/transformers/tiled_mlp.py` (`LigerTiledSwiGLUMLP`: `forward`, `_mlp_forward`),
  `liger/src/liger_kernel/ops/tiled_mlp.py` (`apply_tiled_mlp`, `LigerTiledMLPFunction`: sharding and
  recomputation), `liger/src/liger_kernel/ops/swiglu.py` (`LigerSiLUMulFunction`, Triton kernels
  `_swiglu_forward_kernel` / `_swiglu_backward_kernel`) and `liger/src/liger_kernel/ops/utils.py`.

## What it computes
`x` has shape (S, H) or (B, S, H). With silu(z) = z * sigmoid(z), applied elementwise,

    y = (silu(x W_g^T) * (x W_u^T)) W_d^T

where W_g = `gate_weight` (I, H), W_u = `up_weight` (I, H) and W_d = `down_weight` (H, I); every position (row of
the last dimension) is mapped independently, so the number of shards does not change the result. If `num_shards` is
None, Liger uses ceil(S / H) shards; the input is split into that many consecutive chunks along the sequence
dimension (dimension -2).

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `x` | tensor (S, H) or (B, S, H); B, S, H >= 1 | float32 | finite values; any strides (contiguous tensors, transposed or strided views, views with an offset) | yes (when it requires grad) |
| `gate_weight` | tensor (I, H), I >= 1 | float32 | finite values; any strides | yes (when it requires grad) |
| `up_weight` | tensor (I, H) | float32 | finite values; any strides | yes (when it requires grad) |
| `down_weight` | tensor (H, I) | float32 | finite values; any strides | yes (when it requires grad) |
| `num_shards` | int or None | - | None (default, automatic) or any integer >= 1 (it may exceed S) | - |

## Output
One tensor `y` with `x`'s shape (S, H) or (B, S, H), float32, on `x`'s device.

## Scope
In scope: every combination of argument values allowed by the table above, with any subset of `x`, `gate_weight`,
`up_weight`, `down_weight` requiring grad, and any finite upstream gradient of `y`'s shape (contiguous or strided).
Out of scope (not exercised by this benchmark): float16 / bfloat16 / float64 tensors, biases, the GEGLU variant
(`LigerTiledGEGLUMLP`), `compute_params`, DeepSpeed / DDP / FSDP integration, gradient accumulation across calls,
double backward, the cuTile implementation (`liger_kernel/ops/cutile`), other devices' implementations and alternative
implementations selected through `LIGER_KERNEL_IMPL`.

## How gradients flow
Gradients flow to `x` and to the three weights through the formula above: with a = x W_g^T, b = x W_u^T,
h = silu(a) * b and upstream gradient g of y, dW_d = g^T h, dh = g W_d, da = dh * b * silu'(a), db = dh * silu(a),
dW_g = da^T x, dW_u = db^T x and dx = da W_g + db W_u (sums run over all positions of all shards). A tensor that
does not require grad receives no gradient. The gradients are defined as the float64 autograd gradients of
`task/reference.py` (see Reference).
Side effects: none of `x`, `gate_weight`, `up_weight`, `down_weight` may be modified by a call.

## Reference (oracle)
`task/reference.py: reference(...)` has the same signature and output structure as `kernel(...)` and is plain
PyTorch, differentiable through autograd. Evaluated with float64 inputs, its value and its autograd gradients with
respect to every tensor argument that requires grad are the trusted ground truth.
