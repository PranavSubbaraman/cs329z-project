# Kernel `layer_norm`: layer normalization (Liger-Kernel)

Liger-Kernel's Triton layer normalization over the last dimension, with an elementwise affine transform (weight and
bias). Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## Entry point and implementation
- `task/entry.py: kernel(X, W, B, eps=1e-6)` calls `liger_kernel.transformers.functional.liger_layer_norm(X, W, B, eps)`,
  which calls the autograd function `LigerLayerNormFunction.apply(X, W, B, eps)` (imported through `liger_kernel.ops`;
  on CPU and CUDA it is the one in `ops/layer_norm.py`).
- Source: `liger/src/liger_kernel/ops/layer_norm.py` (Triton kernels `_layer_norm_forward_kernel` and
  `_layer_norm_backward_kernel`, host code `layer_norm_forward` / `layer_norm_backward`, and `LigerLayerNormFunction`,
  whose forward and backward are wrapped by `ensure_contiguous` from `liger/src/liger_kernel/ops/utils.py`), and
  `liger/src/liger_kernel/transformers/functional.py` (`liger_layer_norm`).
- CPU interpreter only: before the first call, `entry.py` bridges two gaps of the Triton 3.9 interpreter so that the
  unchanged Liger source runs as compiled Triton would run it (see the comment in `entry.py`): Python-float kernel
  arguments are passed as fp32 scalars, and the op module's `rsqrt` (a libdevice function, which the interpreter does
  not implement) is pointed at `tl.math.rsqrt`. On CUDA nothing is patched.

## What it computes
X has shape (BT, H): BT rows, each normalized over its H elements. For row i, with x = X[i, :],

    mu_i     = (1/H) * sum_j x_j
    var_i    = (1/H) * sum_j (x_j - mu_i)^2            (biased variance)
    xhat_ij  = (x_j - mu_i) / sqrt(var_i + eps)
    Y[i, j]  = xhat_ij * W[j] + B[j]

This is `torch.nn.functional.layer_norm(X, (H,), W, B, eps)`.

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `X` | tensor (BT, H), BT >= 1, H >= 1 | float32, bfloat16 or float16 | any finite values; any strides (contiguous tensors, views, transposes, offsets) | yes (when it requires grad) |
| `W` | tensor (H,) | X's dtype | any finite values; any stride | yes (when it requires grad) |
| `B` | tensor (H,) | X's dtype | any finite values; any stride | yes (when it requires grad) |
| `eps` | float | - | eps > 0 (default 1e-6) | - |

## Output
`Y`, a tensor of shape (BT, H) with X's dtype and device. In scope only where the exact result lies within the finite
range of that dtype (no overflow); rounding to the dtype is covered by the tolerance rule.

## Scope
In scope: every combination of argument values allowed by the table above, with any subset of `X`, `W`, `B`
requiring grad, and any finite upstream gradient of shape (BT, H) (any strides).
Out of scope (not exercised by this benchmark): `W`/`B` in a dtype other than X's (e.g. float32 parameters with a
bfloat16 `X`): the upstream gradient reaches the op in Y's dtype, already rounded, while the reference receives it
unrounded, so float32 parameter gradients cannot be compared at float32 precision. Also out of scope: inputs with
more than two dimensions (the op flattens `(..., H)` to `(BT, H)` first), float64 inputs, non-finite values, H larger
than the kernel's maximum block size (65536), double backward, the `nn.Module` wrapper `LigerLayerNorm`, other implementations of the op (`liger_kernel/ops/cutile`,
`liger_kernel/ops/backends`, implementations selected through `LIGER_KERNEL_IMPL`).

## How gradients flow
Gradients flow to `X`, `W` and `B` (each that requires grad). With upstream gradient G (shape (BT, H)), they are the
gradients of `sum_ij G[i, j] * Y[i, j]`:

    dB[j]    = sum_i G[i, j]
    dW[j]    = sum_i G[i, j] * xhat_ij
    dX[i, j] = rstd_i * ( g_ij - (1/H) sum_k g_ik - xhat_ij * (1/H) sum_k g_ik * xhat_ik ),   g_ij = G[i, j] * W[j],
               rstd_i = 1 / sqrt(var_i + eps)

`X.grad` has X's dtype; `W.grad` and `B.grad` have the parameters' dtype. Side effects: none; the op does not modify
`X`, `W`, `B` or the upstream gradient.

## Reference (oracle)
`task/reference.py: reference(X, W, B, eps=1e-6)` has the same signature and output as `kernel(...)` and is plain
PyTorch, differentiable through autograd. Evaluated with float64 inputs (every floating input cast to float64), its
value and its autograd gradients with respect to `X`, `W` and `B` are the trusted ground truth. `reference()` returns
the inputs' (promoted) floating dtype, so compare values, not dtypes. The comparison rule is in `oracle/tolerances.py`.
