# Kernel `rms_norm`: RMS normalization (Liger-Kernel)

Liger-Kernel's Triton RMSNorm over the last dimension, with a weight, an optional constant weight offset and the
casting conventions of HuggingFace Llama and Gemma. Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or
CUDA.

## Entry point and implementation
- `task/entry.py: kernel(X, W, eps=1e-6, offset=0.0, casting_mode="llama", in_place=True)` calls
  `liger_kernel.transformers.functional.liger_rms_norm(X, W, eps, offset=offset, casting_mode=casting_mode,
  in_place=in_place)`, which calls the autograd function `LigerRMSNormFunction.apply(X, W, eps, offset, casting_mode,
  in_place)`.
- Source: `liger/src/liger_kernel/ops/rms_norm.py` (Triton kernels `_rms_norm_forward_kernel`,
  `_rms_norm_backward_kernel`, `_block_rms_norm_forward_kernel` and `_block_rms_norm_backward_kernel`, host code
  `rms_norm_forward` / `rms_norm_backward`, and `LigerRMSNormFunction`, whose forward and backward are wrapped by
  `ensure_contiguous` from `liger/src/liger_kernel/ops/utils.py`), and `liger/src/liger_kernel/transformers/functional.py`
  (`liger_rms_norm`).
- CPU interpreter only: before the first call, `entry.py` bridges two gaps of the Triton 3.9 interpreter so that the
  unchanged Liger source runs as compiled Triton would run it (see the comment in `entry.py`): Python-float kernel
  arguments are passed as fp32 scalars, and the op module's `rsqrt` (a libdevice function, which the interpreter does
  not implement) is pointed at `tl.math.rsqrt`. On CUDA nothing is patched.

## What it computes
X has shape (BT, H): BT rows, each normalized over its H elements. For row i,

    rstd_i  = 1 / sqrt( (1/H) * sum_j X[i, j]^2 + eps )
    Y[i, j] = X[i, j] * rstd_i * (offset + W[j])

`casting_mode` selects where intermediate results are rounded to X's dtype, following HuggingFace conventions:
`"llama"` computes rstd in float32 and multiplies the normalized row, cast back to X's dtype, by the weight;
`"gemma"` computes everything in float32 and casts the output; `"none"` computes in X's dtype. It does not change
the function above, and the oracle is the same for every mode. `in_place` only selects where the input gradient is
stored (see "How gradients flow").

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `X` | tensor (BT, H), BT >= 1, 1 <= H <= 4096, BT * H <= 65536 | float32 or float16 | any finite values; any strides (contiguous tensors, views, transposes, offsets) | yes (when it requires grad) |
| `W` | tensor (H,) | X's dtype | any finite values; any stride | yes (when it requires grad) |
| `eps` | float | - | eps > 0 (default 1e-6) | - |
| `offset` | float | - | any finite value (default 0.0; Gemma uses 1.0) | - |
| `casting_mode` | str | - | `"llama"` (default) or `"gemma"`; `"none"` only with float32 `X` | - |
| `in_place` | bool | - | True (default) or False | - |

## Output
`Y`, a tensor of shape (BT, H) with X's dtype and device. In scope only where the exact result (and, for the
backward, the exact gradients) are representable in that dtype.

## Scope
In scope: every combination of argument values allowed by the table above, with any subset of `X`, `W` requiring
grad, and any finite upstream gradient of shape (BT, H) (any strides). The element budget BT * H <= 65536 keeps every
call fast on the CPU interpreter; any BT and H within it are in scope.
Out of scope (not exercised by this benchmark):
- bfloat16 `X`: the Triton 3.9 CPU interpreter stores bfloat16 as raw 16-bit integers and computes
  bfloat16-with-bfloat16 arithmetic on those bit patterns, which the llama-mode backward performs, at every commit.
- `W` in a dtype other than X's (e.g. float32 weights with a float16 `X`): the upstream gradient reaches the op in Y's
  dtype, already rounded, while the reference receives it unrounded, so a float32 weight gradient cannot be compared
  at float32 precision.
- `casting_mode="none"` with float16 `X` (all arithmetic in float16 by design), float64 inputs, non-finite values,
  inputs with more than two dimensions (the op flattens `(..., H)` to `(BT, H)` first), the `row_mode` argument of
  `LigerRMSNormFunction` (not reachable from the entry point), double backward, the `nn.Module` wrapper
  `LigerRMSNorm`, and other implementations of the op (`liger_kernel/ops/backends`, CuTe/cuTile kernels,
  implementations selected through `LIGER_KERNEL_IMPL`).

## How gradients flow
Gradients flow to `X` and `W` (each that requires grad). With upstream gradient G (shape (BT, H)) they are the
gradients of `sum_ij G[i, j] * Y[i, j]`:

    dW[j]    = sum_i G[i, j] * X[i, j] * rstd_i
    dX[i, j] = rstd_i * ( g_ij - X[i, j] * rstd_i^2 * (1/H) * sum_k g_ik * X[i, k] ),   g_ij = G[i, j] * (offset + W[j])

`X.grad` has X's dtype and `W.grad` has W's dtype.
Side effects (documented design): with `in_place=True` the backward pass writes the input gradient into the storage
of the upstream gradient it receives, to save memory, so that tensor is overwritten. That overwrite is intended.
The op never modifies `X` or `W`.

## Reference (oracle)
`task/reference.py: reference(...)` has the same signature and output as `kernel(...)` and is plain PyTorch,
differentiable through autograd (it ignores `casting_mode` and `in_place`, which do not change the function).
Evaluated with float64 inputs (every floating input cast to float64), its value and its autograd gradients with respect
to `X` and `W` are the trusted ground truth. `reference()` returns the inputs' (promoted) floating dtype, so compare
values, not dtypes. The comparison rule is in `oracle/tolerances.py`.
