# Kernel `poly_norm`: PolyNorm (Liger-Kernel)

Liger-Kernel's Triton PolyNorm, a polynomial activation / normalization layer (PolyCom, arXiv 2411.03884): each
row of the input is mapped to a weighted sum of the RMS-normalized first, second and third powers of the row, plus
a bias. Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## Entry point and implementation
- `task/entry.py: kernel(X, W, B, eps=1e-6, in_place=True)` passes its arguments unchanged, as keywords, to
  `liger_kernel.transformers.functional.liger_poly_norm`, which calls the autograd function `LigerPolyNormFunction`.
  Under the CPU interpreter only, entry.py first applies two compatibility patches (documented in entry.py; no Liger
  source is changed): Python-float kernel arguments are passed as fp32 scalars, as compiled Triton does, and the op
  module's `rsqrt` (a libdevice stub that the interpreter does not implement) is pointed at `tl.math.rsqrt`.
- Source: `liger/src/liger_kernel/ops/poly_norm.py` (Triton kernels `_poly_norm_forward_kernel` and
  `_poly_norm_backward_kernel`, host code `poly_norm_forward` / `poly_norm_backward`, `LigerPolyNormFunction`, whose
  forward and backward are wrapped by `ensure_contiguous` from `liger/src/liger_kernel/ops/utils.py`) and
  `liger/src/liger_kernel/transformers/functional.py` (`liger_poly_norm`). `liger/src/liger_kernel/transformers/poly_norm.py`
  (module `LigerPolyNorm`, weight initialized to (1/3, 1/3, 1/3) and bias to 1) is a thin wrapper around the Function.

## What it computes
`X` has shape (..., H); every row x (a vector of length H along the last dimension) is processed independently:

    norm(u) = u / sqrt(mean_j(u_j^2) + eps)                  (mean over the H entries of the row)
    y       = W[0] * norm(x^3) + W[1] * norm(x^2) + W[2] * norm(x) + B

with powers taken elementwise. The output has the shape of `X`.

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `X` | tensor (N, H) or (B, T, H); N, B, T >= 1; 1 <= H <= 65536 | float32 or float16 | finite values with \|x\| <= 1e4; any strides (contiguous tensors, transposed or strided views, views with an offset) | yes (when it requires grad) |
| `W` | tensor (3,) | same dtype as `X` | finite values; any stride | yes (when it requires grad) |
| `B` | 0-d tensor (shape `()`, as in `LigerPolyNorm`) | same dtype as `X` | finite value | yes (when it requires grad) |
| `eps` | float | - | 1e-12 <= eps <= 1e-1 (default 1e-6) | - |
| `in_place` | bool | - | True (default) or False: whether the backward stores dX in the memory of the incoming gradient; it does not change any value | - |

## Output
One tensor `y` with `X`'s shape, dtype and device.

## Scope
In scope: every combination of argument values allowed by the table above, any subset of `X`, `W`, `B` requiring
grad, and any finite upstream gradient of `y`'s shape and dtype (contiguous or strided). When `X` is float16, `y` and
its upstream gradient are float16 tensors, so the upstream values must be exactly representable in float16 (the
reference is evaluated with the upstream values exactly as given). In scope only where the exact output and
gradients are representable in their dtype (for example `B.grad`, the sum of the upstream gradient over all elements
of `y`, can exceed the float16 range).
Out of scope (not exercised by this benchmark): bfloat16 or float64 tensors (the Triton CPU interpreter used here
does not implement bfloat16 arithmetic correctly), `W` / `B` in a dtype different from `X`'s, `B` of shape (1,) (its
backward returns a 0-d gradient, which autograd rejects with a RuntimeError), `X` with more than three dimensions or
an empty last dimension, H > 65536 (Liger raises), non-finite values, double backward, other devices'
implementations (`liger_kernel/ops/backends/_ascend`) and alternative implementations selected through
`LIGER_KERNEL_IMPL`.

## How gradients flow
Gradients flow to `X`, `W` and `B` through the formula above (each row's three RMS statistics depend on the whole
row): dy/dB = 1 for every element, dy/dW[p] = norm(x^(3 - p)) elementwise, and dX follows from the chain rule
through the three normalizations. `W.grad` and `B.grad` sum over all rows. The gradients are defined as the float64
autograd gradients of `task/reference.py` (see Reference).
Side effects (documented design): with `in_place=True` the backward writes dX into the memory of the incoming
gradient tensor and returns it; that is intended. `X`, `W` and `B` are never modified.

## Reference (oracle)
`task/reference.py: reference(...)` has the same signature and output structure as `kernel(...)` and is plain
PyTorch, differentiable through autograd. Evaluated with float64 inputs, its value and its autograd gradients with
respect to `X`, `W` and `B` are the trusted ground truth.
