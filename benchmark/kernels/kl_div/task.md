# Kernel `kl_div`: KL-divergence loss (Liger-Kernel `LigerKLDivLossFunction`)

Liger-Kernel's Triton KL-divergence loss, the counterpart of `torch.nn.functional.kl_div`: compares predictions
`input` (log-probabilities, e.g. a student model's) with a target distribution `target` (e.g. a teacher's), row by
row. Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## What the op computes

`input` and `target` have shape `(BT, V)` (BT rows, V columns, e.g. vocabulary). Per element, with `x = input`,
`t = target`:

    log_target=False:  l[i, j] = t[i, j] * (log(max(t[i, j], eps)) - x[i, j])      (t is a probability)
    log_target=True:   l[i, j] = exp(t[i, j]) * (t[i, j] - x[i, j])                (t is a log-probability)

With `log_target=False` and `t > eps` everywhere this is the pointwise term of `torch.nn.functional.kl_div`; `eps`
only replaces `log(t)` by `log(eps)` where `t < eps` (where `t = 0` the term is 0).

| `reduction`   | loss                     | loss shape |
|---------------|--------------------------|------------|
| `"none"`      | `L[i, j] = l[i, j]`      | `(BT, V)`  |
| `"sum"`       | `sum_ij l[i, j]`         | `()`       |
| `"mean"`      | `sum_ij l[i, j] / (BT*V)`| `()`       |
| `"batchmean"` | `sum_ij l[i, j] / BT`    | `()`       |

When the rows of `exp(x)` and of the target are probability distributions, the `"batchmean"` loss is the mean over
rows of `KL(target_i || exp(x_i))`. The op itself is elementwise followed by the reduction: rows need not be
normalized.

## Entry point and implementation

- `task/entry.py`: `kernel(input, target, reduction="batchmean", log_target=False, eps=1e-10)` calls
  `liger_kernel.transformers.functional.liger_kl_div` with keyword arguments (its own default reduction is `"mean"`,
  so the entry always passes `reduction`). That calls `LigerKLDivLossFunction.apply(input, target, reduction,
  log_target, eps)`.
- `liger/src/liger_kernel/ops/kl_div.py`: the Triton kernels `_kldiv_kernel_forward` and `_kldiv_kernel_backward`,
  their launchers `kldiv_forward_triton` / `kldiv_backward_triton`, and the autograd Function
  `LigerKLDivLossFunction`, whose forward and backward are wrapped by `ensure_contiguous`
  (`liger/src/liger_kernel/ops/utils.py`).
- `liger/src/liger_kernel/transformers/kl_div.py` (module `LigerKLDIVLoss`) is a thin wrapper around the Function.
- `liger_kernel.ops` re-exports the Function. On CPU and CUDA it is the one in `ops/kl_div.py`.

## Arguments

| argument     | shape                      | dtype                                    | domain | differentiable |
|--------------|----------------------------|------------------------------------------|--------|----------------|
| `input`      | `(BT, V)`, BT >= 1, V >= 1 | float32, bfloat16 or float16             | any finite values (typically log-probabilities) | yes |
| `target`     | same shape as `input`      | float32, bfloat16 or float16 | `log_target=False`: finite values >= 0 (probabilities; 0 allowed); `log_target=True`: finite values <= 0 (log-probabilities) | no: constant target, `target.grad` stays None even if `target.requires_grad` |
| `reduction`  | str                        |                                          | `"none"`, `"sum"`, `"mean"`, `"batchmean"` | |
| `log_target` | bool                       |                                          | False (default) or True | |
| `eps`        | python float               |                                          | > 0 (default 1e-10) | |

Tensors are passed to the op as given (contiguous tensors, views and arbitrary strides are all valid); the op does
not modify `input` or `target`.

## Outputs and gradients

One tensor, `loss`, with the shape given in the table above. The op returns `loss` as float32 for every input
dtype. `reference()` returns its inputs' (promoted) floating dtype, so compare values, not dtypes.
Gradients flow to `input` only, and `input.grad` has `input`'s dtype:

    d l[i, j] / d x[i, j] = -t[i, j]        (log_target=False)        = -exp(t[i, j])      (log_target=True)

divided by `BT*V` for `"mean"` and by `BT` for `"batchmean"`, and multiplied by the upstream gradient. With
`reduction="none"`, backward takes an upstream gradient of shape `(BT, V)`; otherwise a scalar upstream gradient (1.0
from `loss.backward()`, or any other finite value). The gradient with respect to `input` is defined as the float64
autograd gradient of `task/reference.py` (see Oracle).

## Scope

In scope:
- all four reductions, both values of `log_target`, any `eps > 0`;
- `input` and `target` dtypes: each of float32, bfloat16 and float16, in any combination;
- contiguous or strided inputs; any BT >= 1 and V >= 1 (V need not be a power of 2 and may exceed the kernel's
  block size);
- scalar upstream gradients for reduced losses, and `(BT, V)` upstream gradients (contiguous or strided) for `"none"`.

Out of scope:
- float64 inputs, non-finite values (inf/NaN), negative probabilities (`log_target=False`), positive log-targets
  (`log_target=True`), BT = 0 or V = 0, tensors that are not 2-D;
- the legacy `size_average` / `reduce` placeholders of `liger_kl_div` (ignored by the op);
- double backward; other devices' implementations (`liger_kernel/ops/backends/_ascend`), the cuTile / CuTe DSL
  implementations (`liger_kernel/ops/cutile`, `ops/backends/_cutedsl`) and the fused linear + KL op
  (`ops/fused_linear_kl_div.py`).

## Oracle

`task/reference.py` defines `reference()`, with the same signature and output structure as `kernel()`: a plain-PyTorch
implementation of the math above. Its autograd evaluated in float64 (every floating input cast to float64) is the
trusted oracle for the loss and for the gradient with respect to `input`. Every result, the loss and `input.grad`, is
judged against it with the oracle's dtype-aware tolerance rule (the same rule for every task; it is documented with
the oracle helpers). `scratch/` is writable.
