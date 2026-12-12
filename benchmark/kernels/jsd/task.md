# Kernel `jsd`: generalized Jensen-Shannon divergence loss (Liger-Kernel `LigerJSDFunction`)

Liger-Kernel's Triton generalized JSD loss for distillation: compares a student distribution `Q` (given as
log-probabilities `input`) with a teacher distribution `P` (log-probabilities `target`), row by row. Tensors are on
CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## What the op computes

`input` (`X = log Q`) and `target` (`Y = log P`) have shape `(BT, V)` (BT rows, e.g. batch x sequence positions;
V columns, e.g. vocabulary). Elementwise `Q = exp(X)`, `P = exp(Y)`; for every row `i`:

    beta == 0      : d_i = sum_v P (Y - X)                                   (forward KL, KL(P || Q))
    beta == 1      : d_i = sum_v Q (X - Y)                                   (reverse KL, KL(Q || P))
    0 < beta < 1   : M = beta P + (1 - beta) Q                               (elementwise)
                     d_i = beta KL(P_i || M_i) + (1 - beta) KL(Q_i || M_i),   KL(A || B) = sum_v A (log A - log B)
    loss = (1 / N) * sum_{i kept} d_i

Row `i` is kept unless `shift_labels` is given and `shift_labels[i] == ignore_index` (every row is kept when
`shift_labels` is None). `N` is the number of kept rows; if `N == 0` the loss is 0 and the gradient is 0. The
endpoints are exact switches: at exactly 0 and exactly 1 the op uses the KL formulas above. The op is elementwise
followed by row sums, so the rows of `exp(X)` and `exp(Y)` need not be normalized.

## Entry point and implementation

- `task/entry.py`: `kernel(input, target, shift_labels=None, beta=0.5, ignore_index=-100)` calls
  `liger_kernel.transformers.functional.liger_jsd` with keyword arguments, which calls
  `LigerJSDFunction.apply(input, target, shift_labels, beta, ignore_index, None, None)` (the last two select the
  backend implementation; None means automatic).
- `liger/src/liger_kernel/ops/jsd.py`: the Triton kernel `_jsd_kernel`, the host functions `jsd_forward` /
  `jsd_backward`, and the autograd Function `LigerJSDFunction`, whose forward and backward are wrapped by
  `ensure_contiguous` (`liger/src/liger_kernel/ops/utils.py`). The forward pass computes the loss and the gradient
  with respect to `input` together; backward scales the stored gradient by the upstream gradient.
- The per-element loss + gradient primitive `jsd_loss_and_grad` is called through the backend dispatcher
  (`liger/src/liger_kernel/backends/`, op locations declared in `liger/src/liger_kernel/functional.py`). Triton impl:
  `liger/src/liger_kernel/ops/backends/_triton/jsd.py` (launches `_jsd_kernel`). The CuTe DSL / cuTile impls
  (`ops/backends/_cutedsl/`, `ops/backends/_cutile/`) need CUDA packages; without them the dispatcher uses Triton.
- `liger/src/liger_kernel/transformers/jsd.py` (module `LigerJSD`) is a thin wrapper around the Function.

## Arguments

| argument       | shape                      | dtype                        | domain | differentiable |
|----------------|----------------------------|------------------------------|--------|----------------|
| `input`        | `(BT, V)`, BT >= 1, V >= 1 | float32, bfloat16 or float16 | finite values <= 0 (log-probabilities) | yes |
| `target`       | same shape as `input`      | same dtype as `input`        | finite values <= 0 (log-probabilities) | no: constant target, `target.grad` stays None even if `target.requires_grad` |
| `shift_labels` | `(BT,)` or None            | int64                        | each entry in [0, V-1] or equal to `ignore_index` | no |
| `beta`         | python float               |                              | [0, 1], endpoints included (default 0.5) | |
| `ignore_index` | python int                 |                              | any integer (default -100; may coincide with a vocabulary id) | |

Tensors are passed to the op as given (contiguous tensors, views and arbitrary strides are all valid); the op does not
modify `input`, `target` or `shift_labels`.

## Outputs and gradients

One 0-dim tensor, `loss`, with `input`'s dtype. `loss.backward(g)` for any finite scalar `g` (1.0 from
`loss.backward()`) fills `input.grad` (same shape and dtype as `input`, scaled by `g`); ignored rows get zero gradient
and nothing flows to `target`. Per element of a kept row:

    beta == 0    : d loss / d X = -P / N
    beta == 1    : d loss / d X = Q (X - Y + 1) / N
    0 < beta < 1 : d loss / d X = (1 - beta) Q (X - log M) / N

The gradient with respect to `input` is defined as the float64 autograd gradient of `task/reference.py` (see Oracle).

## Scope

In scope:
- every combination of the arguments above: beta = 0, beta = 1 and interior values; `shift_labels` None, partly
  ignored or all ignored; any `ignore_index`;
- float32, bfloat16 and float16 (input and target of the same dtype), with any finite values <= 0;
- contiguous or strided inputs; any BT >= 1 and V >= 1 (V need not be a power of 2 and may exceed the kernel's block
  size);
- any finite scalar upstream gradient.

Out of scope:
- float64 inputs, `input` and `target` of different dtypes, non-finite input values (inf/NaN in `input` or `target`), positive input values, BT = 0 or
  V = 0, tensors that are not 2-D, non-int64 `shift_labels`;
- double backward; explicit backend selection (the last two arguments of the Function, not exposed by the entry
  point); other devices' implementations (`liger_kernel/ops/backends/_ascend`); the fused linear + JSD op
  (`ops/fused_linear_jsd.py`) and the chunked JSD loss (`liger_kernel/chunked_loss/jsd_loss.py`).

## Oracle

`task/reference.py` defines `reference()`, with the same signature and output structure as `kernel()`: a plain-PyTorch
implementation of the math above. Its autograd evaluated in float64 (every floating input cast to float64,
`shift_labels` unchanged) is the trusted oracle for the loss and for the gradient with respect to `input`. Results
in every dtype (float32 included) are judged against it with the oracle's dtype-aware tolerance rule (the same rule
for every task; it is documented with the oracle helpers). `scratch/` is writable.
