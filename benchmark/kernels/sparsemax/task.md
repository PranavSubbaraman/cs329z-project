# Kernel `sparsemax`: sparsemax (Liger-Kernel `LigerSparsemaxFunction`)

Sparsemax (Martins & Astudillo, 2016) maps a score vector to a probability vector that can contain exact zeros: the
Euclidean projection of the scores onto the probability simplex. Liger-Kernel applies it along one dimension of a
tensor with Triton kernels. Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## What the op computes

The op works independently on every 1-D slice `z` (length `n`) of `input` along `dim`:

    sparsemax(z) = argmin_{p >= 0, sum_i p_i = 1} || p - z ||^2,     p_i = max(z_i - tau(z), 0),

where `tau(z)` is the unique threshold with `sum_i max(z_i - tau, 0) = 1`. With the entries sorted in decreasing
order, `z_(1) >= z_(2) >= ... >= z_(n)`:

    k(z)   = max { j in 1..n : 1 + j * z_(j) > z_(1) + ... + z_(j) }
    tau(z) = (z_(1) + ... + z_(k) - 1) / k

Every output slice is non-negative and sums to 1; for `n = 1` the output is 1.

## Entry point and implementation

- `task/entry.py`: `kernel(input, dim=-1)` calls `liger_kernel.transformers.functional.liger_sparsemax(input, dim=dim)`,
  which calls `LigerSparsemaxFunction.apply(input, dim)`.
- `liger/src/liger_kernel/ops/sparsemax.py`: the Triton kernels `_sparsemax_forward_kernel` and
  `_sparsemax_backward_kernel`, their host functions `_sparsemax_forward` / `_sparsemax_backward`, and the autograd
  Function `LigerSparsemaxFunction`, whose forward and backward are wrapped by `ensure_contiguous`
  (`liger/src/liger_kernel/ops/utils.py`, which also holds `calculate_settings`, the block-size choice).
- `liger/src/liger_kernel/transformers/sparsemax.py` (module `LigerSparsemax`) is a thin wrapper around the Function.
- `liger_kernel.ops` re-exports the Function. On CPU and CUDA it is the one in `ops/sparsemax.py`.

## Arguments

| argument | shape | dtype | domain | differentiable |
|----------|-------|-------|--------|----------------|
| `input`  | any shape with `ndim >= 1`, every dimension >= 1; `n = input.shape[dim]` with `1 <= n <= 65536` | float32, bfloat16 or float16 | any finite values | yes |
| `dim`    | python int | | `-ndim <= dim < ndim` (default -1) | |

Tensors are passed to the op as given (contiguous tensors, transposed views and other strided views are all valid);
the op does not modify `input`.

## Outputs and gradients

One tensor with `input`'s shape, dtype and device. Backward takes an upstream gradient `g` of the output's shape and
dtype (any finite values; see Scope for bfloat16/float16) and returns `input.grad` with `input`'s dtype. For one slice, with support
`S = {i : p_i > 0}`:

    d L / d z_i = g_i - (1/|S|) * sum_{j in S} g_j      for i in S,        0 otherwise.

This is the derivative of `p` wherever `p` is differentiable. Where an entry sits exactly at the threshold
(`z_i = tau`, so `p_i = 0`), that entry counts as outside the support (the one-sided derivative that
`task/reference.py`'s autograd gives). The gradient with respect to `input` is defined as the float64 autograd
gradient of `task/reference.py` (see Oracle).

## Scope

In scope:
- every shape and `dim` allowed above (`n` need not be a power of 2; `n = 1` included), any number of slices;
- float32, bfloat16 and float16 inputs, with any finite values;
- contiguous or strided inputs, and any finite upstream gradient (contiguous or strided). For bfloat16/float16
  inputs the upstream values must be exactly representable in that dtype (the reference is evaluated with the
  upstream values exactly as given).

Out of scope:
- float64 inputs, non-finite values (inf/NaN), empty tensors (a dimension of size 0), and 0-dim tensors;
- inputs with an entry that lies within float32 rounding of the threshold without being exactly on it:
  `0 < |z_i - tau(z)| <= 2^-22 * max(1, z_(1) - z_(n))` in some slice (the derivative jumps there, and an implementation
  that decides the support in float32 cannot tell which side the entry is on). Exact ties `z_i = tau` stay in scope.
  `reference()` raises ValueError for such inputs;
- `n > 65536` (the op raises RuntimeError: "Cannot launch Triton kernel ...");
- double backward; other devices' implementations (`liger_kernel/ops/backends/_ascend`) and the cuTile implementation
  (`liger_kernel/ops/cutile`).

## Oracle

`task/reference.py` defines `reference()`, with the same signature and output structure as `kernel()`: a plain-PyTorch
implementation of the math above. Its autograd evaluated in float64 (`input` cast to float64) is the trusted oracle
for the output and for the gradient with respect to `input`. Results in every dtype (float32 included) are judged
against it with the oracle's dtype-aware tolerance rule (the same rule for every task; it is documented with the
oracle helpers). `scratch/` is writable.
