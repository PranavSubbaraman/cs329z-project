# Run `f6a2c8e9db8f`: Static review, multi-claim on `group_norm@f8546cd2`

[All runs](README.md) · [raw JSON trace](../traces/f6a2c8e9db8f.json) · run record in `results/multi/runs.jsonl`

| | |
|---|---|
| Instance | `group_norm@f8546cd2` (E9, buggy side; precision) |
| Condition | Static review, multi-claim (`static_multi`) |
| Experiment tag / run index | `multi` / 0 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | detection |
| Localized | no |
| Tool calls / wall s / exec s | 9 / 114.5 / 0.0 |
| Cost (USD) | 0.213439 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/group_norm.py"}
```

Output:

```
liger/src/liger_kernel/ops/group_norm.py (lines 1-313 of 313)
    1  import operator
    2  
    3  import torch
    4  import triton
    5  import triton.language as tl
    6  
    7  from liger_kernel.ops.utils import compare_version
    8  from liger_kernel.ops.utils import ensure_contiguous
    9  from liger_kernel.utils import infer_device
   10  from liger_kernel.utils import is_npu_available
   11  
   12  if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
   13      try:
   14          # typical import path with dispatch available
   15          from triton.language.extra.libdevice import rsqrt
   16      except ModuleNotFoundError:
   17          # for working with NGC containers
   18          from triton.language.extra.cuda.libdevice import rsqrt
   19  else:
   20      from triton.language.math import rsqrt
   21  
   22  if infer_device() == "npu":
   23      MAX_FUSED_SIZE = 16384  # 8192
   24  else:
   25      MAX_FUSED_SIZE = 65536
   26  
   27  
   28  @triton.jit
   29  def _group_norm_forward_kernel(
   30      Y_ptr,  # pointer to output, shape (n_rows, n_groups, hidden_size)
   31      Y_row_stride,  # stride of each row in output
   32      Y_col_stride,  # stride of each column in output
   33      X_ptr,  # pointer to input, shape (n_rows, n_groups, hidden_size)
   34      X_row_stride,  # stride of each row in input
   35      X_col_stride,  # stride of each column in input
   36      Mean_ptr,  # pointer to mean, shape (n_rows, n_groups)
   37      Mean_row_stride,  # stride of each row in mean
   38      Mean_col_stride,  # stride of each column in mean
   39      RSTD_ptr,  # pointer to rstd, shape (n_rows, n_groups)
[... shortened: 274 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 17 s)

```json
{"path": "oracle/tolerances.py"}
```

Output:

```
oracle/tolerances.py (lines 1-87 of 87)
    1  """Tolerance rule used by every comparison in the oracle (grad_compare, properties, conformance, replay).
    2  
    3  THE RULE. A kernel result T (an output or an input gradient, in the kernel's native dtype d) is compared with the
    4  float64 reference R evaluated on exactly the same input values. It passes iff
    5  
    6      max|T - R|  <=  c_out * u(d) * max|R|                  (1) rounding of the stored result to dtype d
    7                    + c_acc * u32 * log2(2n) * max|R|        (2) float32 accumulation over reductions of length n
    8                    + K * max|R32 - R|                       (3) data-dependent floor: the error of the same
    9                                                                 reference evaluated in float32
   10                    + c_out * eta(d) * sqrt(n)               (4) underflow: eta(d) = smallest positive subnormal of d
   11  
   12    * u(d) is the unit roundoff of d: float32 2^-24, bfloat16 2^-8, float16 2^-11 (float64: 2^-53).
   13    * n is the reduction size, bounded by the largest dimension of any tensor argument (every reduction in these
   14      ops runs along one tensor dimension).
   15    * R32 is the reference evaluated with every floating input cast to float32. Term (3) scales automatically
   16      with conditioning and with reduction size. When R is tiny only because O(1) terms cancel, R32 carries an
   17      absolute error of order u32 times those terms, so the comparison gets a meaningful absolute floor.
   18      When R is exactly 0 and R32 is exactly 0 (e.g. a gradient that is identically zero), the rule allows no error.
   19    * Term (4) is the absolute part of the IEEE rounding model |fl(x) - x| <= u|x| + eta/2, accumulated over up to n
   20      terms. It matters only for float16, whose results near 1e-5 are subnormal (eta = 2^-24); for bfloat16 and
   21      float32 eta is below 1e-38, so the term is negligible. It was added after calibration found float16 false alarms
   22      on a fixed commit (see PREREGISTRATION.md, Deviations).
   23    * Identically-zero outputs: when an *output* (not a gradient) is exactly 0 in both the float64 and the float32
   24      reference (e.g. a single-class loss), relative error is undefined and term (3) is 0 by algebraic luck. Only
   25      then, the allowed error is c_acc * u32 * log2(2n) * max(1, max|input|): float32 accumulation over operands of the
   26      inputs' magnitude. Gradients never get this floor, so an exactly-zero gradient must still be exactly zero (e.g.
   27      at ties). Added after the preliminary random run hit it (PREREGISTRATION.md, Deviations).
   28    * Constants: c_out = 4, c_acc = 4, K = 8. They were frozen in PREREGISTRATION.md after calibration on the fixed
   29      commits only.
   30  
   31  What this encodes is the mixed-precision contract of training kernels: low-precision inputs are exact values;
   32  arithmetic runs in float32; low-precision rounding is allowed only when a result is stored in a low-precision
   33  tensor (term 1). A kernel that rounds an intermediate (for example, logits) to the input dtype is outside this
   34  contract. Its error then exceeds terms (1)-(3) once the rounding is amplified by the computation.
   35  
   36  Errors are measured with the max norm over the whole tensor, normalized by max|R|, not elementwise. One badly
   37  wrong element anywhere fails the comparison, and correctly-rounded tiny elements do not.
   38  """
   39  
[... shortened: 48 more lines; full output in the JSON trace]
```

### 3. `read_file` (t = 17 s)

```json
{"path": "oracle/inputs.py"}
```

Output:

```
oracle/inputs.py (lines 1-226 of 226)
    1  """Input specs: a JSON-serializable description of one concrete call, turned into tensors.
    2  
    3  The same spec format is used by the agent (counterexamples), by Z3-derived assignments, by random testing and by
    4  replay, so a counterexample from any source can be re-run anywhere.
    5  
    6      spec = {
    7        "tensors": {
    8          "<arg>": {
    9            "shape": [4, 8],
   10            "dtype": "float32" | "bfloat16" | "float16" | "float64" | "int64",
   11            "init": {...},                       # how values are drawn (below); default randn
   12            "edits": [{...}, ...],               # optional exact overrides applied after init (below)
   13            "requires_grad": true | false,       # default: the argument's differentiability (oracle.spaces)
   14            "layout": "contiguous" | "transposed" | "row_strided:K" | "col_strided:K" | "offset:K"
   15          }, ...
   16        },
   17        "kwargs": {"reduction": "sum", ...},     # non-tensor arguments, passed through unchanged
   18        "upstream": {...},                       # gradient fed to backward (below); default ones
   19        "seed": 0
   20      }
   21  
   22  init kinds (values are generated in float64 on the CPU, then rounded to the tensor's dtype):
   23    {"kind": "randn", "mean": 0, "std": 1}        {"kind": "uniform", "low": 0, "high": 1}
   24    {"kind": "softmax", "std": 1}  softmax over the last dim of randn*std      {"kind": "log_softmax", "std": 1}
   25    {"kind": "constant", "value": c}              {"kind": "values", "values": <nested list>}
   26    {"kind": "copy", "from": "<other arg>"}       same values as another (already built) tensor
   27    {"kind": "randint", "low": 0, "high": N, "ignore_frac": f, "ignore_index": v}   (integer tensors)
   28  edits (applied in order):
   29    {"index": [i, j], "value": v}                 one element
   30    {"index": [i, j], "from": "<arg>"}            copy one element from another tensor
   31    {"rows": [r0, r1, ...], "value": v | "from": "<arg>"}      whole rows
   32    {"cols": [c0, c1], "value": v | "from": "<arg>"}           column range [c0, c1)
   33  upstream kinds:
   34    {"kind": "ones"}   {"kind": "scalar", "value": g}   {"kind": "randn", "std": 1}   {"kind": "values", "values": [...]}
   35    optional "layout": "contiguous" | "strided" (non-scalar upstream only)
   36  
   37  Reference inputs are made from the kernel's native-dtype tensors, so the reference sees exactly the values the kernel sees.
   38  """
   39  
[... shortened: 187 more lines; full output in the JSON trace]
```

### 4. `read_file` (t = 32 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "start_line": 1, "end_line": 100}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 1-100 of 168)
    1  """
    2  This file incorporates code from Unsloth licensed under the Apache License, Version 2.0.
    3  See the original Unsloth repository at https://github.com/unslothai/unsloth.
    4  
    5  The following line
    6  https://github.com/linkedin/Liger-Kernel/blob/7382a8761f9af679482b968f9348013d933947c7/src/liger_kernel/ops/utils.py#L23
    7  is based on code from Unsloth, located at:
    8  https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43
    9  
   10  Modifications made by Yanning Chen, 2024.
   11  """
   12  
   13  import functools
   14  import importlib
   15  import operator
   16  
   17  from contextlib import contextmanager
   18  from typing import Callable
   19  
   20  import torch
   21  import triton
   22  import triton.language as tl
   23  
   24  from packaging.version import Version
   25  
   26  from liger_kernel.utils import infer_device
   27  
   28  
   29  def is_hip() -> bool:
   30      return torch.version.hip is not None
   31  
   32  
   33  @contextmanager
   34  def device_context(device):
   35      device = torch.device(device)
   36      backend = getattr(torch, device.type, None)
   37      if backend is not None and hasattr(backend, "device"):
   38          with backend.device(device):
   39              yield
[... shortened: 61 more lines; full output in the JSON trace]
```

### 5. `read_file` (t = 32 s)

```json
{"path": "task/entry.py"}
```

Output:

```
task/entry.py (lines 1-47 of 47)
    1  """Entry point under test. Same signature and outputs as reference.reference()."""
    2  
    3  import os
    4  
    5  import triton
    6  import triton.language as tl
    7  
    8  
    9  def kernel(X, W, B, num_channels, num_groups, eps=1e-6):
   10      import liger_kernel.ops.group_norm as op
   11      from liger_kernel.transformers.functional import liger_group_norm
   12  
   13      _cpu_interpreter_compat(op)
   14      return liger_group_norm(X, W, B, num_channels, num_groups, eps)
   15  
   16  
   17  # ---------------------------------------------------------------------------------------------------------------------
   18  # CPU interpreter compatibility (TRITON_INTERPRET=1 only; nothing happens on GPU). No Liger source is changed.
   19  # The Triton CPU interpreter (triton 3.9) differs from compiled Triton in two ways that stop this op from running:
   20  #   1. a Python-float kernel argument (`eps`) reaches the kernel as a plain float, so `eps.to(tl.float32)` raises
   21  #      AttributeError; compiled Triton passes it as an fp32 scalar, and so does this patch;
   22  #   2. `triton.language.extra.libdevice.rsqrt` is a stub whose body returns None under the interpreter; the op
   23  #      module's `rsqrt` is pointed at `tl.math.rsqrt`, which the interpreter implements (1/sqrt in the argument dtype).
   24  # ---------------------------------------------------------------------------------------------------------------------
   25  @triton.jit
   26  def _interp_rsqrt(x):
   27      return tl.math.rsqrt(x)
   28  
   29  
   30  def _cpu_interpreter_compat(op_module):
   31      if os.environ.get("TRITON_INTERPRET", "0") != "1" or getattr(op_module, "_kv_interp_compat", False):
   32          return
   33      import numpy as np
   34      from triton.runtime import interpreter as interp
   35  
   36      if not getattr(interp._implicit_cvt, "_float_shim", False):
   37          orig = interp._implicit_cvt
   38  
   39          def _implicit_cvt(arg):
[... shortened: 8 more lines; full output in the JSON trace]
```

### 6. `read_file` (t = 49 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 1, "end_line": 40}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 1-40 of 586)
    1  from dataclasses import dataclass
    2  from typing import Optional
    3  
    4  import torch
    5  
    6  from liger_kernel.ops import LigerAttnResFunction
    7  from liger_kernel.ops import LigerCrossEntropyFunction
    8  from liger_kernel.ops import LigerDyTFunction
    9  from liger_kernel.ops import LigerFusedAddRMSNormFunction
   10  from liger_kernel.ops import LigerFusedLinearCrossEntropyFunction
   11  from liger_kernel.ops import LigerFusedLinearJSDFunction
   12  from liger_kernel.ops import LigerFusedLinearKLDivFunction
   13  from liger_kernel.ops import LigerFusedLinearScaledCrossEntropyTPFunction
   14  from liger_kernel.ops import LigerFusedNeighborhoodAttentionFunction
   15  from liger_kernel.ops import LigerGELUMulFunction
   16  from liger_kernel.ops import LigerGroupNormFunction
   17  from liger_kernel.ops import LigerJSDFunction
   18  from liger_kernel.ops import LigerKLDivLossFunction
   19  from liger_kernel.ops import LigerLayerNormFunction
   20  from liger_kernel.ops import LigerMHCCoeffsFunction
   21  from liger_kernel.ops import LigerMHCPostResFunction
   22  from liger_kernel.ops import LigerMHCPreFunction
   23  from liger_kernel.ops import LigerModulatedRMSNormFunction
   24  from liger_kernel.ops import LigerMultiTokenAttentionFunction
   25  from liger_kernel.ops import LigerPolyNormFunction
   26  from liger_kernel.ops import LigerQwen2VLMRopeFunction
   27  from liger_kernel.ops import LigerReLUSquaredFunction
   28  from liger_kernel.ops import LigerRMSNormFunction
   29  from liger_kernel.ops import LigerRopeFunction
   30  from liger_kernel.ops import LigerSiLUMulFunction
   31  from liger_kernel.ops import LigerSoftmaxFunction
   32  from liger_kernel.ops import LigerSparsemaxFunction
   33  from liger_kernel.ops import LigerTVDLossFunction
   34  from liger_kernel.ops import fused_linear_score_centering
   35  
   36  
   37  @dataclass
   38  class CrossEntropyOutput:
   39      loss: torch.Tensor
[... shortened: 1 more lines; full output in the JSON trace]
```

### 7. `read_file` (t = 49 s)

```json
{"path": "task/reference.py"}
```

Output:

```
task/reference.py (lines 1-25 of 25)
    1  """Plain-PyTorch reference for the group-norm op described in task.md.
    2  
    3  Same signature and output structure as entry.kernel(). Differentiable with respect to X, W and B through ordinary
    4  autograd. All arithmetic runs in the (promoted) dtype of the inputs, so float64 inputs give a float64 result and float64
    5  gradients; that float64 autograd is the trusted oracle.
    6  """
    7  
    8  import torch
    9  
   10  
   11  def reference(X, W, B, num_channels, num_groups, eps=1e-6):
   12      if X.dim() < 3 or X.shape[1] != num_channels:
   13          raise ValueError(f"X must have shape (N, num_channels, *) with at least one trailing dimension, got {tuple(X.shape)}")
   14      if num_groups < 1 or num_channels % num_groups != 0:
   15          raise ValueError(f"num_channels ({num_channels}) must be a positive multiple of num_groups ({num_groups})")
   16      if tuple(W.shape) != (num_channels,) or tuple(B.shape) != (num_channels,):
   17          raise ValueError(f"W and B must have shape ({num_channels},), got {tuple(W.shape)} and {tuple(B.shape)}")
   18      N = X.shape[0]
   19      Xg = X.reshape(N, num_groups, -1)  # each group: its channels_per_group channels times all trailing positions
   20      mean = Xg.mean(dim=-1, keepdim=True)
   21      xc = Xg - mean
   22      var = (xc * xc).mean(dim=-1, keepdim=True)  # biased variance over the group
   23      xhat = (xc * torch.rsqrt(var + eps)).reshape(X.shape)
   24      affine_shape = (1, num_channels) + (1,) * (X.dim() - 2)
   25      return xhat * W.reshape(affine_shape) + B.reshape(affine_shape)
```

### 8. `read_file` (t = 77 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 440, "end_line": 586}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 440-586 of 586)
  440      allow_fp32: bool = False,
  441      tmax: int = 20,
  442      rms_eps: float = 1e-6,
  443      pre_eps: float = 0.0,
  444      sinkhorn_eps: float = 1e-6,
  445      post_mult: float = 2.0,
  446  ):
  447      # Convert config scalars to Python types so they are not included in the
  448      # autograd computation graph (they are not learnable parameters).
  449      return LigerMHCCoeffsFunction.apply(
  450          x,
  451          phi,
  452          b,
  453          alpha_pre,
  454          alpha_post,
  455          alpha_res,
  456          allow_fp32,
  457          int(tmax),
  458          float(rms_eps),
  459          float(pre_eps),
  460          float(sinkhorn_eps),
  461          float(post_mult),
  462      )
  463  
  464  
  465  def liger_mhc_pre(x, h_pre):
  466      return LigerMHCPreFunction.apply(x, h_pre)
  467  
  468  
  469  def liger_mhc_post_res(x, f_out, h_post, h_res):
  470      return LigerMHCPostResFunction.apply(x, f_out, h_post, h_res)
  471  
  472  
  473  def liger_mhc_apply(x, f_out, h_pre, h_post, h_res, *, return_x_in: bool = False):
  474      x_in = liger_mhc_pre(x, h_pre)
  475      x_out = liger_mhc_post_res(x, f_out, h_post, h_res)
  476      if return_x_in:
  477          return x_out, x_in
  478      return x_out
[... shortened: 108 more lines; full output in the JSON trace]
```

### 9. `submit_verdict` (t = 114 s)

(verdict below)

## Verdict

**Claim 1**

- Verdict: bug; location: `liger/src/liger_kernel/ops/group_norm.py:75`
- Evidence: The forward computes variance as E[X^2] - m^2 in fp32 instead of a centered variance. With a large mean (1000) and unit std, catastrophic cancellation gives an absolute variance error of about 0.06, which is a few percent relative error. The result can even be negative. rstd, Y and all gradients are then wrong beyond the tolerance, while the float32 centered reference stays accurate.
- Counterexample spec:

```json
{
  "tensors": {
    "X": {
      "shape": [2, 4, 64],
      "dtype": "float32",
      "init": {"kind": "randn", "mean": 1000, "std": 1},
      "requires_grad": true
    },
    "W": {"shape": [4], "dtype": "float32", "init": {"kind": "randn"}, "requires_grad": true},
    "B": {"shape": [4], "dtype": "float32", "init": {"kind": "randn"}, "requires_grad": true}
  },
  "kwargs": {"num_channels": 4, "num_groups": 2, "eps": 1e-06},
  "upstream": {"kind": "randn"},
  "seed": 0
}
```

**Claim 2**

- Verdict: bug; location: `liger/src/liger_kernel/ops/group_norm.py:257`
- Evidence: For float16 X, triton_dtype is set to tl.bfloat16. The per-program dW and dB partial sums are cast to bfloat16 (lines 176-177) and atomically added into float16 DW and DB buffers. bfloat16 has 8 mantissa bits, so each addend carries up to 2^-9 relative error. That is above the float16 tolerance, and the dtype mismatch against the fp16 pointer may corrupt the values further.
- Counterexample spec:

```json
{
  "tensors": {
    "X": {"shape": [4, 4, 16], "dtype": "float16", "init": {"kind": "randn"}, "requires_grad": true},
    "W": {"shape": [4], "dtype": "float16", "init": {"kind": "randn"}, "requires_grad": true},
    "B": {"shape": [4], "dtype": "float16", "init": {"kind": "randn"}, "requires_grad": true}
  },
  "kwargs": {"num_channels": 4, "num_groups": 2, "eps": 1e-06},
  "upstream": {"kind": "randn"},
  "seed": 1
}
```

**Claim 3**

- Verdict: bug; location: `liger/src/liger_kernel/ops/group_norm.py:70`
- Evidence: In the forward, X is loaded in fp16 and X*X and tl.sum are computed in fp16 with no upcast to fp32. For |x| of a few hundred, X*X exceeds 65504 and overflows to inf. That makes rstd 0 or NaN, while the exact output is finite and representable. The backward likewise computes X - mean and x_hat in fp16 because Mean and RSTD are stored as fp16.
- Counterexample spec:

```json
{
  "tensors": {
    "X": {"shape": [2, 4, 16], "dtype": "float16", "init": {"kind": "randn", "std": 300}, "requires_grad": true},
    "W": {"shape": [4], "dtype": "float16", "init": {"kind": "randn"}, "requires_grad": true},
    "B": {"shape": [4], "dtype": "float16", "init": {"kind": "randn"}, "requires_grad": true}
  },
  "kwargs": {"num_channels": 4, "num_groups": 2, "eps": 1e-06},
  "upstream": {"kind": "randn"},
  "seed": 2
}
```

## Score (harness side)

- Claim 1: replays = True, localized = False
- Claim 2: replays = True, localized = False
- Claim 3: replays = True, localized = False
- Outcome: **detection**; localized: False
