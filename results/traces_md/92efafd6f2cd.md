# Run `92efafd6f2cd`: Static review on `layer_norm@e064108e`

[All runs](README.md) · [raw JSON trace](../traces/92efafd6f2cd.json) · run record in `results/expansion/runs.jsonl`

| | |
|---|---|
| Instance | `layer_norm@e064108e` (E10, buggy side; precision) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion` / 2 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | detection |
| Localized | yes |
| Tool calls / wall s / exec s | 7 / 46.04 / 0.0 |
| Cost (USD) | 0.079716 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/layer_norm.py"}
```

Output:

```
liger/src/liger_kernel/ops/layer_norm.py (lines 1-320 of 320)
    1  import math
    2  import operator
    3  
    4  import torch
    5  import triton
    6  import triton.language as tl
    7  
    8  from liger_kernel.ops.utils import calculate_settings
    9  from liger_kernel.ops.utils import compare_version
   10  from liger_kernel.ops.utils import ensure_contiguous
   11  from liger_kernel.ops.utils import get_npu_core_count
   12  from liger_kernel.ops.utils import set_large_grf_mode
   13  from liger_kernel.utils import is_npu_available
   14  
   15  if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
   16      try:
   17          # typical import path with dispatch available
   18          from triton.language.extra.libdevice import rsqrt
   19      except ModuleNotFoundError:
   20          # for working with NGC containers
   21          from triton.language.extra.cuda.libdevice import rsqrt
   22  else:
   23      from triton.language.math import rsqrt
   24  
   25  
   26  @triton.jit
   27  def _layer_norm_forward_kernel(
   28      Y_ptr,  # pointer to output, shape (n_rows, n_cols)
   29      Y_row_stride,  # stride of each row in output
   30      X_ptr,  # pointer to input, shape (n_rows, n_cols)
   31      X_row_stride,  # stride of each row in input
   32      W_ptr,  # pointer to weights, shape (n_cols,)
   33      W_row_stride,  # stride of each row in weights
   34      B_ptr,  # pointer to bias, shape (n_cols,)
   35      B_row_stride,  # stride of each row in bias
   36      Mean_ptr,  # pointer to mean, shape (n_rows,)
   37      Mean_row_stride,  # stride of each row in mean
   38      RSTD_ptr,  # pointer to rstd, shape (n_rows,)
   39      RSTD_row_stride,  # stride of each row in rstd
[... shortened: 281 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 6 s)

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

### 3. `read_file` (t = 6 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "start_line": 1, "end_line": 120}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 1-120 of 165)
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
[... shortened: 81 more lines; full output in the JSON trace]
```

### 4. `list_files` (t = 17 s)

```json
{"path": "oracle"}
```

Output:

```
__init__.py  (1469 B)
compare.py  (8017 B)
conformance.py  (7732 B)
inputs.py  (10741 B)
kernels.py  (1667 B)
kernels_ext/
properties.py  (10055 B)
replay.py  (2393 B)
spaces.py  (11004 B)
symbolic.py  (39902 B)
tolerances.py  (4687 B)
z3tools.py  (2191 B)
```

### 5. `read_file` (t = 24 s)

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
    9  def kernel(X, W, B, eps=1e-6):
   10      import liger_kernel.ops.layer_norm as op
   11      from liger_kernel.transformers.functional import liger_layer_norm
   12  
   13      _cpu_interpreter_compat(op)
   14      return liger_layer_norm(X, W, B, eps)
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

### 6. `read_file` (t = 24 s)

```json
{"path": "oracle/inputs.py", "start_line": 1, "end_line": 80}
```

Output:

```
oracle/inputs.py (lines 1-80 of 226)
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
[... shortened: 41 more lines; full output in the JSON trace]
```

### 7. `submit_verdict` (t = 46 s)

(verdict below)

## Verdict

- Verdict: bug; location: `liger/src/liger_kernel/ops/layer_norm.py:78`
- Evidence: The forward kernel stores Mean and RSTD in X's dtype (layer_norm.py:78-79, with the buffers allocated at lines 190-191 as dtype=X.dtype). Y is computed from the fp32 values, so the forward output is fine. The backward kernel reloads the rounded mean and rstd (lines 140-150) and rebuilds x_hat = (x - mean_rounded) * rstd_rounded. For bf16 or fp16 inputs with a large mean relative to the std, the mean is rounded to bf16 with absolute error up to about 0.25 when the mean is near 100. With std near 1, that is an x_hat error of about 0.25. The error is a shift that is nearly constant within a row, so it does not average out. It corrupts dX through the xhat*c1 and c2 terms and dW through dy*x_hat. The resulting error is well above the 4*2^-8 + accumulation tolerance, because the oracle's rule says rounding an intermediate to the input dtype is outside the contract. I could not run anything, so this is a source-reading conclusion. I found no other defect in the kernel: masking, strides and the DW/DB reduction all look correct.
- Counterexample spec:

```json
{
  "tensors": {
    "X": {
      "shape": [8, 64],
      "dtype": "bfloat16",
      "init": {"kind": "randn", "mean": 100.2, "std": 1.0},
      "requires_grad": true
    },
    "W": {"shape": [64], "dtype": "bfloat16", "init": {"kind": "randn"}, "requires_grad": true},
    "B": {"shape": [64], "dtype": "bfloat16", "init": {"kind": "randn"}, "requires_grad": true}
  },
  "kwargs": {"eps": 1e-06},
  "upstream": {"kind": "ones"},
  "seed": 0
}
```

## Score (harness side)

- Trusted replay on this commit: reproduces = True, violations = ['grad_compare']
- Outcome: **detection**; localized: True
