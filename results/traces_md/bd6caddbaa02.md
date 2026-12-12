# Run `bd6caddbaa02`: Static review on `poly_norm@6ce504c3`

[All runs](README.md) · [raw JSON trace](../traces/bd6caddbaa02.json) · run record in `results/expansion/runs.jsonl`

| | |
|---|---|
| Instance | `poly_norm@6ce504c3` (E7, fixed side; overflow) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion` / 0 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | no_bug |
| Outcome (trusted replay) | correct no-bug |
| Tool calls / wall s / exec s | 15 / 147.18 / 0.0 |
| Cost (USD) | 0.268303 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/poly_norm.py"}
```

Output:

```
liger/src/liger_kernel/ops/poly_norm.py (lines 1-387 of 387)
    1  import operator
    2  
    3  import torch
    4  import triton
    5  import triton.language as tl
    6  
    7  from liger_kernel.ops.utils import calculate_settings
    8  from liger_kernel.ops.utils import compare_version
    9  from liger_kernel.ops.utils import ensure_contiguous
   10  from liger_kernel.ops.utils import get_npu_core_count
   11  from liger_kernel.ops.utils import set_large_grf_mode
   12  from liger_kernel.utils import is_npu_available
   13  
   14  if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
   15      try:
   16          from triton.language.extra.libdevice import rsqrt
   17      except ModuleNotFoundError:
   18          from triton.language.extra.cuda.libdevice import rsqrt
   19  else:
   20      from triton.language.math import rsqrt
   21  
   22  
   23  @triton.jit
   24  def _poly_norm_forward_kernel(
   25      Y_ptr,
   26      Y_row_stride,
   27      X_ptr,
   28      X_row_stride,
   29      W_ptr,  # weight: [3] for [w0, w1, w2]
   30      B_ptr,  # bias: scalar
   31      RSTD_ptr,  # cache rstd for backward: shape (n_rows, 3)
   32      RSTD_row_stride,
   33      n_cols,
   34      eps,
   35      BLOCK_SIZE: tl.constexpr,
   36  ):
   37      """
   38      PolyNorm formula:
   39          y = w₀·norm(x³) + w₁·norm(x²) + w₂·norm(x) + b
[... shortened: 348 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 1 s)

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
    9  def kernel(X, W, B, eps=1e-6, in_place=True):
   10      import liger_kernel.ops.poly_norm as op
   11      from liger_kernel.transformers.functional import liger_poly_norm
   12  
   13      _cpu_interpreter_compat(op)
   14      return liger_poly_norm(X, W, B, eps=eps, in_place=in_place)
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

### 3. `bash` (t = 10 s)


Output:

```
{"error": "unknown tool bash"}
```

### 4. `read_file` (t = 10 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "end_line": 120}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 1-120 of 168)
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

### 5. `list_files` (t = 10 s)

```json
{"path": "task"}
```

Output:

```
entry.py  (2078 B)
kernel_name.txt  (10 B)
reference.py  (986 B)
task.md  (4844 B)
```

### 6. `read_file` (t = 19 s)

```json
{"path": "task/reference.py"}
```

Output:

```
task/reference.py (lines 1-23 of 23)
    1  """Plain-PyTorch reference for the PolyNorm op described in task.md.
    2  
    3  Same signature and output structure as entry.kernel(). Differentiable with respect to `X`, `W` and `B` through
    4  ordinary autograd. Arithmetic runs in the promoted dtype of the inputs, so float64 inputs give a float64 result and
    5  float64 gradients.
    6  """
    7  
    8  import torch
    9  
   10  
   11  def _norm(u, eps):
   12      return u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + eps)
   13  
   14  
   15  def reference(X, W, B, eps=1e-6, in_place=True):
   16      del in_place  # only selects where the backward stores dX; no effect on values
   17      if W.shape != (3,):
   18          raise ValueError(f"W must have shape (3,), got {tuple(W.shape)}")
   19      if B.dim() != 0:
   20          raise ValueError(f"B must be a 0-d tensor, got shape {tuple(B.shape)}")
   21      if X.dim() < 1 or X.shape[-1] < 1:
   22          raise ValueError(f"X must have a non-empty last dimension, got shape {tuple(X.shape)}")
   23      return W[0] * _norm(X * X * X, eps) + W[1] * _norm(X * X, eps) + W[2] * _norm(X, eps) + B
```

### 7. `list_files` (t = 19 s)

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

### 8. `read_file` (t = 19 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 1, "end_line": 60}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 1-60 of 586)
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
[... shortened: 21 more lines; full output in the JSON trace]
```

### 9. `read_file` (t = 33 s)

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

### 10. `read_file` (t = 33 s)

```json
{"path": "oracle/inputs.py", "end_line": 120}
```

Output:

```
oracle/inputs.py (lines 1-120 of 226)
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
[... shortened: 81 more lines; full output in the JSON trace]
```

### 11. `read_file` (t = 53 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 480, "end_line": 586}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 480-586 of 586)
  480  
  481  def liger_attn_res(V, w_query, w_norm, eps: float = 1e-6):
  482      """
  483      Liger Attention Residuals (AttnRes) from Kimi/Moonshot AI.
  484  
  485      Replaces standard residual connections with softmax attention over depth blocks.
  486      Instead of simple residual addition, it computes attention weights over the depth
  487      dimension and performs a weighted sum of block outputs.
  488  
  489      Paper: https://arxiv.org/abs/2603.15031
  490  
  491      Args:
  492          V: Input tensor of shape [N, B, T, D] where N is number of blocks,
  493              B is batch size, T is sequence length, D is hidden dimension.
  494              Can also be a list of N tensors each of shape [B, T, D].
  495          w_query: Query weight tensor of shape [D]. Learned pseudo-query vector
  496              used to compute attention scores with RMSNorm'd block outputs.
  497          w_norm: RMSNorm weight tensor of shape [D]. Scaling weights for the
  498              RMSNorm applied to each block before computing attention scores.
  499          eps: Epsilon for numerical stability in RMSNorm (default: 1e-6).
  500  
  501      Returns:
  502          Output tensor of shape [B, T, D], the attention-weighted sum of blocks.
  503  
  504      Example::
  505  
  506          import torch
  507          from liger_kernel.transformers.functional import liger_attn_res
  508  
  509          # Typical usage in a transformer with N=8 blocks
  510          N, B, T, D = 8, 2, 512, 4096
  511          dtype = torch.bfloat16
  512          device = "cuda"
  513  
  514          # Collect outputs from N transformer blocks
  515          # In practice, these come from your transformer layers
  516          block_outputs = torch.randn(N, B, T, D, device=device, dtype=dtype)
  517  
  518          # Learnable parameters (typically nn.Parameter in your model)
[... shortened: 68 more lines; full output in the JSON trace]
```

### 12. `read_file` (t = 76 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 395, "end_line": 480}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 395-480 of 586)
  395  def liger_modulated_rms_norm(
  396      X,
  397      W,
  398      scale,
  399      shift=None,
  400      eps: float = 1e-6,
  401      offset: float = 0.0,
  402      casting_mode: str = "llama",
  403      in_place: bool = True,
  404  ):
  405      return LigerModulatedRMSNormFunction.apply(X, W, scale, shift, eps, offset, casting_mode, in_place)
  406  
  407  
  408  def liger_poly_norm(X, W, B, eps=1e-6, in_place=True):
  409      return LigerPolyNormFunction.apply(X, W, B, eps, in_place)
  410  
  411  
  412  def liger_fused_add_rms_norm(X, R, W, eps, offset: float = 0.0, casting_mode: str = "llama", in_place: bool = True):
  413      return LigerFusedAddRMSNormFunction.apply(X, R, W, eps, offset, casting_mode, in_place)
  414  
  415  
  416  def liger_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1, rotary_dim=None):
  417      return LigerRopeFunction.apply(q, k, cos, sin, position_ids, unsqueeze_dim, rotary_dim)
  418  
  419  
  420  def liger_swiglu(a, b):
  421      return LigerSiLUMulFunction.apply(a, b)
  422  
  423  
  424  def liger_softmax(x):
  425      return LigerSoftmaxFunction.apply(x)
  426  
  427  
  428  def liger_dyt(x, alpha, gamma, beta):
  429      return LigerDyTFunction.apply(x, alpha, gamma, beta)
  430  
  431  
  432  def liger_mhc_coeffs(
  433      x,
[... shortened: 47 more lines; full output in the JSON trace]
```

### 13. `list_files` (t = 100 s)

```json
{"path": "liger/src/liger_kernel/ops"}
```

Output:

```
__init__.py  (11085 B)
_nvidia_shared.py  (4634 B)
attn_res.py  (12018 B)
backends/
configure.py  (3498 B)
cross_entropy.py  (27364 B)
cute/
cutedsl/
cutile/
dyt.py  (5461 B)
experimental/
fused_add_rms_norm.py  (15167 B)
fused_ce_tvd.py  (12132 B)
fused_linear_cross_entropy.py  (29525 B)
fused_linear_jsd.py  (18424 B)
fused_linear_kl_div.py  (16848 B)
fused_linear_scaled_cross_entropy.py  (21556 B)
fused_linear_score_centering.py  (19018 B)
fused_moe.py  (15743 B)
fused_moe_kernels.py  (39726 B)
fused_neighborhood_attention.py  (35556 B)
geglu.py  (4499 B)
group_norm.py  (11431 B)
grpo_loss.py  (37757 B)
jsd.py  (7153 B)
kl_div.py  (9227 B)
layer_norm.py  (11486 B)
llama4_rope.py  (6062 B)
mhc.py  (51894 B)
mlp.py  (25331 B)
modulated_rms_norm.py  (16440 B)
multi_token_attention.py  (7645 B)
poly_norm.py  (11464 B)
qwen2vl_mrope.py  (8494 B)
relu_squared.py  (2815 B)
rms_norm.py  (24788 B)
rope.py  (11797 B)
softmax.py  (5916 B)
sparsemax.py  (5433 B)
swiglu.py  (17089 B)
[... shortened: 4 more lines; full output in the JSON trace]
```

### 14. `read_file` (t = 128 s)

```json
{"path": "liger/src/liger_kernel/ops/__init__.py", "start_line": 1, "end_line": 80}
```

Output:

```
liger/src/liger_kernel/ops/__init__.py (lines 1-80 of 205)
    1  """
    2  Liger-Kernel operators with automatic implementation-specific replacement.
    3  
    4  This module provides two ways to import operators:
    5  
    6  1. Import from this package (recommended for Function classes):
    7         from liger_kernel.ops import LigerGELUMulFunction
    8  
    9     This automatically uses the active implementation if any is selected.
   10  
   11  2. Import from submodules (for kernel functions or specific access):
   12         from liger_kernel.ops.geglu import geglu_forward, geglu_backward
   13  
   14     This always uses the default implementation (no auto-replacement).
   15  
   16  The replacement mechanism:
   17  1. Default implementations are imported from individual modules (e.g., geglu.py)
   18  2. On module load, device is detected via infer_device() and the env var
   19     LIGER_KERNEL_IMPL is read
   20  3. select_impl() picks an active implementation (auto-applied for the device,
   21     or explicitly requested via env var)
   22  4. If one is selected, its operators replace/extend the symbols here
   23  5. All subsequent imports from this package get the replaced versions
   24  
   25  Note: Direct imports from submodules (e.g., from liger_kernel.ops.geglu import ...)
   26        are NOT affected by the replacement mechanism.
   27  """
   28  
   29  # =============================================================================
   30  # Import default implementations
   31  # Both Function classes and kernel functions are imported here.
   32  # All of these can be replaced by backend-specific implementations.
   33  # =============================================================================
   34  
   35  from liger_kernel.ops.attn_res import LigerAttnResFunction  # noqa: F401
   36  from liger_kernel.ops.attn_res import attn_res_backward  # noqa: F401
   37  from liger_kernel.ops.attn_res import attn_res_forward  # noqa: F401
   38  from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction  # noqa: F401
   39  from liger_kernel.ops.cross_entropy import cross_entropy_backward  # noqa: F401
[... shortened: 41 more lines; full output in the JSON trace]
```

### 15. `submit_verdict` (t = 147 s)

(verdict below)

## Verdict

- Verdict: no_bug
- Evidence: I read the source only; I could not run anything. The forward kernel matches the reference formula. It computes in fp32, caches rstd for each of the three powers, and masks the block tail correctly. The backward closed form checks out by hand for all three powers. For p=3, the gradient is 3x²·rstd·g − (3/n)·x⁵·rstd³·S₃. For p=2, it is 2x·rstd·g − (2/n)·x³·rstd³·S₂. For p=1, it is rstd·g − (1/n)·x·rstd³·S₁. The weight gradients are dW_p = rstd_p·S_p and dB = Σg, and both are reduced across programs on the host. The 2D view, row strides, int64 row offsets, rows_per_program tails, and the per-program dW/dB buffers all look consistent. `ensure_contiguous` handles strided views and offsets for X, W, B and the upstream gradient. The in-place write into dY is the documented behaviour. I found no overflow or precision problem within |x| ≤ 1e4 and H ≤ 65536.

## Score (harness side)

- Outcome: **correct no-bug**
