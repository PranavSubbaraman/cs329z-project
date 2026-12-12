# Run `8ffff4bb948c`: Static review on `rms_norm@7d54ff88`

[All runs](README.md) · [raw JSON trace](../traces/8ffff4bb948c.json) · run record in `results/expansion/runs.jsonl`

| | |
|---|---|
| Instance | `rms_norm@7d54ff88` (E11, fixed side; precision) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion` / 0 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | no_bug |
| Outcome (trusted replay) | correct no-bug |
| Tool calls / wall s / exec s | 14 / 147.24 / 0.0 |
| Cost (USD) | 0.286257 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/rms_norm.py", "start_line": 1, "end_line": 400}
```

Output:

```
liger/src/liger_kernel/ops/rms_norm.py (lines 1-400 of 577)
    1  """
    2  This file incorporates code from Unsloth licensed under the Apache License, Version 2.0.
    3  See the original Unsloth repository at https://github.com/unslothai/unsloth.
    4  
    5  The following line
    6  https://github.com/linkedin/Liger-Kernel/blob/7382a8761f9af679482b968f9348013d933947c7/src/liger_kernel/ops/rms_norm.py#L30
    7  is based on code from Unsloth, located at:
    8  https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/rms_layernorm.py#L22
    9  
   10  Modifications made by Yanning Chen, 2024.
   11  """
   12  
   13  import math
   14  import operator
   15  
   16  import torch
   17  import triton
   18  import triton.language as tl
   19  
   20  from liger_kernel.ops.utils import calculate_settings
   21  from liger_kernel.ops.utils import compare_version
   22  from liger_kernel.ops.utils import ensure_contiguous
   23  from liger_kernel.ops.utils import torch_to_triton_dtype
   24  
   25  if compare_version("triton", operator.ge, "3.0.0"):
   26      try:
   27          # typical import path with dispatch available
   28          from triton.language.extra.libdevice import rsqrt
   29      except ModuleNotFoundError:
   30          # for working with NGC containers
   31          from triton.language.extra.cuda.libdevice import rsqrt
   32  else:
   33      from triton.language.math import rsqrt
   34  
   35  
   36  _CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
   37  _CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
   38  _CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)
   39  
[... shortened: 361 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 5 s)

```json
{"path": "liger/src/liger_kernel/ops/rms_norm.py", "start_line": 400, "end_line": 577}
```

Output:

```
liger/src/liger_kernel/ops/rms_norm.py (lines 400-577 of 577)
  400      if BLOCK_SIZE > 256 or n_rows < 4096 * 8 or row_mode:
  401          _rms_norm_forward_kernel[(n_rows,)](
  402              Y,
  403              Y.stride(0),
  404              X,
  405              X.stride(0),
  406              W,
  407              W.stride(0),
  408              RSTD,
  409              RSTD.stride(0),
  410              n_cols,
  411              eps,
  412              offset,
  413              casting_mode,
  414              BLOCK_SIZE=BLOCK_SIZE,
  415              num_warps=num_warps,
  416              **kernel_args,  # XPU-specific optimization
  417          )
  418      else:
  419          BLOCK_ROW = 16
  420          kernel_args["BLOCK_ROW"] = BLOCK_ROW
  421          _block_rms_norm_forward_kernel[(triton.cdiv(n_rows, BLOCK_ROW),)](
  422              Y,
  423              Y.stride(0),
  424              X,
  425              X.stride(0),
  426              W,
  427              W.stride(0),
  428              RSTD,
  429              RSTD.stride(0),
  430              n_rows,
  431              n_cols,
  432              eps,
  433              offset,
  434              casting_mode,
  435              BLOCK_SIZE=BLOCK_SIZE,
  436              num_warps=num_warps,
  437              **kernel_args,  # XPU-specific optimization
  438          )
[... shortened: 139 more lines; full output in the JSON trace]
```

### 3. `list_files` (t = 14 s)

```json
{"path": "liger/src/liger_kernel/ops"}
```

Output:

```
__init__.py  (0 B)
cross_entropy.py  (22617 B)
dyt.py  (5417 B)
experimental/
fused_add_rms_norm.py  (14017 B)
fused_linear_cross_entropy.py  (16158 B)
fused_linear_jsd.py  (9683 B)
fused_neighborhood_attention.py  (35556 B)
geglu.py  (4144 B)
group_norm.py  (10837 B)
grpo_loss.py  (9573 B)
jsd.py  (7042 B)
kl_div.py  (8734 B)
layer_norm.py  (10523 B)
llama4_rope.py  (8223 B)
multi_token_attention.py  (7645 B)
poly_norm.py  (11152 B)
qwen2vl_mrope.py  (8481 B)
rms_norm.py  (18991 B)
rope.py  (8956 B)
softmax.py  (5864 B)
sparsemax.py  (5087 B)
swiglu.py  (3033 B)
tiled_mlp.py  (4529 B)
tvd.py  (6405 B)
utils.py  (3836 B)
```

### 4. `read_file` (t = 14 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "start_line": 1, "end_line": 130}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 1-127 of 127)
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
   17  from typing import Callable
   18  
   19  import torch
   20  import triton
   21  import triton.language as tl
   22  
   23  from packaging.version import Version
   24  
   25  from liger_kernel.utils import infer_device
   26  
   27  
   28  def is_hip() -> bool:
   29      return torch.version.hip is not None
   30  
   31  
   32  def ensure_contiguous(fn):
   33      @functools.wraps(fn)
   34      def wrapper(ctx, *args, **kwargs):
   35          def maybe_to_contiguous(x):
   36              return x.contiguous() if isinstance(x, torch.Tensor) else x
   37  
   38          args = [maybe_to_contiguous(arg) for arg in args]
   39          kwargs = {k: maybe_to_contiguous(v) for k, v in kwargs.items()}
[... shortened: 88 more lines; full output in the JSON trace]
```

### 5. `read_file` (t = 21 s)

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
    9  def kernel(X, W, eps=1e-6, offset=0.0, casting_mode="llama", in_place=True):
   10      import liger_kernel.ops.rms_norm as op
   11      from liger_kernel.transformers.functional import liger_rms_norm
   12  
   13      _cpu_interpreter_compat(op)
   14      return liger_rms_norm(X, W, eps, offset=offset, casting_mode=casting_mode, in_place=in_place)
   15  
   16  
   17  # ---------------------------------------------------------------------------------------------------------------------
   18  # CPU interpreter compatibility (TRITON_INTERPRET=1 only; nothing happens on GPU). No Liger source is changed.
   19  # The Triton CPU interpreter (triton 3.9) differs from compiled Triton in two ways that stop this op from running:
   20  #   1. a Python-float kernel argument (`eps`, `offset`) reaches the kernel as a plain float, so `eps.to(...)` raises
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

### 6. `bash` (t = 21 s)


Output:

```
{"error": "unknown tool bash"}
```

### 7. `read_file` (t = 30 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 1, "end_line": 60}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 1-60 of 301)
    1  from dataclasses import dataclass
    2  from typing import Optional
    3  
    4  import torch
    5  
    6  from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
    7  from liger_kernel.ops.dyt import LigerDyTFunction
    8  from liger_kernel.ops.fused_add_rms_norm import LigerFusedAddRMSNormFunction
    9  from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
   10  from liger_kernel.ops.fused_linear_jsd import LigerFusedLinearJSDFunction
   11  from liger_kernel.ops.fused_neighborhood_attention import LigerFusedNeighborhoodAttentionFunction
   12  from liger_kernel.ops.geglu import LigerGELUMulFunction
   13  from liger_kernel.ops.group_norm import LigerGroupNormFunction
   14  from liger_kernel.ops.jsd import LigerJSDFunction
   15  from liger_kernel.ops.kl_div import LigerKLDivLossFunction
   16  from liger_kernel.ops.layer_norm import LigerLayerNormFunction
   17  from liger_kernel.ops.multi_token_attention import LigerMultiTokenAttentionFunction
   18  from liger_kernel.ops.poly_norm import LigerPolyNormFunction
   19  from liger_kernel.ops.qwen2vl_mrope import LigerQwen2VLMRopeFunction
   20  from liger_kernel.ops.rms_norm import LigerRMSNormFunction
   21  from liger_kernel.ops.rope import LigerRopeFunction
   22  from liger_kernel.ops.softmax import LigerSoftmaxFunction
   23  from liger_kernel.ops.sparsemax import LigerSparsemaxFunction
   24  from liger_kernel.ops.swiglu import LigerSiLUMulFunction
   25  from liger_kernel.ops.tvd import LigerTVDLossFunction
   26  
   27  
   28  @dataclass
   29  class CrossEntropyOutput:
   30      loss: torch.Tensor
   31      z_loss: Optional[torch.Tensor] = None
   32      token_accuracy: Optional[torch.Tensor] = None
   33  
   34  
   35  # conform to the function signature in https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
   36  # `weight` and `size_average` are placeholders and not implemented yet
   37  def liger_cross_entropy(
   38      input,
   39      target,
[... shortened: 21 more lines; full output in the JSON trace]
```

### 8. `list_files` (t = 30 s)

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

### 9. `read_file` (t = 43 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 180, "end_line": 301}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 180-301 of 301)
  180      # Note: the default reduction in torch is `mean`, but being `batchmean` in Liger
  181      return LigerKLDivLossFunction.apply(
  182          input,
  183          target,
  184          reduction,
  185          log_target,
  186          eps,
  187      )
  188  
  189  
  190  def liger_sparsemax(
  191      input,
  192      dim: int = -1,
  193  ):
  194      return LigerSparsemaxFunction.apply(input, dim)
  195  
  196  
  197  def liger_multi_token_attention(
  198      scores,
  199      weight,
  200      bias=None,
  201      stride: int = 1,
  202      padding: int = 0,
  203      dilation: int = 1,
  204      groups: int = 1,
  205      sparse: bool = False,
  206  ):
  207      """
  208      Functional interface for multi-token attention.
  209  
  210      Args:
  211          scores: Input tensor of shape (B, C_in, L, L)
  212          weight: Convolution weight tensor of shape (C_out, C_in // groups, K, K)
  213          bias: Optional bias tensor of shape (C_out,)
  214          stride: Stride for the convolution (default: 1)
  215          padding: Padding for the convolution (default: 0)
  216          dilation: Dilation factor for the convolution (default: 1)
  217          groups: Number of groups for the convolution (default: 1)
  218          sparse: Specifies if input tensors are expected to be sparse (default: False)
[... shortened: 83 more lines; full output in the JSON trace]
```

### 10. `read_file` (t = 43 s)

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

### 11. `read_file` (t = 78 s)

```json
{"path": "task/reference.py"}
```

Output:

```
task/reference.py (lines 1-20 of 20)
    1  """Plain-PyTorch reference for the RMS-norm op described in task.md.
    2  
    3  Same signature and output structure as entry.kernel(). Differentiable with respect to X and W through ordinary
    4  autograd. `casting_mode` and `in_place` do not change the mathematical function (they select where the op rounds and
    5  where it stores the input gradient), so the reference ignores them. All arithmetic runs in the (promoted) dtype of the
    6  inputs; with float64 inputs its autograd is the trusted oracle.
    7  """
    8  
    9  import torch
   10  
   11  _CASTING_MODES = ("llama", "gemma", "none")
   12  
   13  
   14  def reference(X, W, eps=1e-6, offset=0.0, casting_mode="llama", in_place=True):
   15      if casting_mode not in _CASTING_MODES:
   16          raise ValueError(f"casting_mode must be one of {_CASTING_MODES}, got {casting_mode!r}")
   17      if X.dim() < 1 or X.shape[-1] != W.shape[0] or W.dim() != 1:
   18          raise ValueError(f"need X (..., H) and W (H,); got {tuple(X.shape)}, {tuple(W.shape)}")
   19      rstd = torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + eps)
   20      return X * rstd * (offset + W)
```

### 12. `read_file` (t = 78 s)

```json
{"path": "oracle/inputs.py", "start_line": 1, "end_line": 120}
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

### 13. `read_file` (t = 109 s)

```json
{"path": "liger/src/liger_kernel/ops/fused_add_rms_norm.py", "start_line": 20, "end_line": 200}
```

Output:

```
liger/src/liger_kernel/ops/fused_add_rms_norm.py (lines 20-200 of 412)
   20  else:
   21      from triton.language.math import rsqrt
   22  
   23  
   24  _CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
   25  _CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
   26  _CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)
   27  
   28  
   29  @triton.jit
   30  def _fused_add_rms_norm_forward_kernel(
   31      Y_ptr,
   32      Y_row_stride,
   33      S_ptr,  # output residual
   34      S_row_stride,
   35      X_ptr,
   36      X_row_stride,
   37      R_ptr,  # input residual
   38      R_row_stride,
   39      W_ptr,
   40      W_row_stride,
   41      RSTD_ptr,
   42      RSTD_row_stride,
   43      n_cols,
   44      eps,
   45      offset,
   46      casting_mode: tl.constexpr,  # constexpr so the `if` blocks can be optimized out
   47      BLOCK_SIZE: tl.constexpr,
   48  ):
   49      """
   50      This kernel computes the following:
   51      1. hidden_states = residual + hidden_states
   52      2. residual = hidden_states
   53      3. hidden_states = rmsnorm(hidden_states)
   54  
   55      This is a commonly used pattern in the decoder layers of LLMs.
   56      Some examples:
   57      1. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/qwen3/modeling_qwen3.py#L271
   58      2. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/llama4/modeling_llama4.py#L393
[... shortened: 142 more lines; full output in the JSON trace]
```

### 14. `submit_verdict` (t = 147 s)

(verdict below)

## Verdict

- Verdict: no_bug
- Evidence: I read rms_norm.py (the row and block forward/backward kernels and the host code), utils.py (ensure_contiguous, calculate_settings), functional.py, entry.py and the reference. I found no defect.

- Forward: the mean-square, rsqrt and casting steps match the spec in all three modes. rstd is cached in fp32 for llama and gemma. The llama cast of the normalized row to X's dtype before the weight multiply is the documented convention.
- Backward: dX and dW match the formulas in task.md. The per-row dot product uses the same fp32 `m` and `X_row`. dW is accumulated per program in fp32, then summed and cast to W's dtype. I found no mismatch in the row/column masks, stride arithmetic or pointer advances.
- Row partitioning: `rows_per_program = ceil(n_rows / sm_count)`, with `row_end = min(..., n_rows)`. Programs that start past the last row store zeros to dW, so they do not corrupt it.
- In-place: each row is read before it is overwritten, and rows do not overlap. `ensure_contiguous` copies strided or expanded upstream gradients first, so the overwrite only touches the intended tensor.
- Block kernels: they are reachable only when `BLOCK_SIZE <= 256` and `n_rows >= 32768`, which with BT*H <= 65536 means H of 1 or 2. Their row masks, strides and reductions are correct, and they match the row kernels.
- Autograd return arity is correct: 7 values for 7 inputs.

The llama-mode fp16 rounding of the normalized row is the documented HuggingFace convention. The error it adds is of the order of 4u(fp16), which is within the tolerance rule.

I could not run anything, so this verdict comes from reading the source only.

## Score (harness side)

- Outcome: **correct no-bug**
