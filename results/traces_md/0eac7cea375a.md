# Run `0eac7cea375a`: Static review on `poly_norm@6ce504c3`

[All runs](README.md) · [raw JSON trace](../traces/0eac7cea375a.json) · run record in `results/expansion/runs.jsonl`

| | |
|---|---|
| Instance | `poly_norm@6ce504c3` (E7, fixed side; overflow) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion` / 1 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | no_bug |
| Outcome (trusted replay) | correct no-bug |
| Tool calls / wall s / exec s | 13 / 119.91 / 0.0 |
| Cost (USD) | 0.212049 |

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

### 3. `list_files` (t = 11 s)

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

### 4. `read_file` (t = 11 s)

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

### 5. `read_file` (t = 19 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "start_line": 20, "end_line": 100}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 20-100 of 168)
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
   40      else:
   41          yield
   42  
   43  
   44  def ensure_contiguous(fn):
   45      @functools.wraps(fn)
   46      def wrapper(ctx, *args, **kwargs):
   47          def maybe_to_contiguous(x):
   48              return x.contiguous() if isinstance(x, torch.Tensor) else x
   49  
   50          args = [maybe_to_contiguous(arg) for arg in args]
   51          kwargs = {k: maybe_to_contiguous(v) for k, v in kwargs.items()}
   52          return fn(ctx, *args, **kwargs)
   53  
   54      return wrapper
   55  
   56  
   57  def calculate_settings(n):
   58      # reference: https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43
[... shortened: 42 more lines; full output in the JSON trace]
```

### 6. `read_file` (t = 19 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 1, "end_line": 30}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 1-30 of 586)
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
```

### 7. `list_files` (t = 32 s)

```json
{"path": "liger/src/liger_kernel/transformers"}
```

Output:

```
__init__.py  (14863 B)
auto_model.py  (2714 B)
cross_entropy.py  (2366 B)
dyt.py  (719 B)
experimental/
fsdp.py  (3096 B)
functional.py  (16577 B)
fused_add_rms_norm.py  (1180 B)
fused_ce_tvd.py  (596 B)
fused_linear_cross_entropy.py  (2620 B)
fused_linear_jsd.py  (4304 B)
fused_linear_kl_div.py  (3568 B)
fused_linear_score_centering.py  (2479 B)
fused_neighborhood_attention.py  (7928 B)
geglu.py  (2457 B)
group_norm.py  (2162 B)
grpo_loss.py  (11277 B)
jsd.py  (3082 B)
kl_div.py  (402 B)
layer_norm.py  (2097 B)
llama4_rope.py  (5455 B)
mhc.py  (6591 B)
mlp.py  (2492 B)
model/
modulated_rms_norm.py  (2489 B)
moe.py  (5215 B)
monkey_patch.py  (186083 B)
multi_token_attention.py  (1730 B)
poly_norm.py  (1367 B)
qwen2vl_mrope.py  (1033 B)
relu_squared.py  (241 B)
rms_norm.py  (7006 B)
rope.py  (3811 B)
softmax.py  (256 B)
sparsemax.py  (393 B)
swiglu.py  (9401 B)
tiled_mlp.py  (4498 B)
trainer/
trainer_integration.py  (123 B)
tvd.py  (446 B)
[... shortened: 1 more lines; full output in the JSON trace]
```

### 8. `read_file` (t = 45 s)

```json
{"path": "liger/src/liger_kernel/transformers/poly_norm.py"}
```

Output:

```
liger/src/liger_kernel/transformers/poly_norm.py (lines 1-42 of 42)
    1  import torch
    2  import torch.nn as nn
    3  
    4  from liger_kernel.ops import LigerPolyNormFunction
    5  
    6  
    7  class LigerPolyNorm(nn.Module):
    8      """
    9      PolyNorm layer wrapper for Liger kernel.
   10  
   11      PolyNorm formula:
   12          y = w₀·norm(x³) + w₁·norm(x²) + w₂·norm(x) + b
   13          where norm(u) = u / sqrt(mean(u²) + ε)
   14  
   15      Reference:
   16          https://github.com/BryceZhuo/PolyCom/
   17  
   18      Args:
   19          eps: epsilon for numerical stability (default: 1e-6)
   20          in_place: whether to in-place modify grad_output in backward to save memory (default: False).
   21                    Set to True to save memory if grad_output is not needed elsewhere.
   22      """
   23  
   24      def __init__(self, eps=1e-6, in_place=True):
   25          super().__init__()
   26          # Align with PolyCom reference: initialize weights to (1/3, 1/3, 1/3) and bias to 1.0
   27          self.weight = nn.Parameter(torch.full((3,), 1.0 / 3.0))
   28          self.bias = nn.Parameter(torch.tensor(1.0))
   29          self.variance_epsilon = eps
   30          self.in_place = in_place
   31  
   32      def forward(self, hidden_states):
   33          return LigerPolyNormFunction.apply(
   34              hidden_states,
   35              self.weight,
   36              self.bias,
   37              self.variance_epsilon,
   38              self.in_place,
   39          )
[... shortened: 3 more lines; full output in the JSON trace]
```

### 9. `list_files` (t = 45 s)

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

### 10. `read_file` (t = 66 s)

```json
{"path": "liger/src/liger_kernel/transformers/functional.py", "start_line": 380, "end_line": 586}
```

Output:

```
liger/src/liger_kernel/transformers/functional.py (lines 380-586 of 586)
  380      return LigerLayerNormFunction.apply(X, W, B, eps)
  381  
  382  
  383  def liger_qwen2vl_mrope(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
  384      return LigerQwen2VLMRopeFunction.apply(q, k, cos, sin, mrope_section, unsqueeze_dim)
  385  
  386  
  387  def liger_relu_squared(x):
  388      return LigerReLUSquaredFunction.apply(x)
  389  
  390  
  391  def liger_rms_norm(X, W, eps, offset: float = 0.0, casting_mode: str = "llama", in_place: bool = True):
  392      return LigerRMSNormFunction.apply(X, W, eps, offset, casting_mode, in_place)
  393  
  394  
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
[... shortened: 168 more lines; full output in the JSON trace]
```

### 11. `read_file` (t = 90 s)

```json
{"path": "liger/src/liger_kernel/ops/utils.py", "start_line": 100, "end_line": 168}
```

Output:

```
liger/src/liger_kernel/ops/utils.py (lines 100-168 of 168)
  100  
  101  torch_to_triton_dtype = {
  102      torch.float32: tl.float32,
  103      torch.float16: tl.float16,
  104      torch.bfloat16: tl.bfloat16,
  105  }
  106  
  107  
  108  @triton.jit
  109  def element_mul_kernel(
  110      X_ptr,
  111      X_stride,
  112      grad_output_ptr,
  113      n_cols,
  114      BLOCK_SIZE: tl.constexpr,
  115      X_col_stride: tl.constexpr = 1,
  116  ):
  117      """
  118      This function multiplies each element of the tensor pointed by X_ptr with the value pointed by grad_output_ptr.
  119      The multiplication is performed in-place on the tensor pointed by X_ptr.
  120  
  121      Parameters:
  122      X_ptr: Pointer to the input tensor.
  123      X_stride (int): The stride of the input tensor.
  124      grad_output_ptr: Pointer to the gradient output value.
  125      n_cols (int): The number of columns in the input tensor.
  126      BLOCK_SIZE (int): The block size for Triton operations.
  127      X_col_stride (int): The stride between columns of the input tensor.
  128      """
  129  
  130      # Get the program ID and convert it to int64 to avoid overflow
  131      program_id = tl.program_id(0).to(tl.int64)
  132  
  133      # Locate the start index
  134      X_ptr += program_id * X_stride
  135  
  136      # Load the gradient output value
  137      grad_output = tl.load(grad_output_ptr)
  138  
[... shortened: 30 more lines; full output in the JSON trace]
```

### 12. `read_file` (t = 90 s)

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

### 13. `submit_verdict` (t = 120 s)

(verdict below)

## Verdict

- Verdict: no_bug
- Evidence: I read poly_norm.py, entry.py, reference.py, the ensure_contiguous and calculate_settings helpers, and the tolerance rule. I could not execute anything, so this is a source review only.

Forward: the three RMS statistics are computed in fp32 over the masked row. The padded zeros add nothing to the sums, and the mean divides by n_cols. rstd is cached per row and stored with row stride 3.

Backward: I re-derived the gradients by hand. For norm(u) with r = (mean(u²)+eps)^-1/2, the gradient with respect to u_i is r·dy_i − r³·u_i·S/n, where S = Σ dy·u. Multiplying by du/dx = p·x^(p−1) gives 3x²·r·dy − 3x⁵·r³·S/n for p=3, 2x·r·dy − 2x³·r³·S/n for p=2, and r·dy − x·r³·S/n for p=1. All three match the kernel terms.

Weight and bias gradients: dW_p = rstd_p·S_p and dB = Σ dy, both accumulated per program and summed on the host. When the grid has more programs than rows, the extra programs have an empty row range and store zeros. The grid is sm_count, or 1 on CPU.

Layout, dtype and overflow:
- ensure_contiguous makes X, W and dY contiguous, so stride and offset cases are handled.
- fp16 inputs are upcast to fp32 inside the kernels. W is promoted to fp32 in the forward arithmetic and cast explicitly in the backward.
- Overflow is not a risk at |x| ≤ 1e4 in fp32 (x⁶ = 1e24, x⁵·r³ stays within range).
- With in_place=True, dX is written over the contiguous dY row it just read, so there is no cross-row hazard.

I found no defect.

## Score (harness side)

- Outcome: **correct no-bug**
