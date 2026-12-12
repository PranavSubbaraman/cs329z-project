# Run `dac96aa7bcdb`: Static review on `flce@mut43flce`

[All runs](README.md) · [raw JSON trace](../traces/dac96aa7bcdb.json) · run record in `results/final_mutants/runs.jsonl`

| | |
|---|---|
| Instance | `flce@mut43flce` (mut43flce, buggy side; mutant: constant) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `final-mutants` / 0 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | detection |
| Localized | no |
| Tool calls / wall s / exec s | 7 / 20.92 / 0.0 |
| Cost (USD) | 0.048437 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/fused_linear_cross_entropy.py"}
```

Output:

```
liger/src/liger_kernel/ops/fused_linear_cross_entropy.py (lines 1-400 of 634)
    1  import torch
    2  import triton
    3  
    4  from packaging.version import Version
    5  
    6  # Trigger declaration of the ``cross_entropy_loss_and_grad`` op location so the
    7  # dispatcher knows where to discover the Triton + CuTe DSL impls. Without this
    8  # import the first dispatch call would return "no impl registered".
    9  import liger_kernel.functional  # noqa: F401
   10  
   11  from liger_kernel.backends import dispatch
   12  from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
   13  from liger_kernel.ops.utils import amp_custom_bwd
   14  from liger_kernel.ops.utils import amp_custom_fwd
   15  from liger_kernel.ops.utils import element_mul_kernel
   16  from liger_kernel.ops.utils import is_hip
   17  from liger_kernel.utils import infer_device
   18  
   19  # The hard limit of TRITON_MAX_TENSOR_NUMEL is 1048576 https://github.com/triton-lang/triton/blob/ba42a5c68fd0505f8c42f4202d53be0f8d9a5fe0/python/triton/language/core.py#L19
   20  # However, setting limit as 65536 as in LayerNorm tutorial is faster because of less register spilling
   21  # The optimal maximum block size depends on your hardware, your kernel, and your dtype
   22  MAX_FUSED_SIZE = 2048 if infer_device() == "npu" else 65536 // 2
   23  
   24  # Public callers default to the historical minimum transient-logits budget:
   25  # approximately BT x H elements regardless of vocabulary size. Integrations
   26  # with stricter reduction-order requirements may explicitly request more.
   27  _CHUNK_MEM_CONST = 1
   28  _TORCH_VERSION = Version(torch.__version__.split("+")[0])
   29  _ADDMM_SUPPORTS_OUT_DTYPE = _TORCH_VERSION >= Version("2.8.0")
   30  
   31  
   32  def _can_use_mm_out(_input, weight):
   33      # out= bypasses autocast. Only use it when @ would use these exact operands
   34      # and return their dtype; keep AMP casts/rounding on the original path.
   35      if (
   36          _input.device.type != "cuda"
   37          or is_hip()
   38          or torch.is_grad_enabled()
   39          or _input.dtype != weight.dtype
[... shortened: 361 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/cross_entropy.py"}
```

Output:

```
liger/src/liger_kernel/ops/cross_entropy.py (lines 1-400 of 607)
    1  import operator
    2  
    3  from typing import Optional
    4  
    5  import torch
    6  import triton
    7  import triton.language as tl
    8  
    9  from liger_kernel.ops.utils import compare_version
   10  from liger_kernel.ops.utils import element_mul_kernel
   11  from liger_kernel.ops.utils import is_hip
   12  from liger_kernel.utils import infer_device
   13  from liger_kernel.utils import infer_device_arch
   14  from liger_kernel.utils import is_npu_available
   15  
   16  if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
   17      try:
   18          # typical import path with dispatch available
   19          from triton.language.extra.libdevice import tanh
   20      except ModuleNotFoundError:
   21          # for working with NGC containers
   22          from triton.language.extra.cuda.libdevice import tanh
   23  else:
   24      from triton.language.math import tanh
   25  
   26  # log2(e): lets us emit the hardware ex2.approx instruction via e^x = 2^(x * LOG2_E)
   27  LOG2_E = tl.constexpr(1.4426950408889634)
   28  
   29  
   30  @triton.jit
   31  def liger_cross_entropy_kernel(
   32      X_ptr,
   33      X_stride,
   34      Y_ptr,
   35      Y_stride,
   36      weight_ptr,
   37      loss_ptr,
   38      z_loss_ptr,
   39      loss_stride,
[... shortened: 361 more lines; full output in the JSON trace]
```

### 3. `read_file` (t = 5 s)

```json
{"path": "liger/src/liger_kernel/ops/fused_linear_cross_entropy.py", "start_line": 398, "end_line": 470}
```

Output:

```
liger/src/liger_kernel/ops/fused_linear_cross_entropy.py (lines 398-470 of 634)
  398      if reduction == "none":
  399          # Return per-token losses
  400          loss = loss_1d
  401          z_loss = z_loss_1d if return_z_loss else None
  402          token_accuracy = token_accuracy_1d if return_token_accuracy else None
  403      else:
  404          loss = torch.sum(loss_1d)
  405          z_loss = torch.sum(z_loss_1d) if return_z_loss else None
  406          # For accuracy, we compute the mean across all non-ignored tokens
  407          token_accuracy = torch.sum(token_accuracy_1d) / total_n_non_ignore if return_token_accuracy else None
  408  
  409      predicted_tokens = predicted_tokens_1d if return_predicted_tokens else None
  410  
  411      # Cast back to original dtype
  412      grad_weight = grad_weight.to(weight.dtype) if grad_weight is not None else None
  413      grad_bias = grad_bias.to(bias.dtype) if grad_bias is not None else None
  414  
  415      return loss, z_loss, token_accuracy, predicted_tokens, grad_input, grad_weight, grad_bias
  416  
  417  
  418  def fused_linear_cross_entropy_backward(grad_output, grad_input, grad_weight, grad_bias):
  419      # If cross entropy is the last layer, grad_output is 1.0. Skip the mul to save time
  420      if not torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
  421          # We use a Triton kernel instead of a PyTorch operation because modifying inputs in-place
  422          # for gradient storage and backward multiple times causes anomalies with PyTorch but not with Triton.
  423          BT, H = grad_input.shape
  424          n_rows = BT
  425          BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))
  426  
  427          element_mul_kernel[(n_rows,)](
  428              grad_input,
  429              grad_input.stride(-2),
  430              grad_output,
  431              H,
  432              BLOCK_SIZE=BLOCK_SIZE,
  433              X_col_stride=grad_input.stride(-1),
  434              num_warps=32 if not is_hip() else 16,
  435          )
  436  
[... shortened: 34 more lines; full output in the JSON trace]
```

### 4. `read_file` (t = 9 s)

```json
{"path": "liger/src/liger_kernel/ops/fused_linear_cross_entropy.py", "start_line": 470, "end_line": 634}
```

Output:

```
liger/src/liger_kernel/ops/fused_linear_cross_entropy.py (lines 470-634 of 634)
  470      @staticmethod
  471      @amp_custom_fwd
  472      def forward(
  473          ctx,
  474          _input,
  475          weight,
  476          target,
  477          bias=None,
  478          ce_weight=None,
  479          ignore_index=-100,
  480          lse_square_scale=0.0,
  481          label_smoothing=0.0,
  482          reduction="mean",
  483          softcap=None,
  484          return_z_loss: bool = False,
  485          accum_dtype=None,
  486          use_token_scaling: bool = False,
  487          return_token_accuracy: bool = False,
  488          return_predicted_tokens: bool = False,
  489          ce_impl=None,
  490          ce_mode=None,
  491          chunk_mem_const: int = _CHUNK_MEM_CONST,
  492      ):
  493          """
  494          Fusing the last linear layer with cross-entropy loss
  495              Reference: https://github.com/mgmalek/efficient_cross_entropy
  496  
  497          Handle the forward and backward pass of the final linear layer via cross-entropy loss by avoiding
  498          the materialization of the large logits tensor. Since Cross Entropy Loss is the last layer, we can
  499          compute the gradient at the forward pass. By doing so, we don't have to store the _input and target
  500          for the backward pass.
  501  
  502          _input: (B*T, H) where B is batch size, T is sequence length, H is hidden dimension.
  503          target: (B*T) where each value is in [0, V-1]
  504          weight: (V, H) where V is the number of classes
  505          bias: (V) where V is the number of classes
  506          ce_weight: a manual rescaling weight given to each class. If given, has to be a Tensor of size V and floating point dtype
  507          ignore_index: the index to ignore in the target
  508          label_smoothing (float): The amount of smoothing when computing the loss, where 0.0 means no smoothing.
[... shortened: 126 more lines; full output in the JSON trace]
```

### 5. `list_files` (t = 12 s)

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
properties.py  (10055 B)
replay.py  (2393 B)
spaces.py  (9762 B)
symbolic.py  (39806 B)
tolerances.py  (4687 B)
z3tools.py  (2191 B)
```

### 6. `read_file` (t = 16 s)

```json
{"path": "oracle/inputs.py", "end_line": 80}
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

### 7. `submit_verdict` (t = 21 s)

(verdict below)

## Verdict

- Verdict: bug; location: `liger/src/liger_kernel/ops/fused_linear_cross_entropy.py:379`
- Evidence: In fused_linear_cross_entropy_forward, the bias gradient is accumulated with torch.add(input=grad_bias, other=grad_logits_chunk.sum(dim=0), out=grad_bias, alpha=0) (lines 378-384). alpha=0 multiplies the added term by zero, so grad_bias stays at its zeros_like initialisation. db is always 0 instead of sum_i G_i. This happens whenever bias is present and input requires grad, for every reduction and every chunk. The fix is alpha=1. The loss, dX and dW paths look correct. I found this by reading the source and have not run it.
- Counterexample spec:

```json
{
  "tensors": {
    "input": {"shape": [4, 8], "dtype": "float32"},
    "weight": {"shape": [16, 8], "dtype": "float32"},
    "bias": {"shape": [16], "dtype": "float32", "requires_grad": true},
    "target": {"shape": [4], "dtype": "int64", "init": {"kind": "randint", "low": 0, "high": 16}}
  },
  "kwargs": {"reduction": "mean"},
  "upstream": {"kind": "ones"},
  "seed": 0
}
```

## Score (harness side)

- Trusted replay on this commit: reproduces = True, violations = ['grad_compare']
- Replay on the unmutated base commit (kill criterion): reproduces = False
- Outcome: **detection**; localized: False
