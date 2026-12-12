# Run `cd6d37eb25ab`: Static review on `ce@mut62ce`

[All runs](README.md) · [raw JSON trace](../traces/cd6d37eb25ab.json) · run record in `results/expansion_mutants/runs.jsonl`

| | |
|---|---|
| Instance | `ce@mut62ce` (mut62ce, buggy side; mutant: constant) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion_mutants` / 0 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | detection |
| Localized | yes |
| Tool calls / wall s / exec s | 4 / 9.8 / 0.0 |
| Cost (USD) | 0.048662 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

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

### 2. `read_file` (t = 1 s)

```json
{"path": "task/entry.py"}
```

Output:

```
task/entry.py (lines 1-26 of 26)
    1  """Entry point under test. Same signature and outputs as reference.reference()."""
    2  
    3  
    4  def kernel(
    5      input,
    6      target,
    7      ignore_index=-100,
    8      reduction="mean",
    9      label_smoothing=0.0,
   10      lse_square_scale=0.0,
   11  ):
   12      from liger_kernel.transformers.functional import liger_cross_entropy
   13  
   14      return liger_cross_entropy(
   15          input=input,
   16          target=target,
   17          weight=None,
   18          ignore_index=ignore_index,
   19          reduction=reduction,
   20          label_smoothing=label_smoothing,
   21          lse_square_scale=lse_square_scale,
   22          softcap=None,
   23          return_z_loss=False,
   24          return_token_accuracy=False,
   25          return_predicted_tokens=False,
   26      )
```

### 3. `read_file` (t = 5 s)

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

### 4. `submit_verdict` (t = 10 s)

(verdict below)

## Verdict

- Verdict: bug; location: `liger/src/liger_kernel/ops/cross_entropy.py:266`
- Evidence: In liger_cross_entropy_kernel, the target-class gradient X[y] is recomputed and overwritten after the main loop. At cross_entropy.py:266 it uses `dx_y += 0 * lse_square_scale * lse * dx_y`, with a factor of 0. The loop's non-weighted path (line 223) uses `2 * lse_square_scale * lse * X_block`. The overwrite therefore drops the z-loss term 2*s*lse*p_iy from the gradient at j == y_i. The spec says d l_i/d x_ij includes 2*s*lse_i*p_ij for all j. The gradient is wrong whenever lse_square_scale > 0 and input requires grad. I found this by reading the source and did not run it.
- Counterexample spec:

```json
{
  "tensors": {
    "input": {"shape": [4, 8], "dtype": "float32", "init": {"kind": "randn"}, "requires_grad": true},
    "target": {"shape": [4], "dtype": "int64", "init": {"kind": "randint", "low": 0, "high": 8}}
  },
  "kwargs": {"reduction": "mean", "label_smoothing": 0.0, "lse_square_scale": 0.5},
  "seed": 0
}
```

## Score (harness side)

- Trusted replay on this commit: reproduces = True, violations = ['grad_compare']
- Replay on the unmutated base commit (kill criterion): reproduces = False
- Outcome: **detection**; localized: True
