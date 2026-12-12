# Run `0f3aac0fc7b1`: Static review on `tvd@mut11tvd`

[All runs](README.md) · [raw JSON trace](../traces/0f3aac0fc7b1.json) · run record in `results/expansion_mutants/runs.jsonl`

| | |
|---|---|
| Instance | `tvd@mut11tvd` (mut11tvd, buggy side; mutant: logic (relational operator)) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion_mutants` / 1 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | detection |
| Localized | yes |
| Tool calls / wall s / exec s | 5 / 14.55 / 0.0 |
| Cost (USD) | 0.035957 |

## Transcript

Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) and [agent/tools.py](../../agent/tools.py).

### 1. `read_file` (t = 1 s)

```json
{"path": "liger/src/liger_kernel/ops/tvd.py"}
```

Output:

```
liger/src/liger_kernel/ops/tvd.py (lines 1-219 of 219)
    1  from typing import Literal
    2  from typing import Optional
    3  
    4  import torch
    5  import triton
    6  import triton.language as tl
    7  
    8  from liger_kernel.ops.utils import ensure_contiguous
    9  
   10  MAX_FUSED_SIZE = 65536 // 4
   11  
   12  REDUCTION_LITERAL = Literal["none", "sum", "mean", "batchmean"]
   13  
   14  _REDUCTION_MODE_NONE = tl.constexpr(0)
   15  _REDUCTION_MODE_SUM = tl.constexpr(1)
   16  _REDUCTION_MODE_MEAN = tl.constexpr(2)
   17  _REDUCTION_MODE_BATCHMEAN = tl.constexpr(3)
   18  
   19  _str_to_reduction_mode = {
   20      "none": _REDUCTION_MODE_NONE.value,
   21      "sum": _REDUCTION_MODE_SUM.value,
   22      "mean": _REDUCTION_MODE_MEAN.value,
   23      "batchmean": _REDUCTION_MODE_BATCHMEAN.value,
   24  }
   25  
   26  
   27  def get_num_warps(BLOCK_SIZE):
   28      num_warps = 4
   29      if BLOCK_SIZE >= 32768:
   30          num_warps = 32
   31      elif BLOCK_SIZE >= 8192:
   32          num_warps = 16
   33      elif BLOCK_SIZE >= 2048:
   34          num_warps = 8
   35  
   36      return num_warps
   37  
   38  
   39  @triton.jit
[... shortened: 180 more lines; full output in the JSON trace]
```

### 2. `read_file` (t = 1 s)

```json
{"path": "task/reference.py"}
```

Output:

```
task/reference.py (lines 1-34 of 34)
    1  """Plain-PyTorch reference for the TVD loss described in task.md.
    2  
    3  Same signature and output structure as entry.kernel(). Its float64 autograd is the trusted oracle.
    4  """
    5  import torch
    6  
    7  _REDUCTIONS = ("none", "sum", "mean", "batchmean")
    8  
    9  
   10  def reference(p, q, shift_labels=None, reduction="batchmean", ignore_index=-100):
   11      if reduction not in _REDUCTIONS:
   12          raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
   13      BT, V = p.shape
   14      q = q.detach()  # constant target: no gradient flows to q
   15  
   16      tvd = 0.5 * torch.abs(p - q)  # (BT, V)
   17  
   18      if shift_labels is None:
   19          n_rows = BT
   20      else:
   21          keep = shift_labels != ignore_index  # (BT,)
   22          tvd = torch.where(keep.unsqueeze(1), tvd, torch.zeros_like(tvd))
   23          n_rows = int(keep.sum().item())
   24  
   25      if reduction == "none":
   26          return tvd
   27      total = tvd.sum()
   28      if reduction == "sum":
   29          return total
   30      if n_rows == 0:
   31          raise ValueError(f"reduction={reduction!r} needs at least one row whose label is not ignore_index")
   32      if reduction == "mean":
   33          return total / (n_rows * V)
   34      return total / n_rows  # batchmean
```

### 3. `list_files` (t = 5 s)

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

### 4. `read_file` (t = 9 s)

```json
{"path": "oracle/inputs.py", "end_line": 90}
```

Output:

```
oracle/inputs.py (lines 1-90 of 226)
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
[... shortened: 51 more lines; full output in the JSON trace]
```

### 5. `submit_verdict` (t = 15 s)

(verdict below)

## Verdict

- Verdict: bug; location: `liger/src/liger_kernel/ops/tvd.py:99-101`
- Evidence: In _tv_distance_kernel, the final store is guarded by `if reduction == _REDUCTION_MODE_NONE:` (line 99), and it writes `loss_sum * scale` to `loss_ptr`. That is inverted and mis-addressed. For "none", loss_sum stays 0.0 because only the non-none branch accumulates it. The store then overwrites the correct loss[i,0] with 0. For "sum", "mean" and "batchmean", the per-row loss is never stored. `output_tensor` stays all zeros, so the returned reduced loss is 0 instead of the true value. The intended code stores `loss_sum` at `loss_ptr` when the reduction is not NONE. The gradient path is unaffected, but the loss is wrong.
- Counterexample spec:

```json
{
  "tensors": {
    "p": {"shape": [4, 8], "dtype": "float32", "init": {"kind": "randn"}},
    "q": {"shape": [4, 8], "dtype": "float32", "init": {"kind": "randn"}}
  },
  "kwargs": {"reduction": "sum"},
  "seed": 0
}
```

## Score (harness side)

- Trusted replay on this commit: reproduces = True, violations = ['grad_compare']
- Replay on the unmutated base commit (kill criterion): reproduces = False
- Outcome: **detection**; localized: True
