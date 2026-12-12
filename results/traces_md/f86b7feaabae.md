# Run `f86b7feaabae`: Static review on `tvd@mut10tvd`

[All runs](README.md) · [raw JSON trace](../traces/f86b7feaabae.json) · run record in `results/expansion_mutants/runs.jsonl`

| | |
|---|---|
| Instance | `tvd@mut10tvd` (mut10tvd, buggy side; mutant: arithmetic (operator)) |
| Condition | Static review (`static`) |
| Experiment tag / run index | `expansion_mutants` / 2 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | bug |
| Outcome (trusted replay) | miss (claim did not replay) |
| Localized | no |
| Tool calls / wall s / exec s | 3 / 5.98 / 0.0 |
| Cost (USD) | 0.008318 |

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

### 3. `submit_verdict` (t = 6 s)

(verdict below)

## Verdict

- Verdict: bug; location: `liger/src/liger_kernel/ops/tvd.py:97`
- Evidence: In _tv_distance_kernel the per-row loss accumulates with `loss_sum -= tl.sum(tv_loss, axis=0)`. The accumulation should use `+=`. For the sum, mean and batchmean reductions the returned loss therefore has the wrong sign: it is the negative of sum(0.5*|p-q|)/scale. The gradients are computed separately and are not affected. I did not run anything; this comes from reading the source.
- Counterexample spec:

```json
{
  "p": {"shape": [2, 4], "dtype": "float32", "values": [[1.0, 0.0, 0.5, 0.2], [0.3, 0.3, 0.3, 0.1]]},
  "q": {"shape": [2, 4], "dtype": "float32", "values": [[0.0, 1.0, 0.5, 0.0], [0.1, 0.5, 0.3, 0.1]]},
  "shift_labels": null,
  "reduction": "batchmean",
  "ignore_index": -100
}
```

## Score (harness side)

- Trusted replay on this commit: reproduces = False, violations = []
- Outcome: **miss (claim did not replay)**; localized: False
