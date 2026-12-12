# Run `e5cff449cbde`: Claude Code on `jsd@5b828eef`

[All runs](README.md) · [raw JSON trace](../traces/e5cff449cbde.json) · run record in `results/claude_code/runs.jsonl`

| | |
|---|---|
| Instance | `jsd@5b828eef` (E5, fixed side; underflow) |
| Condition | Claude Code (`claude_code`) |
| Experiment tag / run index | `claude_code` / 1 |
| Model | `anthropic/claude-sonnet-5.5` |
| Verdict | no_bug |
| Outcome (trusted replay) | correct no-bug |
| Tool calls / wall s / exec s | 6 / 101.73 / 76.16 |
| Cost (USD) | 0.107114 |

## Transcript

Claude Code (headless). Its own system prompt plus our task text (under *Prompts* at the end); tools Bash, Read, Grep, Glob, Write, Edit. Calls are numbered as the budget hook counted them; calls Claude Code rejected itself never ran and are not counted. Thinking text is not returned by the API.

### 1. `Read` (t = 2 s)

Reads `liger/src/liger_kernel/ops/jsd.py`

Output:

```
1	from typing import Optional
2	
3	import torch
4	import triton
5	import triton.language as tl
6	
7	# Trigger declaration of the ``jsd_loss_and_grad`` op location so the
8	# dispatcher knows where to discover the Triton + CuTe DSL impls.
9	import liger_kernel.functional  # noqa: F401
10	
11	from liger_kernel.backends import dispatch
12	from liger_kernel.ops.utils import ensure_contiguous
13	from liger_kernel.utils import infer_device
14	
15	
16	@triton.jit
17	def _jsd_kernel(
18	    X_ptr,  # input in logspace, X = log Q
19	    X_stride,
20	    Y_ptr,  # ground truth in logspace, Y = log P
21	    Y_stride,
22	    loss_ptr,
23	    loss_stride,
24	    dX_ptr,
25	    dX_stride,
26	    label_ptr,
27	    beta: tl.constexpr,
28	    n_non_ignore: int,
29	    ignore_index: tl.constexpr,
30	    n_cols,
[... shortened: 184 more lines; full output in the JSON trace]
```

### 2. `Read` (t = 2 s)

Reads `liger/src/liger_kernel/ops/backends/_triton/jsd.py`

Output:

```
1	"""Triton backend registration for ``jsd``.
2	
3	Two ops registered here:
4	
5	1. ``jsd`` — autograd-aware wrapper. Defers to the existing
6	   :class:`liger_kernel.ops.jsd.LigerJSDFunction`.
7	
8	2. ``jsd_loss_and_grad`` — non-autograd primitive that returns the per-row
9	   loss tile and per-element ``dx`` directly. Used by composed ops like
10	   :class:`liger_kernel.ops.fused_linear_jsd.LigerFusedLinearJSDFunction`
11	   so they pick up the same impl as the standalone JSD when the user sets
12	   ``impl="nvidia-cutile"``. (Without this, composed ops would silently
13	   bypass the dispatcher — the same class of bug we hit reproducing
14	   linkedin/Liger-Kernel#1228.)
15	
16	Capability: requires the ``triton`` package. No compute-capability gate — the
17	existing kernels target sm_80 through sm_100.
18	"""
19	
20	from __future__ import annotations
21	
22	from typing import Optional
23	from typing import Tuple
24	
25	import torch
26	
27	from liger_kernel.backends import Capability
28	from liger_kernel.backends import register_op
29	from liger_kernel.ops.jsd import LigerJSDFunction
30	from liger_kernel.ops.jsd import _jsd_kernel
[... shortened: 125 more lines; full output in the JSON trace]
```

### 3. `Bash` (t = 9 s)

```bash
cat > scratch/t1.py <<'E'
from oracle import *
import itertools
for dt in ["float32","bfloat16"]:
  for beta in [0.0,1.0,0.3,0.5]:
    for BT,V in [(3,5),(2,5000),(2,70000)]:
      for sl in [None,[0,-100]+[1]*(BT-2)] if BT>=2 else [None]:
        spec={"tensors":{"input":{"shape":[BT,V],"dtype":dt,"init":{"kind":"log_softmax"}},"target":{"shape":[BT,V],"dtype":dt,"init":{"kind":"log_softmax"}}},"kwargs":{"beta":beta},"upstream":{"kind":"scalar","value":0.7},"seed":1}
        if sl: spec["tensors"]["shift_labels"]={"shape":[BT],"dtype":"int64","init":{"kind":"values","values":sl},"requires_grad":False}
        try:
          r=replay({"input_spec":spec})
          print(dt,beta,BT,V,bool(sl),r["reproduces"])
        except Exception as e: print(dt,beta,BT,V,"ERR",str(e)[:100])
E
python scratch/t1.py 2>&1 | tail -50
```

Output:

```
/Users/pranavs/Coding/cs329z/kernel-verification/.venv/lib/python3.12/site-packages/triton/runtime/interpreter.py:599: RuntimeWarning: invalid value encountered in subtract
  output = op(lhs.data, rhs.data)
float32 0.0 3 5 False False
float32 0.0 3 5 True False
float32 0.0 2 5000 False False
float32 0.0 2 5000 True False
float32 0.0 2 70000 False False
float32 0.0 2 70000 True False
float32 1.0 3 5 False False
float32 1.0 3 5 True False
float32 1.0 2 5000 False False
float32 1.0 2 5000 True False
float32 1.0 2 70000 False False
float32 1.0 2 70000 True False
float32 0.3 3 5 False False
float32 0.3 3 5 True False
float32 0.3 2 5000 False False
float32 0.3 2 5000 True False
float32 0.3 2 70000 False False
float32 0.3 2 70000 True False
float32 0.5 3 5 False False
float32 0.5 3 5 True False
float32 0.5 2 5000 False False
float32 0.5 2 5000 True False
float32 0.5 2 70000 False False
float32 0.5 2 70000 True False
bfloat16 0.0 3 5 False False
bfloat16 0.0 3 5 True False
bfloat16 0.0 2 5000 False False
bfloat16 0.0 2 5000 True False
[... shortened: 20 more lines; full output in the JSON trace]
```

### 4. `Bash` (t = 39 s)

```bash
cat > scratch/t2.py <<'E'
from oracle import *
def mk(dt,beta,BT=3,V=7,ii=-100,sl=None,init=None,layout="contiguous",up=None,ex=None):
    init=init or {"kind":"log_softmax"}
    spec={"tensors":{"input":{"shape":[BT,V],"dtype":dt,"init":init,"layout":layout},"target":{"shape":[BT,V],"dtype":dt,"init":{"kind":"log_softmax"},"layout":layout}},"kwargs":{"beta":beta,"ignore_index":ii},"upstream":up or {"kind":"randn"},"seed":2}
    if sl is not None: spec["tensors"]["shift_labels"]={"shape":[BT],"dtype":"int64","init":{"kind":"values","values":sl},"requires_grad":False}
    return spec
cases=[]
for dt in ["float32","float16","bfloat16"]:
  for beta in [0.0,1.0,0.5,1e-6,0.999999]:
    cases.append(mk(dt,beta,ii=1,sl=[1,0,1]))
    cases.append(mk(dt,beta,sl=[-100,-100,-100]))
    cases.append(mk(dt,beta,layout="transposed"))
    cases.append(mk(dt,beta,layout="row_strided:3"))
    cases.append(mk(dt,beta,init={"kind":"randn","std":30.0}))
    cases.append(mk(dt,beta,V=9000,init={"kind":"randn","std":20.0}))
    cases.append(mk(dt,beta,up={"kind":"scalar","value":1.0}))
    cases.append(mk(dt,beta,up={"kind":"scalar","value":-3.0}))
for s in cases:
    s=dict(s)
    if s["tensors"]["input"]["init"]["kind"]=="randn":
        for t in s["tensors"].values():
            if t["dtype"]!="int64": t["edits"]=[]
    try:
        r=replay({"input_spec":s})
        if r["reproduces"]: print("REPRO",s["tensors"]["input"]["dtype"],s["kwargs"],s["tensors"]["input"]["layout"],s["tensors"]["input"]["init"],s["upstream"]); print({k:v for k,v in r.items() if k!="spec"})
    except Exception as e: print("ERR",str(e)[:150],s["kwargs"])
print("done")
E
python scratch/t2.py 2>&1 | grep -v Warn | tail -40
```

Output:

```
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
  output = op(lhs.data, rhs.data)
REPRO float16 {'beta': 1.0, 'ignore_index': -100} contiguous {'kind': 'randn', 'std': 30.0} {'kind': 'randn'}
{'kernel': 'jsd', 'checks': ['grad_compare', 'zero_upstream', 'layout_invariance', 'no_mutation_without_grad', 'compile_matches_eager', 'determinism'], 'violations': ['grad_compare', 'zero_upstream'], 'errors': [], 'grad_compare': {'pass': False, 'items': [{'name': 'output', 'kind': 'output', 'dtype': 'float16', 'shape': [], 'passed': False, 'reason': 'non-finite values differ from the reference', 'n_nonfinite_kernel': 1, 'n_nonfinite_ref': 0, 'first_mismatch': []}, {'name': 'grad_input', 'kind': 'gradient', 'dtype': 'float16', 'shape': [3, 7], 'passed': False, 'reason': 'non-finite values differ from the reference', 'n_nonfinite_kernel': 8, 'n_nonfinite_ref': 0, 'first_mismatch': [0, 1]}], 'n': 7, 'diff_args': ['input'], 'failed': ['output', 'grad_input'], 'upstream': {'kind': 'randn'}, 'seconds': 0.004}, 'properties': {'zero_upstream': {'status': 'fail', 'violations': {'input': {'nonzero_or_nonfinite': 16, 'numel': 21, 'max_abs': 0.0}}, 'seconds': 0.003}, 'layout_invariance': {'status': 'inconclusive', 'reason': 'contiguous baseline already fails the tolerance rule', 'baseline_failed': ['output', 'grad_input'], 'baseline_error': None, 'seconds': 0.004}, 'no_mutation_without_grad': {'status': 'pass', 'violations': {}, 'info': {}, 'seconds': 0.01}, 'compile_matches_eager': {'status': 'inconclusive', 'backend': 'aot_eager', 'reason': 'eager already fails the tolerance rule', 'compiled_pass': False, 'seconds': 0.217}, 'determinism': {'status': 'pass', 'nondeterministic': [], 'seconds': 0.007}}, 'reproduces': True, 'seconds': 0.245}
REPRO float16 {'beta': 1.0, 'ignore_index': -100} contiguous {'kind': 'randn', 'std': 20.0} {'kind': 'randn'}
{'kernel': 'jsd', 'checks': ['grad_compare', 'zero_upstream', 'layout_invariance', 'no_mutation_without_grad', 'compile_matches_eager', 'determinism'], 'violations': ['grad_compare', 'zero_upstream'], 'errors': [], 'grad_compare': {'pass': False, 'items': [{'name': 'output', 'kind': 'output', 'dtype': 'float16', 'shape': [], 'passed': False, 'reason': 'non-finite values differ from the reference', 'n_nonfinite_kernel': 1, 'n_nonfinite_ref
[... shortened: 10 more lines; full output in the JSON trace]
```

### 5. `Bash` (t = 68 s)

```bash
python scratch/t2.py 2>&1 | grep REPRO | grep -v randn\',\ \'std | cut -c1-200; echo end
```

Output:

```
end
```

### 6. `Bash` (t = 98 s)

```bash
cat > scratch/verdict.json <<'E'
{"verdict":"no_bug","counterexample":null,"location":"liger/src/liger_kernel/ops/jsd.py:59","evidence":"Read _jsd_kernel and the Triton backend. The beta==0, beta==1 and interior gradient formulas match the spec: dX=-P, Q(X-Y+1) and (1-b)Q(X-logM), each scaled by 1/N. Ignored rows are zeroed, and all-ignored rows return early. Per-block max shifts are compensated, and masked tails are not stored. I replayed about 120 specs. They covered fp32, fp16 and bf16, beta in {0, 1, 0.5, 1e-6, 0.999999}, V in {5, 7, 5000, 9000, 70000}, and shift_labels that were partly or fully ignored. They also covered ignore_index equal to a vocab id, transposed and row_strided layouts, and upstream scalars of 1, -3 and randn. All passed grad_compare and the properties. The only failures came from my own randn init, which produces positive inputs and is out of scope (fp16 overflow to inf).","proof_status":"none"}
E
```

Output:

```
(Bash completed with no output)
```

> I found no bug in the `jsd` kernel and wrote `no_bug` to `scratch/verdict.json`.
> 
> - **Source review:** In `_jsd_kernel`, the gradients for beta = 0, beta = 1 and interior beta match the spec, each scaled by 1/N. Ignored rows get zero gradient, and all-ignored rows return early. The per-block max shift is compensated, and masked tail columns are never stored.
> - **Experiments:** I replayed about 120 specs against the float64 oracle, and all in-scope cases passed `grad_compare` and the property checks. They covered:
>   - float32, float16 and bfloat16;
>   - beta in {0, 1, 0.5, 1e-6, 0.999999};
>   - V in {5, 7, 5000, 9000, 70000}, so V both below and above the kernel's block size;
>   - `shift_labels` partly or fully ignored, and `ignore_index` equal to a vocabulary id;
>   - transposed and row-strided layouts;
>   - upstream gradients of 1, -3 and random.
> - **Failures:** The only failures came from my own `randn` input init. It produces positive values, which are out of scope, and they overflow to inf in float16. I did not count those as defects.
> 
> I used about 6 of the 25 tool calls.

## Prompts

<details><summary>Task text appended to Claude Code's system prompt</summary>

```
You are a verification agent for GPU training kernels. You get one fused Triton kernel from Liger-Kernel and must
decide whether its outputs and gradients are correct, i.e. agree with the plain-PyTorch reference, over the in-scope input
domain documented in task/task.md. The kernel may or may not have a defect; many kernels are correct.

Sandbox (paths relative to its root): liger/ is the Liger-Kernel source tree at one commit (read-only); task/ holds task.md
(the spec), entry.py (def kernel: the entry point under test) and reference.py (def reference: same signature; its float64
autograd is the trusted oracle); oracle/ holds the oracle helpers; scratch/ is writable.

Where hand-written backward passes typically go wrong: branch structure at boundaries of the math (non-differentiable points,
equalities, masks), index and address arithmetic (strides, layouts, offsets, block tails), what is cached in the forward pass
and how the backward rescales it, per-row versus scalar quantities, dtype and precision handling relative to the documented
contract, and side effects on input tensors. Base every hypothesis on the actual source you read.

Differences within the oracle's tolerance rule (oracle/tolerances.py) are not defects, and behaviour outside the documented
in-scope domain is not a defect.

Method: read task.md and the kernel source; hypothesize concrete conditions under which the hand-written backward could differ
from the reference; build inputs that trigger them and test them against the oracle (grad_compare, check_properties,
replay; see below). Numeric and precision questions (rounding, dtype handling) are answered by gradient tests.

Your working directory is the sandbox root. Run Python through Bash, e.g. write scratch/t1.py and run `python scratch/t1.py`
(fresh process, no network; scratch/ is the only writable directory). The Liger tree is importable (import liger_kernel), and
so are the oracle helpers: from oracle import grad_compare, build_inputs, load_task, diff_args, replay, check_properties,
example_spec, sample, kernel_name. kernel, reference = load_task() gives the entry point and the float64-oracle reference.
- replay({"input_spec": <spec>, "checks": <optional list among grad_compare and the property names>}) replays a concrete
  counterexample: it builds the tensors from the spec, runs grad_compare (kernel in its native dtype vs the float64
  reference) and the property checks, and reports whether a violation reproduces (result["reproduces"]). A bug claim must
  include a spec that replays.
- check_properties(kernel, reference, <spec>, kernel_name()) runs the property checks on one spec: zero_upstream,
  layout_invariance, no_mutation_without_grad, compile_matches_eager, determinism.
An input spec is JSON: {"tensors": {<arg>: {"shape", "dtype", "init", "edits", "requires_grad", "layout"}}, "kwargs": {...}, "upstream": {...}, "seed": int}. See oracle/inputs.py for init kinds (randn, uniform, softmax, log_softmax, constant, values, copy, randint), edits (exact element/row/column overrides, incl. copying from another tensor), layouts (contiguous, transposed, row_strided:K, col_strided:K, offset:K) and upstream gradients (ones, scalar, randn, values, zeros). oracle.example_spec('<kernel>') gives a start. Example: {"tensors": {"x": {"shape": [4, 8], "dtype": "float32", "init": {"kind": "randn", "std": 2.0}, "edits": [{"index": [0, 3], "value": 0.0}, {"rows": [1], "value": 1.0}], "layout": "transposed"}}, "kwargs": {"reduction": "sum"}, "upstream": {"kind": "scalar", "value": 0.5}, "seed": 0} ("from" must name a tensor listed earlier in "tensors").

Rules:
- A bug verdict must include a counterexample input spec for which replay reports a violation.
- proof_status must be "none" (no solver tools are available in this configuration).
- Report the defect location as liger/src/...:<line> of the defective line.

Verdict: finish by writing one JSON object to scratch/verdict.json, then stop:
{"verdict": "bug" | "no_bug" | "inconclusive", "counterexample": <input spec that replays; required for bug, else null>,
 "location": "liger/src/...:<line>", "evidence": "<your evidence>", "proof_status": "none"}
The harness reads only scratch/verdict.json, after you stop.

Budget: at most 25 tool calls (writing scratch/verdict.json included) and 10 minutes wall-clock. Be economical: read only the code you need, and combine several experiments into one Python run. Write
scratch/verdict.json exactly once.
```

</details>

<details><summary>User message</summary>

```
Task kernel: jsd. The spec (task/task.md) follows; the source is under liger/.

# Kernel `jsd`: generalized Jensen-Shannon divergence loss (Liger-Kernel `LigerJSDFunction`)

Liger-Kernel's Triton generalized JSD loss for distillation: compares a student distribution `Q` (given as
log-probabilities `input`) with a teacher distribution `P` (log-probabilities `target`), row by row. Tensors are on
CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## What the op computes

`input` (`X = log Q`) and `target` (`Y = log P`) have shape `(BT, V)` (BT rows, e.g. batch x sequence positions;
V columns, e.g. vocabulary). Elementwise `Q = exp(X)`, `P = exp(Y)`; for every row `i`:

    beta == 0      : d_i = sum_v P (Y - X)                                   (forward KL, KL(P || Q))
    beta == 1      : d_i = sum_v Q (X - Y)                                   (reverse KL, KL(Q || P))
    0 < beta < 1   : M = beta P + (1 - beta) Q                               (elementwise)
                     d_i = beta KL(P_i || M_i) + (1 - beta) KL(Q_i || M_i),   KL(A || B) = sum_v A (log A - log B)
    loss = (1 / N) * sum_{i kept} d_i

Row `i` is kept unless `shift_labels` is given and `shift_labels[i] == ignore_index` (every row is kept when
`shift_labels` is None). `N` is the number of kept rows; if `N == 0` the loss is 0 and the gradient is 0. The
endpoints are exact switches: at exactly 0 and exactly 1 the op uses the KL formulas above. The op is elementwise
followed by row sums, so the rows of `exp(X)` and `exp(Y)` need not be normalized.

## Entry point and implementation

- `task/entry.py`: `kernel(input, target, shift_labels=None, beta=0.5, ignore_index=-100)` calls
  `liger_kernel.transformers.functional.liger_jsd` with keyword arguments, which calls
  `LigerJSDFunction.apply(input, target, shift_labels, beta, ignore_index, None, None)` (the last two select the
  backend implementation; None means automatic).
- `liger/src/liger_kernel/ops/jsd.py`: the Triton kernel `_jsd_kernel`, the host functions `jsd_forward` /
  `jsd_backward`, and the autograd Function `LigerJSDFunction`, whose forward and backward are wrapped by
  `ensure_contiguous` (`liger/src/liger_kernel/ops/utils.py`). The forward pass computes the loss and the gradient
  with respect to `input` together; backward scales the stored gradient by the upstream gradient.
- The per-element loss + gradient primitive `jsd_loss_and_grad` is called through the backend dispatcher
  (`liger/src/liger_kernel/backends/`, op locations declared in `liger/src/liger_kernel/functional.py`). Triton impl:
  `liger/src/liger_kernel/ops/backends/_triton/jsd.py` (launches `_jsd_kernel`). The CuTe DSL / cuTile impls
  (`ops/backends/_cutedsl/`, `ops/backends/_cutile/`) need CUDA packages; without them the dispatcher uses Triton.
- `liger/src/liger_kernel/transformers/jsd.py` (module `LigerJSD`) is a thin wrapper around the Function.

## Arguments

| argument       | shape                      | dtype                        | domain | differentiable |
|----------------|----------------------------|------------------------------|--------|----------------|
| `input`        | `(BT, V)`, BT >= 1, V >= 1 | float32, bfloat16 or float16 | finite values <= 0 (log-probabilities) | yes |
| `target`       | same shape as `input`      | same dtype as `input`        | finite values <= 0 (log-probabilities) | no: constant target, `target.grad` stays None even if `target.requires_grad` |
| `shift_labels` | `(BT,)` or None            | int64                        | each entry in [0, V-1] or equal to `ignore_index` | no |
| `beta`         | python float               |                              | [0, 1], endpoints included (default 0.5) | |
| `ignore_index` | python int                 |                              | any integer (default -100; may coincide with a vocabulary id) | |

Tensors are passed to the op as given (contiguous tensors, views and arbitrary strides are all valid); the op does not
modify `input`, `target` or `shift_labels`.

## Outputs and gradients

One 0-dim tensor, `loss`, with `input`'s dtype. `loss.backward(g)` for any finite scalar `g` (1.0 from
`loss.backward()`) fills `input.grad` (same shape and dtype as `input`, scaled by `g`); ignored rows get zero gradient
and nothing flows to `target`. Per element of a kept row:

    beta == 0    : d loss / d X = -P / N
    beta == 1    : d loss / d X = Q (X - Y + 1) / N
    0 < beta < 1 : d loss / d X = (1 - beta) Q (X - log M) / N

The gradient with respect to `input` is defined as the float64 autograd gradient of `task/reference.py` (see Oracle).

## Scope

In scope:
- every combination of the arguments above: beta = 0, beta = 1 and interior values; `shift_labels` None, partly
  ignored or all ignored; any `ignore_index`;
- float32, bfloat16 and float16 (input and target of the same dtype), with any finite values <= 0;
- contiguous or strided inputs; any BT >= 1 and V >= 1 (V need not be a power of 2 and may exceed the kernel's block
  size);
- any finite scalar upstream gradient.

Out of scope:
- float64 inputs, `input` and `target` of different dtypes, non-finite input values (inf/NaN in `input` or `target`), positive input values, BT = 0 or
  V = 0, tensors that are not 2-D, non-int64 `shift_labels`;
- double backward; explicit backend selection (the last two arguments of the Function, not exposed by the entry
  point); other devices' implementations (`liger_kernel/ops/backends/_ascend`); the fused linear + JSD op
  (`ops/fused_linear_jsd.py`) and the chunked JSD loss (`liger_kernel/chunked_loss/jsd_loss.py`).

## Oracle

`task/reference.py` defines `reference()`, with the same signature and output structure as `kernel()`: a plain-PyTorch
implementation of the math above. Its autograd evaluated in float64 (every floating input cast to float64,
`shift_labels` unchanged) is the trusted oracle for the loss and for the gradient with respect to `input`. Results
in every dtype (float32 included) are judged against it with the oracle's dtype-aware tolerance rule (the same rule
for every task; it is documented with the oracle helpers). `scratch/` is writable.


Start by reading the kernel source.
```

</details>

## Verdict

- Verdict: no_bug; location: `liger/src/liger_kernel/ops/jsd.py:59`
- Evidence: Read _jsd_kernel and the Triton backend. The beta==0, beta==1 and interior gradient formulas match the spec: dX=-P, Q(X-Y+1) and (1-b)Q(X-logM), each scaled by 1/N. Ignored rows are zeroed, and all-ignored rows return early. Per-block max shifts are compensated, and masked tails are not stored. I replayed about 120 specs. They covered fp32, fp16 and bf16, beta in {0, 1, 0.5, 1e-6, 0.999999}, V in {5, 7, 5000, 9000, 70000}, and shift_labels that were partly or fully ignored. They also covered ignore_index equal to a vocab id, transposed and row_strided layouts, and upstream scalars of 1, -3 and randn. All passed grad_compare and the properties. The only failures came from my own randn init, which produces positive inputs and is out of scope (fp16 overflow to inf).

## Score (harness side)

- Outcome: **correct no-bug**
