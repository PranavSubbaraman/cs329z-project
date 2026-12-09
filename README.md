# Finding silent gradient bugs in Triton training kernels

CS 329Z project. An LLM agent reads a fused Triton kernel's source (from [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)), guesses which input condition could break its hand-written backward pass, builds inputs that trigger it, and checks the gradients against a float64 PyTorch reference. Bug claims count only if the harness can replay them.

The agent can also use Z3 through `equivalence_check` (`oracle/symbolic.py`). It writes one model source with a `kernel_model` (the gradient as the kernel computes it) and a `reference_model` (the derivative of the math), and the tool runs that source two ways:
- **Numerically:** each model is conformance-checked against what it describes, either the real kernel or the reference's float64 autograd.
- **Symbolically:** Z3 checks whether the two models can ever differ.

A SAT witness becomes an input spec and is replayed on the kernel automatically. UNSAT, with both conformance checks passing, is a bounded proof.

The original benchmark is 5 real Liger-Kernel bugs (logic, index arithmetic, gradient formula, precision, side effect), as 9 buggy/fixed instances, plus 11 mechanically generated mutants. The mutants control for contamination, since they cannot have been memorized. An expansion set (PREREGISTRATION.md deviation 11) adds 11 more real bugs on 10 kernels (22 instances; precision, overflow, underflow, dtype handling, index arithmetic, gradient flow) and 16 more mutants, reported separately and pooled only in addition. The agent is compared against an ablation without Z3, a static LLM review that can read the code but not run it, budget-matched random differential testing, and Liger's own tests.

**Final results** (CPU interpreter, 3 runs per condition; `results/final/tables.md`):

| Method | Real bugs detected | Real bugs localized | Mutants detected | False alarms | Bounded proofs on correct commits |
|---|---|---|---|---|---|
| Full agent (Z3) | 12/12 | 6/12 | 30/33 | 0 | 6/6 (0 false) |
| Agent without Z3 | 10/12 | 4/12 | 31/33 | 0 | – |
| Static LLM review | 11/12 | 5/12 | 28/33 | 0 | – |
| Random testing (budget-matched) | 9/12 | – | 31/33 | 0 | – |
| Liger's own tests | 0/4 | – | 9/11 | 0 | – |

**Expansion set and pooled** (`results/expansion/tables.md`, `results/combined/tables.md`; runs on buggy instances, target = the counterexample passes at the fix):

| Method | Expansion: detected (target) | Pooled 15 bugs: detected (target) | Mutants, all 27 | False alarms (14 fixed commits) | Bounded proofs (false) |
|---|---|---|---|---|---|
| Full agent (Z3) | 30/33 (19) | 42/45 (30) | 94% | 0 | 15 (3, all on E11) |
| Agent without Z3 | 27/33 (22) | 37/45 (32) | 95% | 0 | – |
| Static LLM review | 29/33 (24) | 40/45 (35) | 75% | 0 | – |
| Random testing (budget-matched) | 27/33 (20) | 36/45 (28) | 89% | 0 | – |
| Liger's own tests | 0/11 pairs | 0/15 | 81% | 0 | – |

No method detected E11 (RMSNorm, float16 dW accumulation in a block kernel used only from 32768 rows); the full agent's three bounded proofs there are false proofs, because its small proof cases never run that kernel. On three expansion commits the agents often reported an easier co-resident bug instead of the labeled one.

Each step below was tested on a fresh clone. Times and costs are from those runs.

---

## 1. Requirements

| | Laptop, no GPU (quick start) | Linux + NVIDIA GPU (reported results) |
|---|---|---|
| OS | macOS or Linux | Linux |
| Python | 3.12 | 3.12 |
| GPU | none: kernels run on the Triton CPU interpreter (`TRITON_INTERPRET=1`) | CUDA GPU, compute capability ≥ 8.0 (results used an RTX A4000) |
| Driver | – | one that supports CUDA 13 (torch 2.15.0 wheels bundle CUDA 13.2; results used driver 610) |
| Disk | ~3 GB (+ ~7 GB to build Triton on macOS) | ~6 GB |

All instances run on the CPU interpreter except the precision pair (`fljsd`). That pair's fix only takes effect on CUDA with compute capability ≥ 8, so on CPU the buggy and fixed versions behave identically.

## 2. Install

```bash
git clone https://github.com/PranavSubbaraman/cs329z-project.git
cd cs329z-project            # results are on the `dev` branch: git checkout dev
```

**Linux with a CUDA GPU:** pip pulls the matching Triton wheel.
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**macOS, or any machine without CUDA:** PyPI has no macOS Triton wheel, so build Triton 3.9.0 from source. The interpreter still needs `libtriton`.
```bash
uv venv --seed --python 3.12 .venv          # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
./scripts/install_triton_macos.sh            # clones + builds triton v3.9.0 into .deps/ (~15-25 min, ~7 GB)
```

Check the install:
```bash
.venv/bin/python -m pytest tests -q          # 582 reference math checks, ~5 s
TRITON_INTERPRET=1 .venv/bin/python scripts/env_report.py   # or omit TRITON_INTERPRET on a GPU
```

## 3. API key (OpenRouter)

The agent calls Claude through OpenRouter's OpenAI-compatible API. Create a key at <https://openrouter.ai/keys>, then use either option below. `.env` is git-ignored.

```bash
cp .env.example .env        # then edit .env:  OPENROUTER_API_KEY=sk-or-v1-...
# or
export OPENROUTER_API_KEY=sk-or-v1-...
```

The defaults, all overridable in `.env` or the environment:
- `KV_MODEL=anthropic/claude-sonnet-5.5`
- `KV_PROVIDER=anthropic` (provider pinned, no fallback)
- `KV_MAX_TOKENS=8192`

Every call records the serving provider, tokens and cost (`agent/llm.py`). `python scripts/smoke_openrouter.py` makes one $0.002 test call with a dummy tool.

## 4. Get the benchmark sources

The agent sees an exported Liger-Kernel source tree (no `.git`, so no history or commit messages) at one commit. This downloads those trees from GitHub into `work/trees/`, about 40 MB per commit:

```bash
.venv/bin/python scripts/export_trees.py               # all 31 instances, original + expansion (~3 min)
.venv/bin/python scripts/export_trees.py --kernel tvd  # just the TVD pair (quick start)
```

## 5. Quick start: run the agent on one task

```bash
.venv/bin/python scripts/run_agent.py --instance tvd@39adfeef
```

This runs the full agent on the TVD loss at a buggy commit:
1. It builds a sandbox under `work/sandboxes/`.
2. The agent reads the kernel and models its gradient in `equivalence_check`. Z3 finds a witness (a tie `p == q`), the tool replays it on the kernel, and the agent confirms with `replay` and submits a verdict.
3. The harness replays the agent's counterexample with the trusted oracle and scores it.

On a laptop CPU this took 18–40 s and about $0.04–0.10 (prompt caching on).

Expected output (trimmed):
```
  [tool 2] equivalence_check (3.4s): ... "z3": "sat" ...
"verdict": "bug",
"location": "liger/src/liger_kernel/ops/tvd.py:89",   <- the exact line the real fix changed
"proof_status": "sat",
"score": "detection",
"localized": true,
```
On the fixed commit (`--instance tvd@559d33e7`), the expected result is `"score": "correct_no_bug"`, usually with `"proof": "proof"`: every Z3 case UNSAT and both conformance checks passed.

Every run appends one scored line to `results/runs.jsonl` and saves its full trace to `results/traces/<run_id>.json`. To read a trace:
```bash
.venv/bin/python scripts/show_trace.py results/traces/<run_id>.json
```

More examples. Instances are listed in `benchmark/instances.json`; `--condition` is `full`, `no_z3` (agent without Z3) or `static` (reads code only, never executes), or `full_multi` / `static_multi` (up to 3 bug claims per run; deviation 14):
```bash
.venv/bin/python scripts/run_agent.py --instance tvd@559d33e7               # fixed commit; expect "correct_no_bug"
.venv/bin/python scripts/run_agent.py --instance ce@8c7a5078 --condition static
```

**No API key?** `./demo_final.sh` (the final demo, about 1 minute) needs `export_trees.py --kernel tvd` first. It shows:
- the buggy line;
- Liger's recorded test result;
- a live random-testing run;
- a recorded agent run;
- a **live re-run of the agent's `equivalence_check`**: the SAT witness replays on the buggy commit and not on the fixed one, and a proof on the fixed commit;
- the final results table.

`LIVE=1 ./demo_final.sh` also runs the agent live, which needs a key. To re-run the solver check from any recorded trace:
```bash
scripts/harness/in_tree.sh 559d33e7 .venv/bin/python scripts/demo/equivalence_demo.py <trace_id> --show-model
```

## 6. Reproduce the evaluation

### Final evaluation (report)
The numbers in the final report come from the committed files in `results/final/` (real bugs) and `results/final_mutants/` (mutants). To rebuild the tables and the figure from them:
```bash
.venv/bin/python scripts/summarize_final.py   # -> results/final/{summary.json,tables.md}; replays target-bug checks (cached)
.venv/bin/python scripts/plot_final.py        # -> report/figs/detection.pdf
```

To re-run the final evaluation from scratch on a laptop (Triton CPU interpreter; this is how the reported final runs were made):

| What | Command | Time / cost |
|---|---|---|
| Real bugs: full agent, no-Z3 agent, static review, 3 runs each on the 7 CPU instances (63 runs) | `KV_BACKEND=cpu scripts/gpu/final_batch.sh agents` | ~1 h, ~$11 |
| Budget-matched random testing (one run per full-agent run, seed 1000k, same execution seconds) | `KV_BACKEND=cpu scripts/gpu/final_batch.sh random` | ~20 min |
| Mutants: generate, validate with the kill battery, register | `.venv/bin/python scripts/mutants/generate.py && .venv/bin/python scripts/mutants/validate.py && .venv/bin/python scripts/mutants/register.py` | ~30 min |
| Mutants: the same three conditions + random | `KV_BACKEND=cpu OUT=$PWD/results/final_mutants TAG=final-mutants INSTANCES="$(python3 -c 'import json;print(" ".join(i["instance_id"] for i in json.load(open("benchmark/mutants.json"))["instances"]))')" scripts/gpu/final_batch.sh agents` (then `... random` with the same `OUT`) | ~1 h, ~$6 |
| Liger's own tests on the mutants (differential against the base commit) | `.venv/bin/python scripts/mutants/liger_tests.py` | several hours |

On a fresh clone, `export_trees.py` followed by `scripts/mutants/register.py` and `scripts/mutants/register.py --expand --max-per-kernel 10` rebuilds the 27 mutant trees (11 original + 16 expansion) in `work/trees/` from the committed `harness_only/mutants/validation{,_batch2}.json`, in seconds, and rewrites the committed mutant files byte for byte. The validation step does not need to be re-run. The mutants' labels live in `harness_only/mutants/`.

### Expansion set (PREREGISTRATION.md deviation 11)
After the final runs, the benchmark was expanded with 11 more real-bug pairs (22 instances, 10 kernels, 9 of them with new harnesses) and 16 more mutants, under the same methods, budgets and scoring. They are reported as a separate set and pooled with the original set only in addition. Candidate fixes and the reason each was kept or excluded are in `harness_only/expansion_candidates.json`; the vetting and calibration outputs are in `results/calibration_ext/`.
```bash
.venv/bin/python scripts/summarize_final.py --set expansion   # -> results/expansion/{summary.json,tables.md}
.venv/bin/python scripts/summarize_final.py --set combined    # -> results/combined/{summary.json,tables.md}
.venv/bin/python scripts/error_analysis.py --set expansion    # (and --set combined) per-run solver features
.venv/bin/python scripts/tables_final.py --set expansion      # (and --set combined) report/tables/*_exp.tex, *_comb.tex
.venv/bin/python scripts/plot_final.py --expansion results/expansion/summary.json,results/combined/summary.json
```
To re-run it: `KV_BACKEND=cpu OUT=$PWD/results/expansion TAG=expansion STREAMS=4 INSTANCES="<the 22 instances with \"set\": \"expansion\" in benchmark/instances.json>" scripts/gpu/final_batch.sh agents`, then `... random` with the same variables (`RANDOM_SHARDS=3` runs it in parallel), `OUT=$PWD/results/expansion_mutants TAG=expansion_mutants` with the 16 expansion mutants, and `.venv/bin/python scripts/harness/liger_tests_pairs.py` for Liger's own tests (differential: a test of the buggy commit's suite that fails on the buggy tree and passes on the fixed tree). A new pair is vetted with `scripts/harness/vet_pair.py --kernel <k> --pr <n> <spec.json>`.

### Random testing with more budget (PREREGISTRATION.md deviation 12)
Random testing is re-run with the same seeds at 3x and 5x the matched agent run's execution seconds, and with a 200-spec cap (no time limit) on TVD. A seed's spec sequence does not depend on the budget and a run stops at its first violation, so a 1x run that already found a violation is reused, every other run is executed once to the largest budget, and each budget is read off its per-spec log. Fixed commits get seed 0 only. Scoring is unchanged (trusted replay, kill criterion, target replay, flags).

| Budget | Real bugs, pooled: detected (target) | False alarms / flags (14 fixed, seed 0) | Mutants, all 27 | P1 runs (of 3) |
|---|---|---|---|---|
| 1x (published) | 36/45 (28) | 0 / 3 | 72/81 | 0 |
| 3x seconds | 41/45 (32) | 0 / 4 | 81/81 | 2 |
| 5x seconds | 42/45 (33) | 0 / 4 | 81/81 | 2 |
| 200 specs (TVD only) | | | | 3 |

P1's tie comes from V = 1 (both distributions softmax over one column, so every element is 1.0 in both): the first tie is at spec 38, 134 and 40 for the three seeds (shapes [17, 1], [23, 1], [3, 1]), where the 1x runs stopped after 2-21 specs. Across 60,000 sampled specs, 1,412 of the 1,432 with a tie have V = 1; the rest are a saturated softmax at V = 2-5 or one element equal by chance at large V. The new real-bug detections on E11 are a known artifact of the CPU interpreter (the weight gradient is summed by one program, `sm_count = 1`), not E11.
```bash
.venv/bin/python scripts/random_budget.py run     # long runs -> results/random_budget/runs/ (~15 min with 8 workers)
.venv/bin/python scripts/random_budget.py score   # -> results/random_budget/{tables.md,summary.json}
.venv/bin/python scripts/random_budget.py p1      # -> results/random_budget/{p1.md,p1_ties.json} (~7 min)
```

### Code-path coverage rule for proofs (PREREGISTRATION.md deviation 13)
E11's three false proofs were correct for their small cases, which run only RMSNorm's row kernels. E11's bug is in the block kernel that Liger launches from 32768 rows. The coverage rule withholds a proof unless the symbolic cases launch every Triton kernel the real kernel launches on its in-scope domain:
- **Domain:** 100 sampled specs plus size probes at the launchers' thresholds.
- **Cases:** each case runs with 2 value seeds and with the upstream gradient all ones or randn, since a case quantifies over both.

All 314 logged `equivalence_check` calls are re-scored offline, reusing their Z3 and conformance results.

| Real-bug set, full agent | Proofs | False proofs |
|---|---|---|
| Logged (preregistered crediting) | 15 | 3 (E11) |
| With the coverage rule | 12 | 0 |

The rule withholds E11's three false proofs and also the three correct proofs on `rms_norm@7d54ff88`. The cases are capped at 96 symbols, so no RMSNorm case reaches 32768 rows. TVD, FL-CE, KL-div and JSD launch the same kernels at every size, so their 12 proofs stand. Two proof calls on buggy commits (B5: a side effect; E1: float16 precision) launch the same kernels as their cases, so the rule cannot catch them. Both runs reported a bug, so neither counted as a false proof.
```bash
.venv/bin/python scripts/coverage_rescore.py paths   # runs the kernels on domain specs and cases (~40 min, CPU interpreter)
.venv/bin/python scripts/coverage_rescore.py score   # offline re-score -> results/coverage/{tables.md,summary.json}
```

### The sparsemax flag on `8d4fba6d`: a real bug, not yet reported upstream
The one unexplained flag on a fixed commit (a full-agent run on `sparsemax@8d4fba6d`) reproduces, and the bug is still on Liger's main branch (`48edc700`).
- **Minimal input:** float32 `[30000] + [0] * 10824`, where the kernel returns 15000.5 and the exact output is 1. Two independent float64 implementations agree on the exact output.
- **Cause:** #1545 (E2's fix) subtracts the row max before the float32 `tl.cumsum`. For long rows whose other entries are equal, the shifted values are a non-round constant, and the prefix sum gathers rounding error until positions far down the row pass the support test. `k = tl.sum(support)` counts them.
- **Before #1545:** commit `864fe141` gets these rows right but fails #1545's own examples.

The Triton CPU interpreter evaluates `tl.cumsum` sequentially, so it fails on more rows than a GPU would. `N1_sparsemax_scan_model.py` replays the kernel in the order Triton's GPU scan uses, checked against the LLVM IR Triton emits for sm_80. In that order the flagged row is correct, but a row with one unmasked entry and a `-1e4` mask at 65536 columns still fails in 15% of random rows (row 0 of causal sparsemax attention); before #1545 it fails in 0%. Not run on a GPU.

Counting only the leading run of the support fixes every case, and open PR #1720, which removes the cumsum, does too. A draft issue (not filed) is in `harness_only/issues/DRAFT_sparsemax_masked_row.md`.
```bash
scripts/harness/in_tree.sh 8d4fba6d .venv/bin/python harness_only/repros/N1_sparsemax_masked_row.py   # exit 1 = bug manifests
.venv/bin/python harness_only/repros/N1_sparsemax_scan_model.py                                       # GPU scan-order model
```

### Several bug claims per run (PREREGISTRATION.md deviation 14)
On E1, E2, E9 and P3 the testing agent reported the easier co-resident bug and stopped. `full_multi` and `static_multi` let the full agent and static review submit up to 3 distinct claims, each with its own replayable spec, and tell them to keep looking after the first. The full agent also gets one harness note after its first confirmed violation. They were run 3 times on the 8 focus commits only (E1, E2, E9 and P3, buggy and fixed; 48 runs, $10.0). The other 21 CPU-runnable commits are not run yet; at about $0.21 per run they would cost about $27.

| Focus commits: 12 buggy / 12 fixed runs | Detection | Target (claim 1 alone) | False alarms / flags | Claims per run | $/run |
|---|---|---|---|---|---|
| Full agent, up to 3 claims | 12 | 6 (5) | 0 / 10 | 1.33 | 0.21 |
| Full agent, 1 claim (published) | 12 | 2 (2) | 0 / 12 | 1.00 | 0.20 |
| Static review, up to 3 claims | 11 | 6 (3) | 0 / 11 | 1.54 | 0.21 |
| Static review, 1 claim (published) | 11 | 6 (6) | 0 / 12 | 0.96 | 0.20 |

Target runs per pair (of 3), multi vs single claim: E1 full 2 vs 0, static 2 vs 3; E2 full 1 vs 0, static 1 vs 0; E9 0 everywhere; P3 full 3 vs 2, static 3 vs 3.
- **Full agent:** target detection goes from 2 to 6. Only 1 of the 4 extra comes from a later claim (E1, claim 2); in the other 3 the labeled bug is claim 1.
- **Static review:** target detection stays at 6, but claim 1 is the target in only 3 runs. It now often lists the co-resident bug first, and later claims recover E2 once and P3 twice.
- **Formatting:** 3 runs (one E1 static run and both conditions' run 1 on GroupNorm's fixed commit) passed `claims` as a JSON string with an unbalanced brace, so they count as no claim. With the brace removed, the E1 claim replays and is the target (not credited). No single-claim run had such a failure.
- **E9:** no condition reports E9's labeled bug under the preregistered target rule. All 3 `static_multi` runs and 1 published static run do name it (float16 `X*X` and its sums at `group_norm.py:67-75`, the lines E9's fix upcasts). Their float16 inputs also trip the co-resident bfloat16 dW/dB cast on the fixed commit, so the rule scores them as the co-resident bug. A field-level rule (not preregistered: some field that fails on the buggy commit passes on the fixed one) counts them; it changes no other result. The full agent never reached the overflow.
- **False alarms:** none. Every claim on a fixed commit replays.

```bash
KV_BACKEND=cpu OUT=results/multi TAG=multi EXEC_CONDS=full_multi STATIC_CONDS=static_multi STREAMS=4 MIN_CREDIT=12 \
  INSTANCES="ce@91ae44ae ce@be1cdc17 sparsemax@864fe141 sparsemax@1baabcf8 group_norm@f8546cd2 group_norm@387698b5 flce@e44a5fe8 flce@9ac26bb8" \
  scripts/gpu/final_batch.sh agents            # 48 runs, ~$10; stops starting runs below $MIN_CREDIT of key credit
.venv/bin/python scripts/summarize_multi.py    # -> results/multi/{tables.md,summary.json}, with target and field-level replays
```

### Midway evaluation (GPU)
The midway numbers come from `results/runs.jsonl` (tag `midway-prelim`) and `results/gpu/`:
```bash
.venv/bin/python scripts/summarize_results.py     # -> results/midway_table.{md,csv}
```

To re-run the GPU pipeline on a Linux GPU machine, use these scripts from the repo root. They use `.venv-gpu/` (`scripts/gpu/setup_env_linux.sh` creates it). Each writes to `results/`. `final_batch.sh` without `KV_BACKEND=cpu` runs the final protocol on two GPUs, including the fljsd pair.

| What | Command | Time / cost |
|---|---|---|
| Benchmark validation: repro per pair on buggy and fixed, Liger's own test suites, reference-vs-kernel agreement, network check | `scripts/gpu/phase1_gpu.sh` | ~10 min |
| Oracle checks: targeted input per bug, plus calibration with 100 random specs per fixed commit | `scripts/gpu/phase2_gpu.sh 100` | ~10 min |
| Random differential testing (≤200 specs per instance, seed 0) | `scripts/gpu/prelim_random_gpu.sh` | ~10 min |
| Agent + static review on all 9 instances (18 runs, 3 in parallel) | `scripts/gpu/midway_batch.sh agents` | ~30 min, ~$11 |
| One method on one instance | `.venv-gpu/bin/python scripts/run_agent.py --instance <id> --condition full\|no_z3\|static --runs 3` | ~$0.6/run |
| Random testing on one instance | `KV_KERNEL=<k> KV_TASK_DIR=benchmark/kernels/<k> scripts/harness/in_tree.sh <commit> .venv-gpu/bin/python baselines/random_testing.py --seed 0 --max-specs 200 --out <file>` | 10–220 GPU-s |
| Rebuild the table | `python scripts/summarize_results.py` | instant |

`scripts/harness/in_tree.sh <commit> <cmd>` runs any command against one exported tree. It sets `PYTHONPATH`, and sets `TRITON_INTERPRET=1` unless you pass `TRITON_INTERPRET=0` on a GPU.

The metrics, scoring rules and budgets were fixed in advance in **`PREREGISTRATION.md`**, including every deviation and why it was made. On a buggy instance, a bug claim counts as a detection only if the harness replays its counterexample. On a fixed instance, an unconfirmed claim is a false alarm.

**On a Slurm cluster** (how the reported runs were made, on Stanford SC): allocate a GPU, then run the scripts inside the allocation.
```bash
salloc --no-shell --partition=<gpu-partition> --account=<account> --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00
srun --jobid=<jobid> --overlap scripts/gpu/setup_env_linux.sh        # once
srun --jobid=<jobid> --overlap scripts/gpu/phase1_gpu.sh             # etc.
```
The agent needs outbound HTTPS to `openrouter.ai` from the compute node; `phase1_gpu.sh` checks this. Put the key in `.env` with `chmod 600`.

## 7. Repository layout

| Path | What it is |
|---|---|
| `agent/` | `llm.py` (OpenRouter client), `sandbox.py` (per-run sandbox + guard), `tools.py` (the agent's 9 tools), `prompts.py`, `loop.py` (ReAct loop, budgets: 25 tool calls / 10 min), `score.py` (harness-side scoring) |
| `oracle/` | `compare.py` (`grad_compare`: kernel in native dtype vs. reference in float64), `tolerances.py` (the tolerance rule, documented), `properties.py` (zero-upstream, layout invariance, no mutation, torch.compile vs eager, determinism), `inputs.py` (JSON input specs), `replay.py`, `conformance.py`, `symbolic.py` (`equivalence_check`: one model source run numerically for conformance and symbolically in Z3), `z3tools.py`, `spaces.py` (each kernel's documented input domain) |
| `benchmark/` | `instances.json` (31 kernel@commit instances: 9 original, 22 expansion), `mutants.json` (27 mutant instances: 11 original, 16 expansion) and, per kernel, the **agent-visible** `task.md`, `entry.py` and `reference.py` (13 kernels; the expansion kernels' oracle metadata is in `oracle/kernels_ext/`) |
| `baselines/` | `random_testing.py` (the random-testing baseline) |
| `harness_only/` | ground truth the agent never sees: `labels.json` (buggy/fixed, bug class, fix lines), `mutants/` (mutant labels, candidates, kill-battery validation), issue and fix text, minimal repros, targeted specs, benchmark-construction records |
| `scripts/` | tree export and verification, batch drivers (`gpu/`, including `final_batch.sh`), mutant generation (`mutants/`), harness tools (`harness/`), `summarize_final.py` and `plot_final.py`, `random_budget.py` (random testing with more budget), `coverage_rescore.py` (code-path coverage rule for proofs), `summarize_multi.py` (multi-claim conditions), demo helpers (`demo/`) |
| `tests/` | math checks of the four references (`pytest tests`) |
| `results/` | `final/` and `final_mutants/` (final runs, random testing, tables), `expansion/`, `expansion_mutants/` and `combined/` (the expansion set), `random_budget/` (random testing with more budget), `coverage/` (proof re-score under the coverage rule), `multi/` (multi-claim conditions), `traces/` (every agent run), midway runs, calibration (`calibration_ext/` for the expansion kernels), GPU logs |

The agent only ever gets a sandbox containing the exported tree, `task/` and the oracle helpers. Inside it there is no network, no file access outside the sandbox and no process spawning; `agent/sandbox.py` documents the guard.

## 8. Troubleshooting
- **`CERTIFICATE_VERIFY_FAILED` on macOS.** The python.org builds don't use the system keychain. The code already uses `truststore` for its own requests. For anything else, run `/Applications/Python 3.12/Install Certificates.command`.
- **`ModuleNotFoundError: triton` on macOS.** Run `scripts/install_triton_macos.sh`; PyPI has no macOS wheel.
- **bf16 results look wrong on CPU.** The Triton CPU interpreter computes bf16×bf16 arithmetic incorrectly. That's why bf16 is out of scope in the CPU-run kernels' `task.md` files; use a GPU for bf16.
- **`torch.compile` property reports `error` on CPU.** Dynamo can't trace the Triton interpreter. That property is GPU-only, and an error never counts as a violation.
- **Messages saying Liger backend imports failed (`No module named 'cuda'`).** Harmless. Liger falls back to its Triton backend when the CuTe/cuTile packages are absent.
