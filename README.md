# Finding silent gradient bugs in Triton training kernels

CS 329Z project. An LLM agent reads a fused Triton kernel's source (from [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)), guesses which input condition could break its hand-written backward pass, builds inputs that trigger it, and checks the gradients against a float64 PyTorch reference. A bug claim counts only if the harness can replay it.

The agent can also use Z3 through `equivalence_check` (`oracle/symbolic.py`). It writes one model source with a `kernel_model` (the gradient as the kernel computes it) and a `reference_model` (the derivative of the math), and the tool runs that source two ways:
- **Numerically:** each model is conformance-checked against what it describes, either the real kernel or the reference's float64 autograd.
- **Symbolically:** Z3 checks whether the two models can ever differ.

A SAT witness becomes an input spec and is replayed on the kernel automatically. UNSAT, with both conformance checks passing, is a bounded proof.

The original benchmark is 5 real Liger-Kernel bugs (logic, index arithmetic, gradient formula, precision, side effect), as 9 buggy/fixed instances, plus 11 mechanically generated mutants. The mutants control for contamination, since they cannot have been memorized. An expansion set (PREREGISTRATION.md deviation 11) adds 11 more real bugs on 10 kernels (22 instances) and 16 more mutants, reported separately and pooled only in addition. The agent is compared against an ablation without Z3, a static LLM review that can read the code but not run it, budget-matched random differential testing, and Liger's own tests.

**Results** (Triton CPU interpreter, 3 runs per condition; pooled over the original and expansion sets, `results/combined/tables.md`):

| Method | Real bugs: detected (target bug) of 45 runs | Mutants detected, all 27 | False alarms (14 fixed commits) | Bounded proofs (false) |
|---|---|---|---|---|
| Full agent (Z3) | 42 (30) | 94% | 0 | 15 (3, all on E11) |
| Agent without Z3 | 37 (32) | 95% | 0 | – |
| Static LLM review | 40 (35) | 75% | 0 | – |
| Random testing (budget-matched) | 36 (28) | 89% | 0 | – |
| Liger's own tests | 0 of 15 bugs | 81% | 0 | – |

Supplementary experiments, each fixed in `PREREGISTRATION.md` before it ran: random testing with 3x and 5x the budget, a code-path coverage rule for proofs, multi-claim prompting, and Claude Code in place of our agent loop (same model, sandbox, task and budget: 76% detection against 82% for our loop without the solver). **Every experiment's tables, raw records and readable run transcripts: [`results/README.md`](results/README.md).**

---

## Quick start

A classmate with a laptop (macOS or Linux, no GPU) can run this. Without an API key you get the demo; with one, a live agent run (~30 s, ~$0.05).

```bash
git clone -b dev https://github.com/PranavSubbaraman/cs329z-project.git && cd cs329z-project
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/install_triton_macos.sh                    # macOS only: builds Triton 3.9.0 (~15-25 min, ~7 GB)
.venv/bin/python -m pytest tests -q                  # 582 reference math checks, ~5 s
.venv/bin/python scripts/export_trees.py --kernel tvd   # the two TVD-loss source trees (~40 MB each)

./demo_final.sh                                      # no key needed, ~25 s (see below)

echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env        # your OpenRouter key
.venv/bin/python scripts/run_agent.py --instance tvd@39adfeef --runs-file work/quickstart.jsonl
```

**The demo** (`./demo_final.sh`, no key) shows the buggy line in Liger's TVD loss, that Liger's own tests and a short random-testing run miss it, a recorded agent run, and a live re-run of the agent's solver check: the Z3 witness (a tie `p == q`) replays on the buggy commit and not on the fixed one, and the proof on the fixed commit holds.

**The agent run** builds a sandbox, lets the agent read the kernel and query Z3, replays the agent's counterexample with the trusted oracle, and prints the scored result. Expected output (trimmed):
```
  [tool 2] equivalence_check (3.4s): ... "z3": "sat" ...
"verdict": "bug",
"location": "liger/src/liger_kernel/ops/tvd.py:89",   <- the exact line the real fix changed
"proof_status": "sat",
"score": "detection",
"localized": true,
```
On the fixed commit (`--instance tvd@559d33e7`), expect `"score": "correct_no_bug"`, usually with `"proof": "proof"`. Read the run's transcript with `.venv/bin/python scripts/show_trace.py results/traces/<run_id>.json` (the run id is printed at the end).

---

## 1. Requirements

| | Laptop, no GPU | Linux + NVIDIA GPU |
|---|---|---|
| Used for | the quick start, and **every final result in the report** (Triton CPU interpreter, `TRITON_INTERPRET=1`) | the midway evaluation, and the one precision pair (`fljsd`) whose fix only matters on CUDA |
| OS | macOS or Linux | Linux |
| Python | 3.12 | 3.12 |
| GPU | none | compute capability ≥ 8.0 (results used an RTX A4000), a driver that supports CUDA 13 |
| Disk | ~3 GB (+ ~7 GB to build Triton on macOS) | ~6 GB |

## 2. Install dependencies

```bash
git clone -b dev https://github.com/PranavSubbaraman/cs329z-project.git   # all results are on the dev branch
cd cs329z-project
```

**Linux:** pip pulls the matching Triton wheel.
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**macOS:** PyPI has no macOS Triton wheel, so build Triton 3.9.0 from source (the CPU interpreter still needs `libtriton`).
```bash
uv venv --seed --python 3.12 .venv          # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
./scripts/install_triton_macos.sh            # clones + builds triton v3.9.0 into .deps/ (~15-25 min, ~7 GB)
```

Check the install:
```bash
.venv/bin/python -m pytest tests -q                          # 582 reference math checks, ~5 s
TRITON_INTERPRET=1 .venv/bin/python scripts/env_report.py   # versions and backend; omit TRITON_INTERPRET on a GPU
```

**Benchmark sources.** The agent sees an exported Liger-Kernel source tree (no `.git`, so no history or commit messages) at one commit. This downloads those trees from GitHub into `work/trees/`, about 40 MB per commit:
```bash
.venv/bin/python scripts/export_trees.py               # all 31 instances, original + expansion (~3 min)
.venv/bin/python scripts/export_trees.py --kernel tvd  # just the TVD pair (quick start)
# after the full export: the 27 mutant trees, rebuilt in seconds from the committed kill-battery validation
.venv/bin/python scripts/mutants/register.py && .venv/bin/python scripts/mutants/register.py --expand --max-per-kernel 10
```

## 3. Configure API keys and credentials

**OpenRouter (needed for any LLM run).** Every LLM condition calls Claude through OpenRouter. Create a key at <https://openrouter.ai/keys>, then either put it in `.env` (git-ignored) or export it:
```bash
cp .env.example .env        # then edit .env:  OPENROUTER_API_KEY=sk-or-v1-...
# or
export OPENROUTER_API_KEY=sk-or-v1-...
```
Defaults, all overridable in `.env` or the environment: `KV_MODEL=anthropic/claude-sonnet-5.5`, `KV_PROVIDER=anthropic` (provider pinned, no fallback), `KV_MAX_TOKENS=8192`. Every call records the serving provider, tokens and cost (`agent/llm.py`). `.venv/bin/python scripts/smoke_openrouter.py` makes one $0.002 test call to check the key.

**Claude Code (only for the Claude Code condition).** Install the CLI (the runs used version 2.1.329): `npm install -g @anthropic-ai/claude-code`, or point `KV_CLAUDE_BIN` at an existing `claude` binary. No Anthropic account is needed: the runner sends Claude Code to OpenRouter's Anthropic-compatible endpoint with the same `OPENROUTER_API_KEY`, in a fresh config directory, so none of your own Claude Code settings are used. Claude Code asks for up to 128000 output tokens per request and OpenRouter refuses a request the key cannot pay for in full, so with less than about $1.30 left on the key set `KV_CC_MAX_OUTPUT_TOKENS=16000`. The isolation was tested on macOS.

**No key?** You can still run the demo, the tests and the oracle, and rebuild every table in the report from the committed runs (§5.1).

## 4. Run the system

One agent run on one benchmark instance (instances are listed in `benchmark/instances.json` and `benchmark/mutants.json`):
```bash
R="--runs-file work/runs.jsonl"   # keep your runs out of the committed results files
.venv/bin/python scripts/run_agent.py --instance tvd@39adfeef $R                       # full agent, buggy TVD commit
.venv/bin/python scripts/run_agent.py --instance tvd@559d33e7 $R                       # fixed commit: expect correct_no_bug
.venv/bin/python scripts/run_agent.py --instance ce@8c7a5078 --condition static $R     # static review (reads code only)
.venv/bin/python scripts/run_claude_code.py --instance tvd@39adfeef $R                 # Claude Code as the agent
```
`--condition` is `full` (default), `no_z3` (agent without Z3), `static`, or `full_multi` / `static_multi` (up to 3 bug claims). Budgets: 25 tool calls and 10 minutes per run (`--max-calls`, `--max-seconds`). Each run appends one scored line to `--runs-file` (the defaults are the committed `results/runs.jsonl` and `results/claude_code/runs.jsonl`) and saves its full trace to `results/traces/<run_id>.json`. Cost: ~$0.05 on TVD, ~$0.17 on average over the real bugs.

Other entry points:
```bash
# random differential testing on one exported tree (no key)
KV_KERNEL=tvd KV_TASK_DIR=benchmark/kernels/tvd scripts/harness/in_tree.sh 39adfeef \
  .venv/bin/python baselines/random_testing.py --seed 0 --max-specs 200 --out work/random_tvd.json
# re-run the solver check from any recorded trace (no key)
scripts/harness/in_tree.sh 559d33e7 .venv/bin/python scripts/demo/equivalence_demo.py <trace_id> --show-model
# read a trace in the terminal, or render every trace as Markdown (results/traces_md/)
.venv/bin/python scripts/show_trace.py results/traces/<run_id>.json
.venv/bin/python scripts/render_traces.py
```
`scripts/harness/in_tree.sh <commit> <cmd>` runs any command against one exported tree. It sets `PYTHONPATH`, and sets `TRITON_INTERPRET=1` unless you pass `TRITON_INTERPRET=0` on a GPU.

The agent only ever gets a sandbox containing the exported tree, `task/` and the oracle helpers. Inside it there is no network, no file access outside the sandbox and no process spawning; `agent/sandbox.py` documents the guard. The metrics, scoring rules and budgets were fixed in advance in **`PREREGISTRATION.md`**, with every deviation and why it was made.

## 5. Reproduce the evaluation

### 5.1 Rebuild every reported number from the committed runs (no key, ~5 minutes)

Every run of the study is committed (`results/*/runs.jsonl`, traces in `results/traces/`), along with the caches of the harness's replays, so the tables rebuild without a key or any LLM call:

| Command | Writes | Report |
|---|---|---|
| `.venv/bin/python scripts/summarize_final.py` | `results/final/{tables.md,summary.json}` | original set: main table, per-commit outcomes, mutants |
| `.venv/bin/python scripts/summarize_final.py --set expansion` | `results/expansion/` | expansion set |
| `.venv/bin/python scripts/summarize_final.py --set combined` | `results/combined/` | pooled results (the table above) |
| `.venv/bin/python scripts/random_budget.py score` | `results/random_budget/` | random testing with more budget (deviation 12) |
| `.venv/bin/python scripts/coverage_rescore.py score` | `results/coverage/` | coverage rule for proofs (deviation 13) |
| `.venv/bin/python scripts/summarize_multi.py` | `results/multi/` | multi-claim conditions (deviation 14) |
| `.venv/bin/python scripts/summarize_claude_code.py` | `results/claude_code/` | Claude Code condition (deviation 15) |
| `.venv/bin/python scripts/error_analysis.py --set combined` | `results/combined/error_analysis.json` | error analysis (per-run solver features) |
| `.venv/bin/python scripts/summarize_results.py` | `results/midway_table.{md,csv}` | midway evaluation (GPU) |
| `.venv/bin/python scripts/render_traces.py` | `results/traces_md/` | readable transcript of every run |

`scripts/plot_final.py` and `scripts/tables_final.py` write the report's figure and LaTeX tables into a local `report/` directory (not in the repository).

### 5.2 Re-run the experiments from scratch

All final runs used the Triton CPU interpreter on one laptop (`KV_BACKEND=cpu`). Times are wall-clock with the default parallel streams; costs are what the reported runs cost. Export all trees first (§2).

| Experiment | Command | Time / cost |
|---|---|---|
| Original real bugs: full agent, agent without Z3, static review, 3 runs each on the 7 CPU instances (63 runs) | `KV_BACKEND=cpu scripts/gpu/final_batch.sh agents` | ~1 h, ~$11 |
| Budget-matched random testing (one run per full-agent run, same execution seconds) | `KV_BACKEND=cpu scripts/gpu/final_batch.sh random` | ~20 min |
| Original mutants: the same conditions (99 runs) + random | `KV_BACKEND=cpu OUT=$PWD/results/final_mutants TAG=final-mutants INSTANCES="$(python3 -c 'import json;print(" ".join(i["instance_id"] for i in json.load(open("benchmark/mutants.json"))["instances"] if i["set"]=="original"))')" scripts/gpu/final_batch.sh agents` (then `... random` with the same variables) | ~1 h, ~$6 |
| Mutant generation from scratch (instead of the committed validation) | `.venv/bin/python scripts/mutants/generate.py && .venv/bin/python scripts/mutants/validate.py && .venv/bin/python scripts/mutants/register.py` | ~30 min |
| Liger's own tests on the mutants and the expansion pairs | `.venv/bin/python scripts/mutants/liger_tests.py`; `.venv/bin/python scripts/harness/liger_tests_pairs.py` | several hours |
| Expansion real bugs (198 runs) + random | `KV_BACKEND=cpu OUT=$PWD/results/expansion TAG=expansion STREAMS=4 INSTANCES="<the 22 instances with \"set\": \"expansion\" in benchmark/instances.json>" scripts/gpu/final_batch.sh agents`, then `... random` (`RANDOM_SHARDS=3` runs it in parallel) | ~8 h, ~$37 |
| Expansion mutants (144 runs) + random | the same with `OUT=$PWD/results/expansion_mutants TAG=expansion_mutants` and the 16 expansion mutants | ~2 h, ~$8 |
| Random testing at 3x/5x budget and 200 specs (deviation 12) | `.venv/bin/python scripts/random_budget.py run`, then `score` and `p1` | ~25 min |
| Coverage rule: run the kernels on domain specs and proof cases (deviation 13) | `.venv/bin/python scripts/coverage_rescore.py paths`, then `score` | ~40 min |
| Multi-claim conditions (deviation 14), 90 runs | the two `final_batch.sh` commands below | ~$19 |
| Claude Code (deviation 15): isolation probe, 87 real-bug runs, 6 wall-clock re-runs, mutants | the `cc_batch.sh` commands below | ~2 h, ~$11 |

```bash
# multi-claim: 3 runs on the 8 focus commits, then run 0 on the other 21
KV_BACKEND=cpu OUT=results/multi TAG=multi EXEC_CONDS=full_multi STATIC_CONDS=static_multi STREAMS=4 MIN_CREDIT=12 \
  INSTANCES="ce@91ae44ae ce@be1cdc17 sparsemax@864fe141 sparsemax@1baabcf8 group_norm@f8546cd2 group_norm@387698b5 flce@e44a5fe8 flce@9ac26bb8" \
  scripts/gpu/final_batch.sh agents
KV_BACKEND=cpu OUT=results/multi TAG=multi EXEC_CONDS=full_multi STATIC_CONDS=static_multi STREAMS=4 MIN_CREDIT=2 RUN_INDICES=0 \
  INSTANCES="tvd@39adfeef tvd@559d33e7 flce@395d6166 flce@ae47958e ce@8c7a5078 sparsemax@c46f7937 sparsemax@8d4fba6d kl_div@66f27ee4 kl_div@c46f7937 jsd@b5bcace9 jsd@5b828eef rope@37607058 rope@ff8d8dc4 poly_norm@88ad0c69 poly_norm@6ce504c3 tiled_mlp@b62881ac tiled_mlp@5b930b8b layer_norm@e064108e layer_norm@0c9e8ad0 rms_norm@0a627007 rms_norm@7d54ff88" \
  scripts/gpu/final_batch.sh agents

# Claude Code
.venv/bin/python scripts/run_claude_code.py --probe --instance tvd@39adfeef   # isolation probe (no task text)
MIN_CREDIT=3 scripts/cc_batch.sh run                 # 87 runs in rounds, 4 streams -> results/claude_code/runs.jsonl
results/claude_code/wallclock/run.sh                 # the 6 timed-out pairs again, 20 minutes each
OUT=$PWD/results/claude_code/mutants TAG=cc-mutants STREAMS=1 MIN_CREDIT=0.25 KV_CC_KEY_DELTA=1 KV_CC_MAX_OUTPUT_TOKENS=16000 \
  INSTANCES="$(.venv/bin/python -c "import json; print(' '.join(i['instance_id'] for i in json.load(open('benchmark/mutants.json'))['instances']))")" \
  scripts/cc_batch.sh run                            # mutants, run index 0 first, one run at a time
```
`MIN_CREDIT` (USD) stops new runs when the key's remaining limit drops below it, so a stopped batch leaves complete rounds. After any re-run, rebuild the tables with §5.1.

### 5.3 GPU (midway evaluation and the fljsd pair)

These scripts use `.venv-gpu/` (`scripts/gpu/setup_env_linux.sh` creates it) and write to `results/`. `final_batch.sh` without `KV_BACKEND=cpu` runs the final protocol on two GPUs, including the fljsd pair.

| What | Command | Time / cost |
|---|---|---|
| Benchmark validation: repro per pair on buggy and fixed, Liger's own test suites, reference-vs-kernel agreement, network check | `scripts/gpu/phase1_gpu.sh` | ~10 min |
| Oracle checks: targeted input per bug, plus calibration with 100 random specs per fixed commit | `scripts/gpu/phase2_gpu.sh 100` | ~10 min |
| Random differential testing (≤200 specs per instance, seed 0) | `scripts/gpu/prelim_random_gpu.sh` | ~10 min |
| Agent + static review on all 9 original instances (18 runs, 3 in parallel) | `scripts/gpu/midway_batch.sh agents` | ~30 min, ~$11 |

On a Slurm cluster (how the midway runs were made, on Stanford SC): allocate a GPU, then run the scripts inside the allocation. The agent needs outbound HTTPS to `openrouter.ai` from the compute node (`phase1_gpu.sh` checks this); put the key in `.env` with `chmod 600`.
```bash
salloc --no-shell --partition=<gpu-partition> --account=<account> --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00
srun --jobid=<jobid> --overlap scripts/gpu/setup_env_linux.sh        # once
srun --jobid=<jobid> --overlap scripts/gpu/phase1_gpu.sh             # etc.
```

## 6. Repository layout

| Path | What it is |
|---|---|
| `agent/` | `llm.py` (OpenRouter client), `sandbox.py` (per-run sandbox + guard), `tools.py` (the agent's 9 tools), `prompts.py`, `loop.py` (ReAct loop, budgets: 25 tool calls / 10 min), `score.py` (harness-side scoring), `claude_code.py` (the Claude Code condition: run directory, sandbox settings, budget hook wiring, audit) |
| `oracle/` | `compare.py` (`grad_compare`: kernel in native dtype vs. reference in float64), `tolerances.py` (the tolerance rule, documented), `properties.py` (zero-upstream, layout invariance, no mutation, torch.compile vs eager, determinism), `inputs.py` (JSON input specs), `replay.py`, `conformance.py`, `symbolic.py` (`equivalence_check`), `z3tools.py`, `spaces.py` (each kernel's documented input domain) |
| `benchmark/` | `instances.json` (31 kernel@commit instances: 9 original, 22 expansion), `mutants.json` (27 mutants: 11 original, 16 expansion) and, per kernel, the **agent-visible** `task.md`, `entry.py` and `reference.py` |
| `baselines/` | `random_testing.py` (the random-testing baseline) |
| `harness_only/` | ground truth the agent never sees: `labels.json` (buggy/fixed, bug class, fix lines), `mutants/` (mutant labels and kill-battery validation), the maintainers' fix diffs, issue text, minimal repros, targeted specs |
| `scripts/` | tree export, batch drivers (`gpu/final_batch.sh`, `cc_batch.sh`), mutant generation (`mutants/`), harness tools (`harness/`), the summary scripts of §5.1, `run_agent.py`, `run_claude_code.py`, `show_trace.py`, `render_traces.py`, demo helpers (`demo/`) |
| `tests/` | math checks of the references (`pytest tests`) |
| `results/` | **start at [`results/README.md`](results/README.md)**: every experiment's tables, raw records and notes; [`results/traces_md/`](results/traces_md/README.md): every run as a readable transcript; `traces/`: the raw JSON traces |
| `PREREGISTRATION.md` | the evaluation protocol, fixed in advance, and every dated deviation |

## 7. Troubleshooting
- **`CERTIFICATE_VERIFY_FAILED` on macOS.** The python.org builds don't use the system keychain. The code already uses `truststore` for its own requests. For anything else, run `/Applications/Python 3.12/Install Certificates.command`.
- **`ModuleNotFoundError: triton` on macOS.** Run `scripts/install_triton_macos.sh`; PyPI has no macOS wheel.
- **`exported tree missing`.** Run `scripts/export_trees.py` (and `scripts/mutants/register.py` for mutants) first.
- **bf16 results look wrong on CPU.** The Triton CPU interpreter computes bf16×bf16 arithmetic incorrectly. That's why bf16 is out of scope in the CPU-run kernels' `task.md` files; use a GPU for bf16.
- **`torch.compile` property reports `error` on CPU.** Dynamo can't trace the Triton interpreter. That property is GPU-only, and an error never counts as a violation.
- **Messages saying Liger backend imports failed (`No module named 'cuda'`).** Harmless. Liger falls back to its Triton backend when the CuTe/cuTile packages are absent.
- **Claude Code runs end at once with `API Error: 402`.** The key has less left than Claude Code's output cap could cost; set `KV_CC_MAX_OUTPUT_TOKENS=16000` (§3).
