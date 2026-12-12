# Results

Everything the report's numbers come from. Start with the **tables** for an experiment, then follow a row into the
**all-runs index** to read any individual run as a transcript. Every number is regenerated from the raw run records
by the scripts named below; the protocol for each experiment, and every change to it, is in
[PREREGISTRATION.md](../PREREGISTRATION.md) (cited as "deviation N").

- **All runs, readable:** [traces_md/README.md](traces_md/README.md): all 804 run records grouped by experiment, each with
  its outcome and a link to a transcript (agent text, every tool call and its code, outputs, verdict, harness score).
- **Experiment notes:** [below](#experiment-notes): what each supplementary experiment found, in more detail.
- **How scoring works:** a claim counts only if the harness replays its counterexample in a fresh process on the commit
  (for a mutant, it must also not reproduce on the unmutated base commit). The agent's own say-so never counts.

## Experiments

| Experiment | Question | Protocol | Tables | Raw records |
|---|---|---|---|---|
| Benchmark validation | Does each buggy commit violate and each fixed commit pass, under the oracle? | deviations 1-4 | [phase1_benchmark.md](phase1_benchmark.md) | [`calibration/`](calibration/), [`calibration_ext/`](calibration_ext/) |
| Midway evaluation (GPU) | First comparison on the original 5 bugs | original plan | [midway_table.md](midway_table.md) | [`runs.jsonl`](runs.jsonl) (tag `midway-prelim`) |
| Final evaluation, original set | Full agent vs agent without Z3 vs static review vs random testing vs Liger's tests, 3 runs each | deviations 6-10 | [final/tables.md](final/tables.md) | [`final/runs.jsonl`](final/runs.jsonl), [`final_mutants/runs.jsonl`](final_mutants/runs.jsonl), random testing in [`final/random/`](final/random/) |
| Expansion set | The same on 11 more real bugs and 16 more mutants | deviation 11 | [expansion/tables.md](expansion/tables.md); pooled: [combined/tables.md](combined/tables.md) | [`expansion/runs.jsonl`](expansion/runs.jsonl), [`expansion_mutants/runs.jsonl`](expansion_mutants/runs.jsonl) |
| Random testing with more budget | Does random testing catch up at 3x/5x the seconds or 200 specs? | deviation 12 | [random_budget/tables.md](random_budget/tables.md), [random_budget/p1.md](random_budget/p1.md) | [`random_budget/`](random_budget/) |
| Coverage rule for proofs | Which solver proofs cover every kernel the real code launches? | deviation 13 | [coverage/tables.md](coverage/tables.md) | [`coverage/`](coverage/) |
| Multi-claim conditions | Does asking for up to 3 claims find co-resident bugs? | deviation 14 | [multi/tables.md](multi/tables.md) | [`multi/runs.jsonl`](multi/runs.jsonl) |
| Claude Code as the harness | Same model, sandbox, task and budget, but Claude Code instead of our agent loop | deviation 15 | [claude_code/tables.md](claude_code/tables.md) | [`claude_code/runs.jsonl`](claude_code/runs.jsonl), [`wallclock/`](claude_code/wallclock/), [`mutants/`](claude_code/mutants/) |

Regenerate the tables: `scripts/summarize_final.py --set original|expansion|combined`, `scripts/random_budget.py`,
`scripts/coverage_rescore.py`, `scripts/summarize_multi.py`, `scripts/summarize_claude_code.py`, and
`scripts/render_traces.py` for the transcripts (see the [README](../README.md) for the full commands).

## Runs worth reading

Each link is a transcript; each one illustrates a claim in the report.

| What it shows | Run |
|---|---|
| The solver at work: the full agent writes a symbolic model of the TVD gradient, Z3 returns a witness at p = q, the harness replays it, 4 tool calls in all (P1). | [6c1c4bfa8151](traces_md/6c1c4bfa8151.md) |
| A precision bug found by search: the agent without Z3 catches sparsemax's low-precision backward (E3) with a large common offset in a bfloat16 upstream gradient... | [340485d32ee8](traces_md/340485d32ee8.md) |
| ...which Claude Code never tried: its low-precision upstream gradients are zero-mean or constant, so it answers no bug (E3). | [b12f7edf4690](traces_md/b12f7edf4690.md) |
| A trigger missed by one configuration: Claude Code tests RoPE at sequence length 1 only with batch 1 and misses (E6); the agent without Z3 finds it. | [6c5cbfcca724](traces_md/6c5cbfcca724.md), [85a0dd6d87ed](traces_md/85a0dd6d87ed.md) |
| A replayed claim on a fixed commit: the cross-entropy fix leaves another real bug in place, so this counts as a flag, not a false alarm (E1). | [8ea3c5fea589](traces_md/8ea3c5fea589.md) |
| The study's only false alarm: static review, which cannot run code, submits a spec outside the reference's domain on sparsemax's fixed commit. | [16d2e5b95b3d](traces_md/16d2e5b95b3d.md) |
| Why static review misses mutants: it names the mutated line, but its unrun counterexample does not trigger the mutant. | [54d27890214c](traces_md/54d27890214c.md) |
| Multi-claim prompting: the full agent's two claims on a focus commit both replay: the labeled bug (reduction='none') and the co-resident column-stride bug (P3). | [fac1f42cf06e](traces_md/fac1f42cf06e.md) |
| A solver proof on a buggy commit (E11): correct for the small cases it covers, which run only RMSNorm's row kernels, while the bug is in the block kernel used from 32768 rows. The coverage rule (deviation 13) downgrades it to unsupported. | [69f9a70da707](traces_md/69f9a70da707.md) |
| A proof the coverage rule keeps: equivalence with conformance on TVD's fixed commit (P1). | [f745706f2d0f](traces_md/f745706f2d0f.md) |
| A Claude Code timeout: a long command is moved to the background and the 10 minutes run out (RoPE fixed)... | [a8816272118d](traces_md/a8816272118d.md) |
| ...and the same pair re-run with 20 minutes, reaching a correct no-bug verdict after about 700 s. | [9bd0a605aacd](traces_md/9bd0a605aacd.md) |
| Claude Code on the mutant that crashes the CPU interpreter: it shrinks the input to 1x2 until the replay runs, and detects it. | [7f7d376a726e](traces_md/7f7d376a726e.md) |

## Experiment notes

What each supplementary experiment found, in more detail than the tables. The commands that produce them are in the
[README](../README.md#5-reproduce-the-evaluation).

### Random testing with more budget (deviation 12)
Random testing is re-run with the same seeds at 3x and 5x the matched agent run's execution seconds, and with a 200-spec cap (no time limit) on TVD. A seed's spec sequence does not depend on the budget and a run stops at its first violation, so a 1x run that already found a violation is reused, every other run is executed once to the largest budget, and each budget is read off its per-spec log. Fixed commits get seed 0 only. Scoring is unchanged (trusted replay, kill criterion, target replay, flags).

| Budget | Real bugs, pooled: detected (target) | False alarms / flags (14 fixed, seed 0) | Mutants, all 27 | P1 runs (of 3) |
|---|---|---|---|---|
| 1x (published) | 36/45 (28) | 0 / 3 | 72/81 | 0 |
| 3x seconds | 41/45 (32) | 0 / 4 | 81/81 | 2 |
| 5x seconds | 42/45 (33) | 0 / 4 | 81/81 | 2 |
| 200 specs (TVD only) | | | | 3 |

P1's tie comes from V = 1 (both distributions softmax over one column, so every element is 1.0 in both): the first tie is at spec 38, 134 and 40 for the three seeds (shapes [17, 1], [23, 1], [3, 1]), where the 1x runs stopped after 2-21 specs. Across 60,000 sampled specs, 1,412 of the 1,432 with a tie have V = 1; the rest are a saturated softmax at V = 2-5 or one element equal by chance at large V. The new real-bug detections on E11 are a known artifact of the CPU interpreter (the weight gradient is summed by one program, `sm_count = 1`), not E11.

### Code-path coverage rule for proofs (deviation 13)
E11's three false proofs were correct for their small cases, which run only RMSNorm's row kernels. E11's bug is in the block kernel that Liger launches from 32768 rows. The coverage rule withholds a proof unless the symbolic cases launch every Triton kernel the real kernel launches on its in-scope domain:
- **Domain:** 100 sampled specs plus size probes at the launchers' thresholds.
- **Cases:** each case runs with 2 value seeds and with the upstream gradient all ones or randn, since a case quantifies over both.

All 314 logged `equivalence_check` calls are re-scored offline, reusing their Z3 and conformance results.

| Real-bug set, full agent | Proofs | False proofs |
|---|---|---|
| Logged (preregistered crediting) | 15 | 3 (E11) |
| With the coverage rule | 12 | 0 |

The rule withholds E11's three false proofs and also the three correct proofs on `rms_norm@7d54ff88`. The cases are capped at 96 symbols, so no RMSNorm case reaches 32768 rows. TVD, FL-CE, KL-div and JSD launch the same kernels at every size, so their 12 proofs stand. Two proof calls on buggy commits (B5: a side effect; E1: float16 precision) launch the same kernels as their cases, so the rule cannot catch them. Both runs reported a bug, so neither counted as a false proof.

### The sparsemax flag on `8d4fba6d`: a real bug, not yet reported upstream
The one unexplained flag on a fixed commit (a full-agent run on `sparsemax@8d4fba6d`) reproduces, and the bug is still on Liger's main branch (`48edc700`).
- **Minimal input:** float32 `[30000] + [0] * 10824`, where the kernel returns 15000.5 and the exact output is 1. Two independent float64 implementations agree on the exact output.
- **Cause:** #1545 (E2's fix) subtracts the row max before the float32 `tl.cumsum`. For long rows whose other entries are equal, the shifted values are a non-round constant, and the prefix sum gathers rounding error until positions far down the row pass the support test. `k = tl.sum(support)` counts them.
- **Before #1545:** commit `864fe141` gets these rows right but fails #1545's own examples.

The Triton CPU interpreter evaluates `tl.cumsum` sequentially, so it fails on more rows than a GPU would. `N1_sparsemax_scan_model.py` replays the kernel in the order Triton's GPU scan uses, checked against the LLVM IR Triton emits for sm_80. In that order the flagged row is correct, but a row with one unmasked entry and a `-1e4` mask at 65536 columns still fails in 15% of random rows (row 0 of causal sparsemax attention); before #1545 it fails in 0%. Not run on a GPU.

Counting only the leading run of the support fixes every case, and open PR #1720, which removes the cumsum, does too. A draft issue (not filed) is in [`harness_only/issues/DRAFT_sparsemax_masked_row.md`](../harness_only/issues/DRAFT_sparsemax_masked_row.md). Repro: `scripts/harness/in_tree.sh 8d4fba6d .venv/bin/python harness_only/repros/N1_sparsemax_masked_row.py` (exit 1 = bug manifests); GPU scan-order model: `harness_only/repros/N1_sparsemax_scan_model.py`.

### Several bug claims per run (deviation 14)
On E1, E2, E9 and P3 the testing agent reported the easier co-resident bug and stopped. `full_multi` and `static_multi` let the full agent and static review submit up to 3 distinct claims, each with its own replayable spec, and tell them to keep looking after the first. The full agent also gets one harness note after its first confirmed violation. They were run 3 times on the 8 focus commits (E1, E2, E9 and P3, buggy and fixed; 48 runs, $10.0), and later once (run index 0) on the other 21 CPU-runnable commits (42 runs, $9.3), as far as the API budget allowed.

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
- **False alarms:** none on the focus commits. Every claim on a fixed commit replays.

Run index 0 on all 29 commits (the focus commits contribute their run 0), against the published single-claim run 0:

| Run 0: 15 buggy / 14 fixed | Detection | Target (claim 1 alone) | False alarms / flags | Claims per run | $/run |
|---|---|---|---|---|---|
| Full agent, up to 3 claims | 13 | 11 (11) | 0 / 4 | 0.79 | 0.19 |
| Full agent, 1 claim (published) | 14 | 11 (11) | 0 / 5 | 0.66 | 0.19 |
| Static review, up to 3 claims | 13 | 12 (10) | 1 / 4 | 0.83 | 0.24 |
| Static review, 1 claim (published) | 13 | 12 (12) | 0 / 4 | 0.59 | 0.19 |

- **Away from the focus commits the instruction changes little.** The full agent lost E10 (a no-bug verdict) and the sparsemax flag on `8d4fba6d`, and gained E2's labeled bug at run 0, so its target count stays at 11.
- **Static review:** it lost P2 to a malformed `claims` string (the fourth of 90 multi-claim runs). It also raised the only false alarm of any LLM run in the study: a float32 cumsum-overflow claim on sparsemax's fixed commit (inputs near -3e38) that does not replay.

### A second harness: Claude Code (deviation 15)
Claude Code (CLI 2.1.329, headless `claude -p`) replaces our agent loop, with the same model (`anthropic/claude-sonnet-5.5` through OpenRouter's Anthropic-compatible endpoint), sandbox, oracle helpers, task text, budgets (25 tool calls, 10 minutes) and scoring. It calls `replay`, `check_properties` and `grad_compare` from Python in its own Bash tool and writes its verdict to `scratch/verdict.json`. A budget hook (`scripts/harness/cc_budget_hook.py`) counts calls and enforces both budgets. There is no solver gate, so the matched comparison is the agent without Z3. Each run gets a fresh HOME and config directory outside the repo, Claude Code's OS sandbox with no network and reads confined to the run, and the same Python audit-hook guard as the agent (`agent/claude_code.py`). Run 3 times on each of the 29 CPU-runnable commits (87 runs, $8.53). Afterwards, once on 19 of the 27 mutants, as far as the key allowed ($1.47).

| Same 45 buggy / 42 fixed runs | Detection | Target | Localized | False alarms / flags | Inconclusive | $/run | Tool calls/run |
|---|---|---|---|---|---|---|---|
| Agent without Z3 (published) | 37 (82%) | 32 | 25 | 0 / 10 | 0 | 0.165 | 11.7 |
| Full agent (published) | 42 (93%) | 30 | 26 | 0 / 13 | 1 | 0.188 | 13.6 |
| Claude Code | 34 (76%) | 27 | 19 | 0 / 8 | 6 | 0.098 | 5.3 |

- **Paired by run:** against the agent without Z3, 5 runs only it detected and 2 only Claude Code detected (exact McNemar p = 0.45). Against the full agent, 8 and 0 (p = 0.008). The three runs on a commit are not independent.
- **Misses:** E3 0/3. Its bfloat16/float16 upstream gradients were zero-mean or constant, while every detection by the agents and static review used a large common offset in low precision; its one offset upstream (mean 1000) was float32. E6 1/3, because its only sequence-length-1 case had batch 1.
- **Timeouts:** all 6 inconclusive runs are wall-clock timeouts on fixed commits. Each had a command that Claude Code's 120 s Bash timeout moved to the background (28 of 87 runs had one). Re-run once with 20 minutes (`claude_code/wallclock/`, $0.87), all 6 reach a verdict, none a false alarm: 3 correct no-bug verdicts and 3 replayed flags on commits with a co-resident bug. Four finish in under 100 s; the RoPE and RMSNorm reruns each backgrounded a command and took about 700 s.
- **Mutants** (`claude_code/mutants/`): the mutants cannot have been memorized. In the batch's shuffled order, run index 0 first, 19 of 27 ran before the key ran low. Claude Code detected and localized all 19. On the same 19, run 0: 18 each for the agent without Z3, the full agent and static review (the agents missed `mut09tvd`, the out-of-bounds store that aborts the CPU interpreter, which Claude Code replayed on a 1x2 input; static review missed `mut61ce`). Claude Code cost $0.076 per run against $0.047, because cache writes are 71% of its cost on these short runs (54% on the real bugs).
  - **OpenRouter's 402:** Claude Code asks for up to 128000 output tokens per request ($1.28 at list price), and OpenRouter refuses a request the key cannot pay for in full. So the first attempt stopped after 5 runs once the key fell below $1.28; the 76 refused runs are in `claude_code/mutants/runs_402.jsonl`, not scored. The rest ran with `KV_CC_MAX_OUTPUT_TOKENS=16000`, which sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. No session in this study has used more than 6371 output tokens in all. One later run started on a stale balance reading, hit the 402 and is not scored.

## Reading a run record

Each line of a `runs.jsonl` is one run. The fields that matter:

- `run_id` (the trace is `traces/<run_id>.json`, the transcript `traces_md/<run_id>.md`), `run_tag` (experiment),
  `instance_id` (`kernel@commit`), `condition`, `run_index`;
- `verdict`: what the agent submitted (verdict, counterexample spec, location, evidence; `claims` for multi-claim);
- `score`: what the harness made of it: `outcome`, `localized`, the trusted `replay` (and `base_replay` for mutants),
  and solver statistics under `symbolic`;
- `tool_calls`, `tool_counts`, `wall_seconds`, `exec_seconds` (seconds inside execution tools), `z3_seconds`;
- `usage`: tokens and `cost_usd` (OpenRouter's billed cost for our loop; Claude Code's list-price estimate, checked
  against the key's balance, for the Claude Code runs);
- `env`: software versions and machine.

Other folders: `final/random/` and `expansion/random/` (random-testing runs, one JSON per run), `*/libtests/` (Liger's
own tests on each commit), `gpu/` (GPU validation logs), `debug_traces/` (tool-development runs, not scored; see its
README), `prelim_*`, `calibration_v2_pre_zero_floor/` (superseded preliminary runs, kept for the record). Per-run
console logs are not committed; everything they print is in the traces.
