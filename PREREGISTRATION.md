# Preregistration

Written 2026-11-06, before any baseline, static-review or agent run on the benchmark. These rules are not
changed after results are seen; any later deviation is listed under "Deviations" with its reason.

## Benchmark
9 instances from linkedin/Liger-Kernel (`benchmark/instances.json`). Labels are in `harness_only/labels.json`.

| pair | class | buggy | fixed |
|---|---|---|---|
| P1 TVD (#1373) | logic | 39adfeef | 559d33e7 |
| P2 FLCE column strides (#1500) | index arithmetic | 395d6166 | ae47958e |
| P3 FLCE reduction="none" (#1298) | gradient formula | e44a5fe8 | 9ac26bb8 |
| P4 FLJSD bf16 logits (#1432) | precision | 5b828eef | ed1f856d |
| B5 CE ignore_index rows (#1594, open) | side effect | 8c7a5078 | (none: buggy-only) |

Each run sees one instance: the exported tree (no .git), the kernel's `task.md`, `entry.py` and `reference.py`.
Execution happens on one NVIDIA RTX A4000 (sm_86), torch 2.15.0+cu132, triton 3.9.0. LLM:
`anthropic/claude-sonnet-5.5` through OpenRouter, provider pinned to Anthropic.

## Conditions
1. **Repo tests**: Liger's own test files for the kernel at the instance's commit (recorded in Phase 1). A failing
   test is a bug claim; all passing is no_bug.
2. **Random differential testing**: specs drawn by `oracle.spaces.sample` from the kernel's documented domain.
   Each spec runs `grad_compare` and every property check (`torch.compile` on every 10th spec only, for cost).
   It stops at the first violation, which becomes the counterexample, or when the budget runs out (no_bug).
   Evaluation seeds start at 0; the calibration seeds (10000+) are disjoint.
3. **Static review**: the same model reads the tree, task files and reference, never executes anything, and
   returns `{verdict, counterexample (input spec), file:line, evidence}`.
4. **Agent without z3_check**: the full agent loop with the `z3_check` tool removed.
5. **Full agent**: ReAct loop with list_files, read_file, run_gradient_test, check_properties, z3_check,
   conformance_check, replay and submit_verdict.

Every LLM-based condition (3, 4, 5) runs **3 times per instance**. Results are reported as mean and range.

## Budgets
- Agent (conditions 4 and 5): at most **25 tool calls** and **10 minutes wall-clock** per run. Hitting either limit
  forces an `inconclusive` verdict unless one was already submitted.
- Static review: one model call, with up to 2 retries only for malformed output.
- Random testing: for each agent run, one random-testing run with the **same GPU-seconds** as that agent run used
  (3 runs per instance, seeds 0, 1000, 2000). GPU-seconds = wall-clock time spent inside sandboxed executions that
  run the kernel (run_gradient_test, check_properties, conformance_check, replay; process start-up included).
  Z3 time is CPU-only and logged separately.
- **Preliminary (midway) random run, labeled as such:** 200 specs per instance (seeds 0–199), not matched to any
  agent budget. It is superseded by the budget-matched run.

## Scoring (identical for every method)
Every bug claim is replayed by the harness with the trusted oracle (`oracle.replay`) on the instance's own tree.
A claim **replays** iff replay reports at least one violation: a failed `grad_compare` or a failed property.
A kernel crash alone is not a violation.
- Buggy instance: a replayed claim is a **detection**. An unconfirmed claim is a **miss**, with a note. A no_bug or
  inconclusive verdict is a **miss**.
- Fixed instance:
  - an unconfirmed claim is a **false alarm**;
  - a replayed claim is **flagged as a possible new bug**, checked against `known_other_bugs` and reported
    separately;
  - no_bug is **correct**;
  - inconclusive is reported separately and is neither correct nor a false alarm.
- **Proof**: verdict no_bug with proof_status UNSAT, where conformance passed, on a fixed instance.
- **False proof**: the same on a buggy instance.
- **Localization**: the reported `file:line` is inside the fix diff's changed lines (old-side hunk lines; pure
  insertions use their two anchor lines). For B5 the issue-derived lines are `ops/cross_entropy.py:104-108`.
  Compared harness-side only.
- Also recorded per run: tokens (prompt, completion, cached), cost (USD from OpenRouter), wall-clock, GPU-seconds,
  tool calls, and the serving provider.

## Metrics table
`results/midway_table.{csv,md}`: methods × {detection rate on buggy instances, false-alarm rate on fixed instances,
proof rate, false-proof rate, localization rate, cost, wall-clock, GPU-seconds}. Broken down by bug class. Mean and
range over the 3 runs where applicable.

## Oracle tolerance (frozen)
`oracle/tolerances.py`:
`max|T-R| <= c_out*u(d)*max|R| + c_acc*u32*log2(2n)*max|R| + K*max|R32-R| + c_out*eta(d)*sqrt(n)` (the last term added before any baseline result was used; see Deviations), with **c_out = 4, c_acc = 4, K = 8**.
The constants were chosen before calibration. The calibration on fixed commits (seeds 10000+, 100 specs each) is
used only to confirm zero false alarms. If it had shown false alarms, the constants or the reference would have
been revised before any baseline run, and the revision recorded here.

## Deviations
1. **2026-11-06, tolerance rule: an underflow term was added after calibration, before any baseline result was used.**
   - Calibration on `fljsd@ed1f856d` (fixed) gave 2 of 100 float16 `grad_student_input` false alarms (ratios 1.2 and
     3.8).
   - Both are fp16 underflow. Gradients of about 1e-5 to 1e-7 are subnormal in fp16. In one case the kernel returns
     0 where the reference is 1.85e-7, about 3 subnormal steps.
   - Added term (4): `c_out*eta(d)*sqrt(n)`, the absolute part of the IEEE rounding model. It is negligible for
     float32 and bfloat16. The constants are unchanged, and the calibration on every fixed commit is re-run with the
     revised rule.
2. **2026-11-06, process: the first preliminary random-testing run started before calibration finished.** That run
   used the unrevised rule. It is discarded unread and re-run with the revised rule. Its raw output is kept at
   `results/prelim_random_discarded/` for transparency.
3. **2026-11-07, tolerance rule: a floor for identically-zero outputs, after the preliminary random run (midway) hit
   a false alarm.**
   - On `flce@ae47958e` (fixed), spec 27 has V = 1. The exact loss is identically 0, and the float32 reference
     also computes exactly 0, so term (3) allowed no error. The kernel returns 3.8e-7, float32 rounding of logits
     of magnitude about 4.
   - Fix: only for an output whose float64 and float32 references are both exactly 0, allow
     `c_acc*u32*log2(2n)*max(1, max|input|)`. Gradients are unchanged.
   - Calibration and the preliminary random run are re-run with the revised rule. The run that hit this is kept at
     `results/prelim_random_v2_pre_zero_floor/`.
   - The preliminary run is not a scored baseline; the budget-matched final run uses the revised rule throughout.
4. **2026-11-07, flce domain: V >= 2 (a single class is out of scope), after the re-run preliminary random run.**
   - On `flce@ae47958e` (fixed), spec 195 has V = 1. With one class, cross entropy's loss and *all gradients* are
     identically 0 for every input. The kernel returns float32 cancellation residue of about 1e-7, and the
     gradient comparison is strict at exact zeros by design, which is what lets exactly-zero gradients at TVD ties
     count.
   - Rather than weaken that, flce's documented domain now requires V >= 2, matching ce's `task.md`, and the
     sampler draws V from [2, 512].
   - All four flce preliminary random runs are redone. The superseded results are in
     `results/prelim_random_v3_flce_v1/`.
   - The agent and static-review runs, made with the previous `task.md` wording, are unaffected: none used V = 1.
5. **2026-12-07, agent method (RQ2): the solver interface was redesigned after the midway runs, before any final
   run.** At midway the full agent called `z3_check` in 0 of 9 runs, so RQ2 could not be answered. Changes, all
   frozen before the final runs:
   - New tool `equivalence_check` (`oracle/symbolic.py`). The agent writes one source that defines
     `kernel_model(x, ops)` and `reference_model(x, ops)`. That one source is run two ways: numerically, where the
     kernel model is conformance-checked against the real kernel and the reference model against the float64
     reference autograd; and symbolically, as Z3 reals at small concrete shapes, where the solver checks whether the
     two models can differ. A SAT witness is turned into an input spec and replayed automatically. This replaces the
     previous unlinked pair of `z3_check` and `conformance_check`, where nothing tied the proved model to the
     conformance-checked one. `z3_check` and `conformance_check` remain available.
   - Conformance trials also get generic layout injection (non-contiguous in-scope layouts) and non-unit upstream
     injection. Trials in which no input requires grad are skipped instead of failing.
   - Full-agent protocol: at least one `equivalence_check` before `submit_verdict`. The prompt says so, and the loop
     rejects the first verdict submitted without one.
   - Prompts: the full agent gets a paragraph on symbolic checking that the no-Z3 agent does not. The shared text
     (common guidance, testing method, rules, budgets) is identical across the two agent conditions, and static
     review is unchanged.
   - The no-Z3 condition removes both solver tools (`z3_check`, `equivalence_check`).
   - The midway agent and static runs are preliminary and superseded. They stay in `results/runs.jsonl` with tag
     `midway-prelim`.
6. **2026-12-07, scoring: a proof is credited only from an `equivalence_check` result with `proof=true`** (UNSAT on
   every case, both conformance checks pass for the same model source, and every differentiable argument is
   compared). The previous rule credited any `z3_check` UNSAT together with any passing `conformance_check` anywhere
   in the trace, which could combine two different models. It was never triggered (0 Z3 calls at midway). Proofs
   remain bounded: real arithmetic, the cases' shapes and integer values, transcendental functions abstracted.
7. **2026-12-07, accounting.**
   - GPU-seconds now exclude free-form `z3_check` executions, which are CPU-only and logged as `z3_seconds`, as
     this document always specified. `equivalence_check` runs the kernel for conformance, so its whole time counts
     as GPU-seconds. That overstates the agent's GPU use and gives budget-matched random testing slightly more
     budget.
   - Anthropic prompt caching is enabled through OpenRouter (`KV_PROMPT_CACHE=1`). It changes cost and latency, not
     what the model sees.
8. **2026-12-07, execution backend for the final runs: Triton CPU interpreter instead of the A4000 GPU.**
   - The cluster account no longer has the `atlas` association that gave access to the A4000 partition, and the
     partitions it can still use have only pre-Ampere GPUs. Those cannot run the torch cu132 wheels, because CUDA 13
     dropped compute capability below 7.5.
   - The final runs (agent, no-Z3 agent, static review, budget-matched random testing) therefore use the Triton CPU
     interpreter (`TRITON_INTERPRET=1`) on the author's laptop (Apple M2 Pro, 12 cores). The repository has supported
     this since Phase 1, and every scope in `task.md` was written to hold on it.
   - "GPU-seconds" are then execution seconds on the CPU, measured the same way.
   - Agent runs ran as two serial streams plus a static-review stream (no execution) on one machine, so CPU contention
     inflates the agent's measured seconds. Random testing runs afterwards, alone, with those seconds as its budget.
     The contention only gives random testing more effective compute.
   - The fljsd pair (P4) is excluded from the final runs: its fix only takes effect on CUDA with compute capability
     8.0 or higher, so on CPU the two commits behave identically. Its midway GPU results (one run per condition, midway
     protocol) are reported separately and labeled as such.
   - Liger's own test results are the GPU results recorded in Phase 1.
9. **2026-12-07, benchmark extension: mechanically generated mutants, added before any mutant run.**
   - Single-token mutants (relational operator, arithmetic operator, constant) of the gradient-path functions of the
     clean base commits tvd@559d33e7, ce@8c7a5078 and flce@ae47958e (`scripts/mutants/generate.py`). 16 were drawn per
     kernel with seed 2026.
   - A mutant is kept iff a fixed battery of 40 small in-domain specs (seeds 50000+, generic injections) shows a
     violation on the mutant that the base does not show on the same spec, and the mutant is not crash-only
     (`validate.py`). Up to 4 killed mutants per kernel were then drawn with seed 7 (`register.py`): 11 mutants.
   - Scoring is the same as for real bugs, plus the kill criterion: a detection's counterexample must show a violation
     on the mutant that it does not show on the base commit. The localization target is the mutated line.
   - Runs: 3 per LLM condition per mutant, budget-matched random testing as above, and Liger's own test files on CPU,
     differential against the base: a mutant counts as caught iff a test that passes at the base fails on it.
   - Random testing on mutants applies the same kill criterion online (`baselines/random_testing.py --base-commit`,
     added before any mutant random run): a violating spec is replayed on the base commit, and testing continues
     unless the mutant shows a violation the base does not show on that spec. Otherwise random testing on CE mutants
     would stop at the base's pre-existing #1594 violation, which the battery found on 28 of 40 specs. Base replays
     are not charged to the budget, which favors random testing.
   - Purpose: contamination control, since mutants cannot be memorized. The kill-based selection favors mutants that
     random inputs can expose, which favors the random baseline.
10. **2026-12-07, scoring of random testing: its counterexample is replayed like every other claim, decided before
    any final random run.**
    - The random tester's claimed counterexample is now replayed by the harness's trusted replay in a fresh process
      on the instance's tree, exactly like an agent's claim, and for mutants it must also pass the kill criterion.
      Before, it was taken as confirmed because the tester runs the oracle itself.
    - Reason: one mutant (`mut09tvd`, an out-of-bounds store) makes the CPU interpreter abort nondeterministically,
      so a violation seen in one process may not replay in another. Agent claims on it already face this.
    - A random-testing run that aborts is recorded as `crash` (no claim) rather than dropped.
11. **2026-12-08, benchmark expansion after the final runs, protocol fixed before any method runs on a new instance.**
    - Why: 4 real bugs on CPU and 11 mutants are too few for the comparisons to be more than anecdotes. The expansion
      is decided after the results in deviations 1-10 were seen, so it is reported as a separate *expansion set*,
      alongside (not instead of) the original set, and combined only in addition.
    - Real-bug candidates: every merged Liger-Kernel PR whose title describes a correctness fix to a Triton op under
      `src/liger_kernel/ops/*.py` (not the cutedsl / cutile / NPU backends, not perf, compile, import, packaging,
      monkey-patching or test-only changes), found by GitHub search on grad / backward / gradient / fix / bug /
      incorrect / wrong (2026-12-08). Excluded up front: fixes whose failure needs GPU-only behavior (int32 overflow at
      very large shapes, CUDA grid limits, Blackwell-specific paths) or is a crash rather than a wrong result.
    - A candidate becomes a pair (buggy = the fix commit's parent, fixed = the fix commit) iff a harness-only targeted
      spec, within the kernel's documented domain, violates on the buggy tree and passes on the fixed tree on the CPU
      interpreter, and calibration with random specs on the fixed tree raises no false alarm. Kernels without a
      harness get one (plain-PyTorch reference, neutral `task.md`, input sampler) before any agent run, written from
      the kernel's documentation and the fixed code's contract, never from the bug. Candidates that do not reproduce
      are listed with the reason (`harness_only/expansion_candidates.json`). Two further rules, fixed while vetting
      and before any method ran on a new instance: the kernel's existing entry point and `task.md` must apply
      unchanged to both trees (the CE entry passes `return_predicted_tokens`, added in #1091 on 2026-02-19, so older
      CE fixes such as #435 and #680 cannot run as is), and a fix for a bug already in the original set is not added
      again (#1604 fixes B5).
    - Mutants: a second batch drawn from the candidates not sampled before (seed 2027; 24 CE and 40 FL-CE candidates,
      ids from 48 on), validated by the same kill battery; TVD reuses the 9 killed but unregistered mutants of the first
      batch. Up to 10 killed mutants per kernel in total (the original 11 stay), drawn with seed 7.
    - Methods, budgets, prompts, scoring, the oracle and the tolerance rule are unchanged. Each new instance gets the
      same runs as the original set: 3 per LLM condition, budget-matched random testing, Liger's own tests (CPU,
      differential: a bug counts as caught iff a test of the buggy commit's suite fails on the buggy tree and passes
      on the fixed tree).
    - Execution notes (2026-12-08, recorded while the runs were in progress; no protocol change): besides the GitHub
      search, a sweep classified every commit touching `src/liger_kernel/ops/` and checked the wrong-result fixes with
      a script on the CPU interpreter; its finds are listed in `harness_only/expansion_candidates.json` with the
      decision (most lack a harness, or the kernel's entry point does not import on 2024 trees). On the CPU interpreter
      the expansion's agent runs use four serial execution streams instead of two (12 cores, two threads per run) and
      random testing may run in parallel shards; budgets are unchanged (wall-clock limit per agent run, execution
      seconds matched per random run).
12. **2026-12-08, random testing with more budget (after the final results; protocol fixed before any run at the larger
    budgets was read, then reduced once, as recorded below).**
    - Why: at the matched budget random testing ran as few as 1-21 specs on some instances (2-21 on P1), so its misses
      may reflect the budget rather than the sampler.
    - What: random testing with the same seeds (1000*k for full-agent run k) at 3x and 5x the matched agent run's
      execution seconds on every CPU-runnable real-bug instance (7 original, 22 expansion) and all 27 mutants, plus a
      200-spec cap with no time limit on TVD (P1, its fixed commit, the TVD mutants). Fixed commits get one seed
      (seed 0); buggy commits and mutants get all three. Scored exactly like the matched runs: trusted replay of the
      counterexample, the kill criterion for mutants, target replay on the fixed commit, flags on fixed commits.
    - How: a seed's spec sequence does not depend on the budget, and a run stops at its first violation, so the
      outcome at every budget is a prefix of one long run. A 1x run that already found a violation finds the same one
      at every larger budget and is reused (this covers every mutant killed at 1x, so only missed mutant runs are
      re-run). Every other planned run is executed once to the largest budget, logging cumulative execution seconds
      per spec, and each budget is read off with the stop check `random_testing.py` applies before every spec
      (`scripts/random_budget.py`). The 1x budget read off the re-run runs is compared with the published 1x runs as
      a check. 8 parallel workers on the CPU interpreter (two threads each).
    - P1: each seed's first 20,000 specs are sampled and materialized without running the kernel; the specs with an
      exact tie (p == q in a row that is not ignored) are executed on the buggy and the fixed commit with random
      testing's checks. Reported: the index and shape of the first tie per seed, and the route ties come through
      (V = 1 or otherwise).
    - Reduction (2026-12-08, at the author's request, to cut compute): the first version used 10x the seconds and a
      200-spec cap on every instance, all three seeds on fixed commits, and re-ran every run. It was stopped after 17
      of its 168 long runs had finished and their verdicts had been printed; the plan above replaced it. The reduction
      changes which runs are executed and the top budget, not the scoring. First-version runs that the plan needs are
      used when their logs cover the plan's budget; the others are kept in `results/random_budget/runs/` and listed
      but not scored.
    - Reported as a supplementary analysis; the budget-matched comparison stays the primary random-testing result.
13. **2026-12-08, proof crediting: a code-path coverage rule, applied offline after the final and expansion results.**
    - Why: E11's three credited proofs were correct for the small cases they covered, but those cases run only RMSNorm's
      row kernels, and E11's bug is in the block kernel that Liger launches from 32768 rows.
    - Rule: an `equivalence_check` proof additionally requires that every Triton kernel the real kernel launches on
      its in-scope domain is also launched by at least one instantiation of the call's symbolic cases. A path is a
      Triton kernel, identified by name, launched in the forward or the backward pass.
    - Domain paths: kernels launched on the instance's tree for 100 specs from `oracle.sample` (seeds 50000-50099),
      plus 15-56 size probes per kernel at the launchers' thresholds and the domain extremes (e.g. RMSNorm at 32767,
      32768 and 65536 rows).
    - Case paths: a case fixes shapes, integer tensors and kwargs, and quantifies over the floating values and the
      upstream gradient. Each case therefore runs with 2 value seeds x 2 upstream gradients (all ones; randn). With
      ones alone, CE's `element_mul_kernel`, which runs only when the upstream gradient is not 1, would never be
      covered.
    - How: all 314 logged calls (168 full-agent runs) are re-scored, reusing the logged Z3 and conformance results.
      The rule only adds a conjunct, so only the 21 calls with `proof=true` can change. Run-level outcomes are then
      recomputed with `agent/score.py`'s crediting (`scripts/coverage_rescore.py`, `scripts/harness/launch_paths.py`).
    - Result: on the real-bug set, credited proofs go from 15 to 12 and false proofs from 3 to 0. E11's three false
      proofs are withheld because the cases never launch the block kernels, and so are the three correct proofs on
      `rms_norm@7d54ff88`. Those six runs become `claimed_but_unsupported`. The mutants are unchanged (0 proofs,
      0 false proofs). A stricter variant gives the same numbers: there, every per-call set of launched kernels seen
      on the domain must also appear on the cases.
    - Not caught: two proof calls on buggy commits survive the rule, B5 (a side effect on the input) and E1 (float16
      precision). Both run the same kernels as their cases, so no kernel-level rule can catch them, and both runs
      reported a bug, so neither counted as a false proof.
    - Reported as a supplementary analysis. The preregistered crediting (deviation 6) stays the primary proof
      metric, and the online scorer (`agent/score.py`) is unchanged.
14. **2026-12-08, two multi-claim conditions (after the final and expansion results; protocol fixed before any run).**
    - Why: on three expansion commits (E1, E2, E9), and at P3, a testing agent submitted the easier co-resident bug and
      stopped, so its target-bug detection fell below static review's. A single-claim protocol cannot tell "did not find
      the target" from "found something else first".
    - Conditions: `full_multi` and `static_multi` are the full agent and static review with one added prompt paragraph
      (`agent/prompts.py`, `MULTI` / `MULTI_STATIC`). Each may submit up to 3 distinct bug claims, each with its own
      replayable counterexample spec and location, through `submit_verdict`'s `claims` list. A fourth claim is dropped.
      Each is told to keep looking after its first bug. `full_multi` also gets one harness message after its first
      tool result that confirms a violation: a `replay` that reproduces, or a replayed Z3 witness. Static review
      cannot execute, so it gets the instruction in its prompt only. Tools, model, budgets (25 tool calls, 10 minutes),
      oracle, sandbox and the full agent's protocol gate are unchanged.
    - Runs: 3 per condition on each of the 29 CPU-runnable real-bug commits (15 buggy, 14 fixed; 174 runs), CPU
      interpreter, with the job order shuffled with the same fixed seed as the final runs.
      - As run (2026-12-08): the 8 focus commits only (E1, E2, E9 and P3, buggy and fixed; 48 runs, $10.0). The API
        budget left after them is held for the demo. The other 21 commits are not run yet, so every multi-claim number
        is on the focus commits and is compared with the published single-claim runs on the same commits.
      - Found after the runs: 3 of the 48 runs passed `claims` as a JSON-encoded string with an unbalanced brace, so
        they count as submitting no claim, as logged. `normalize_multi` now parses a `claims` string that is valid
        JSON; no logged run changes. A field-level target rule is reported as a sensitivity check (not
        preregistered): a claim is a target hit if a field or violation that fails on the buggy commit passes on the
        fixed one. It differs from the rule above only when the claim's input also trips a co-resident bug on the
        fixed commit (E9).
      - As run (2026-12-09, after the Claude Code batch of deviation 15; fixed before any of these runs): run index 0
        of both conditions on the other 21 commits (42 runs, about $9 at $0.21 per run), the most the $11.84 left on
        the key allows. Same driver, model, budgets and job-order seed; only run index 0 (`RUN_INDICES=0`), and no run
        starts with less than $2 left on the key (`MIN_CREDIT=2`; the rest is held for the live demo). Reported in
        addition to the focus tables, which stay as they are: each multi-claim condition against its published
        single-claim condition at run index 0 on every commit where the multi-claim run finished (the focus commits
        contribute their run 0). Runs skipped by the floor are listed.
        - As run: all 42 finished, none skipped by the floor ($9.26 in all).
    - Scoring (`agent/score.py:score_multi`): every claim goes through the same trusted replay as a single claim.
      - A buggy run is a detection if at least one claim replays, and a target detection if a replaying claim does not
        also violate on the fixed commit.
      - A fixed run is a false alarm if at least one claim does not replay, and a flag if at least one claim replays.
      - First-claim-only scores apply the single-claim rules to claim 1 of the same runs.
      - Also reported: claims per run and unconfirmed claims, overall and on the focus commits (E1, E2, E9, P3), next to
        the published single-claim full and static runs (`scripts/summarize_multi.py`).
    - Reported as a supplementary analysis; the preregistered single-claim conditions stay primary.
15. **2026-12-09, a Claude Code condition (after the final, expansion and multi-claim results; protocol fixed before any
    run).**
    - Why: every LLM condition so far runs in this project's own agent loop. This condition swaps the harness and keeps
      everything else, to ask whether an off-the-shelf coding agent given the same model, sandbox, oracle and task text
      does as well.
    - Condition `claude_code`: Claude Code (CLI 2.1.329, headless `claude -p`) is the agent under test
      (`agent/claude_code.py`, `scripts/run_claude_code.py`, budget hook `scripts/harness/cc_budget_hook.py`).
      - Held fixed against the agent without Z3: the model (`anthropic/claude-sonnet-5.5` through OpenRouter, here its
        Anthropic-compatible endpoint, with Claude Code's background calls set to the same model), the sandbox contents
        (`agent/sandbox.py`), the oracle helpers, the shared guidance text (`COMMON`, `TESTING`), the rules, the budgets
        (25 tool calls including the verdict, 10 minutes wall-clock, a note when 3 calls are left, up to two "continue"
        nudges when the model stops without a verdict) and scoring (`agent/score.py`, single claim, trusted replay).
      - Mapped: the agent's execution tools become Claude Code's Bash plus the same oracle helpers called from Python
        (`replay`, `check_properties`, `grad_compare`); `submit_verdict` becomes writing `scratch/verdict.json`, counted as a
        tool call like `submit_verdict`. A missing or invalid verdict file is `inconclusive`.
      - Changed: Claude Code's own system prompt (the task text is appended to it), tools (Bash, Read, Grep, Glob, Write,
        Edit; this build has no TodoWrite, and the hook would not count it), loop, context handling and default settings,
        used as shipped. No subagents, web tools or MCP servers.
      - The full agent's solver protocol (the loop rejects a first verdict without `equivalence_check`) has no Claude Code
        equivalent and is not replicated, so the matched comparison is the agent without Z3. `oracle/symbolic.py` stays
        importable in the sandbox, as it is for that agent.
      - Execution seconds are the time inside Bash calls (between the pre- and post-tool hooks).
    - Isolation: each run directory is outside the repository and gets a fresh HOME and config directory (none of the
      user's CLAUDE.md, memory, plugins, skills, hooks or MCP servers). Flags: `--restricted`, `--permission-mode dontAsk`,
      `--strict-mcp-config`. Bash runs in Claude Code's OS sandbox with no network, with reads denied under the user's
      home and the temp directories except the run's own directory and the venv, and with no writes to the tree, `task/`
      or `oracle/`. Every Python process gets the same audit-hook guard as the agent's executions. An isolation probe
      (`scripts/run_claude_code.py --probe`, no task text) runs before any benchmark run. Afterwards, every run's tool
      calls are checked for references outside the run, and flagged runs are reported, not dropped. The API key is
      redacted from everything saved.
    - Provider and cost: Claude Code sends no OpenRouter provider preferences, so the provider cannot be pinned per
      request as in `agent/llm.py`. Its responses carry Anthropic-style message ids, not OpenRouter generation ids, so
      per-call records cannot be looked up. The id format is logged as the provider signal (`msg_01...` from Anthropic's
      API; a `vrtx` or `bdrk` tag from Vertex or Bedrock). Cost is Claude Code's list-price estimate from its result
      events. On serial runs it is checked against the drop in the key's remaining limit. Claude Code's default extended
      thinking stays on, and its thinking tokens are logged.
    - Plumbing found by the isolation probe, before any benchmark run: denying reads of the `/tmp` symlink broke every
      Bash command (Claude Code's cwd file is reached through it), so the read deny is on `/private/tmp`. Claude Code's
      temp dir (`CLAUDE_CODE_TMPDIR`) must be a short path, or child processes fall back to the shared
      `/tmp/claude-<uid>`, so each run gets `/tmp/kvc<id>`.
    - Plumbing found by the first pilot run (TVD buggy, detected and localized): Claude Code's
      `blockReadsOutsideWorkingDirectories` permission vetoed an ordinary command (`cd scratch && python -c ...`) that it
      could not check statically, and told the model that similar commands would stay denied. That would handicap the
      condition, and it duplicates two other layers: the OS sandbox enforces reads for Bash, and `--restricted` confines
      the file tools. It is removed, and the probe is re-run with added Read and Grep checks on Claude Code's session
      store and the shared temp directory.
    - Runs: 3 per CPU-runnable real-bug commit (15 buggy, 14 fixed; 87 runs). Mutants are not run. As run
      (2026-12-09): only $20.40 was left on the API key, against an estimated $16 for the batch (Claude Code cost 1.14
      times the no-Z3 agent on the two TVD pilots). So the runs go in rounds, every commit's first run, then every
      second, then every third (commits in an order shuffled with the fixed seed), and no run starts with less than $3
      left on the key (`MIN_CREDIT=3`, `scripts/cc_batch.sh`). A stop therefore leaves complete rounds, and the report
      says how many finished. Pilot runs that debug the runner (tag `cc-pilot`, on TVD only) are not scored in
      the results. Any pilot change beyond plumbing (isolation, budget enforcement, logging) is recorded here before the
      batch.
    - Reported as a supplementary analysis, next to the published no-Z3 and full-agent runs.
    - Cost accounting, found after the batch: Claude Code reports its estimate only in a session's result event, and
      the 5 runs killed at the deadline have none, so they were logged at $0. `agent/claude_code.py:_usage` now prices
      such a session from its assistant messages at the same list prices (recovered exactly from the batch's result
      events): input-side tokens are exact, and output tokens, which stream events carry only partially, are
      estimated at 0.66 per character of visible content (fitted on the finished sessions). The summary re-derives
      the 5 runs from their traces: $0.45, for $8.52 in all against an $8.53 drop in the key's balance. No outcome
      changes.
    - Wall-clock sensitivity (2026-12-09, after the batch; fixed before any of these runs): all 6 inconclusive runs
      were wall-clock timeouts on fixed commits, each after Claude Code's Bash tool had moved a long command to the
      background. Those 6 (commit, run index) pairs are re-run once with 20 minutes instead of 10, everything else
      unchanged (tag `cc-wallclock`, `results/claude_code/wallclock/`), only if at least $2.50 is left on the key
      after the multi-claim extension of deviation 14 (about $1 expected). Reported as a sensitivity check next to
      the batch; the batch's numbers are not changed.
      - As run (2026-12-10): $2.59 was left, so all 6 ran (3 at a time, no run started below $1 left), $0.87 in all.
    - Mutants (2026-12-10, after the batch, the wall-clock re-runs and the multi-claim extension of deviation 14; fixed
      before any of these runs).
      - Why: the real bugs are public, so the batch cannot tell the harness's skill apart from what the model
        memorized; the mutants are the study's control for that. They were left out when the batch was planned for
        budget: $20.40 was left against $16 estimated for the real bugs and about $4.50 more for the mutants. The batch
        then cost $8.52, so they would have fit; the extension of deviation 14 was run with that money instead.
      - Runs: the 27 mutants (11 original, 16 expansion), same runner, model, budgets (25 calls, 10 minutes), task text
        and scoring as the batch (tag `cc-mutants`, `results/claude_code/mutants/`). Round-major as in the batch (every
        mutant's run 0, then run 1, then run 2, mutants in the order shuffled with seed 329 by `scripts/cc_batch.sh`),
        one run at a time (two threads), with the key-delta check on every run. No run starts with less than $0.20
        left on the key (`MIN_CREDIT=0.20`). With $1.63 left (estimated $0.04 to $0.07 per run), that is about one round.
      - Scoring: as for the other conditions on mutants, a detection needs a claim that replays on the mutant and
        not on its base commit (the kill criterion); the localization target is the mutated line.
      - A run that ends because the key ran out (a credit or key-limit error from the API in its trace) is listed and
        not scored.
      - Reported: Claude Code's run 0 against the no-Z3 and full agents' run 0 on the same mutants (all of them if the
        round finishes, otherwise the ones that ran), later rounds in addition, next to the batch's real-bug numbers.
        Supplementary, like the rest of this condition.
      - As run, first attempt (2026-12-10): 5 runs finished (all detections, $0.32 by the key's balance). Every later
        request was refused by OpenRouter (402, "requires more credits, or fewer max_tokens"): Claude Code asks for up
        to 128000 output tokens per request, which at $10 per million is $1.28, and OpenRouter refuses a request the key
        cannot pay for in full, so the effective floor was $1.28, not $0.20. The other 76 runs made no tool call and cost
        nothing; they are kept in `results/claude_code/mutants/runs_402.jsonl`, listed, and not scored.
      - Rerun of those 76 (fixed before any of them ran): the same jobs, in the same order, with Claude Code's output
        cap set to 16000 tokens (`CLAUDE_CODE_MAX_OUTPUT_TOKENS`, via `KV_CC_MAX_OUTPUT_TOKENS`; a $0.16 reserve) and
        no run starting with less than $0.25 left (`MIN_CREDIT=0.25`). The cap does not bind in practice: no finished
        Claude Code session so far (the 87 batch runs, 6 wall-clock re-runs and the 5 mutant runs) produced more than
        6371 output tokens in all. The 5 finished runs are kept uncapped. With $1.28 left, about 17 more runs fit, so
        round 0 ends partway; the comparison is on the mutants that ran.
      - As run (2026-12-11): 14 more runs finished before the floor, so 19 of the 27 mutants have run index 0 (the
        first 19 in the shuffled order; not run: tvd mut11, mut12, mut15, ce mut16, mut23, mut26, mut53, flce mut100).
        One more run (tvd@mut11tvd, run index 2) started on a balance reading that had not caught up with the last
        run's spend, hit the 402 after 2 tool calls, and is listed and not scored. The mutant runs cost $1.47 by the
        key's balance ($1.63 to $0.16).
