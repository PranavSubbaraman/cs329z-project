# Claude Code vs the published agents (PREREGISTRATION.md deviation 15)

Runs per round (run index: commits): {0: 29, 1: 29, 2: 29}. Every method on the same 45 buggy and 42 fixed (commit, run index) pairs.

| Method | Detected | Target | Localized | Detection rate | Target rate | False alarms / flags (fixed) | Inconclusive (fixed) | $/run | Wall s/run | Exec s/run | Tool calls/run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent w/o Z3 (published) | 37/45 | 32 | 25 | 82% [73–87] | 71% [60–80] | 0 / 10 | 0 | 0.165 | 161 | 92 | 11.7 |
| Full agent (published) | 42/45 | 30 | 26 | 93% [93–93] | 67% [60–73] | 0 / 13 | 1 | 0.188 | 162 | 86 | 13.6 |
| Claude Code | 34/45 | 27 | 19 | 76% [67–80] | 60% [47–67] | 0 / 8 | 6 | 0.098 | 190 | 132 | 5.3 |

Buggy-run outcomes: Agent w/o Z3 (published): {'detection': 37, 'miss': 7, 'miss_unconfirmed_claim': 1}; Full agent (published): {'detection': 42, 'miss': 3}; Claude Code: {'detection': 34, 'miss': 11}

Paired by (buggy commit, run index): detection_vs_no_z3: {'both': 32, 'only_no_z3': 5, 'only_claude_code': 2, 'neither': 6}; target_vs_no_z3: {'both': 26, 'only_no_z3': 6, 'neither': 12, 'only_claude_code': 1}; detection_vs_full: {'both': 34, 'only_full': 8, 'neither': 3}; target_vs_full: {'both': 25, 'only_full': 5, 'neither': 13, 'only_claude_code': 2}

| Instance | Side | Agent w/o Z3 (published) | Full agent (published) | Claude Code |
|---|---|---|---|---|
| tvd@39adfeef | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| tvd@559d33e7 | fixed | 3 ok | 3 ok | 3 ok |
| flce@395d6166 | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| flce@ae47958e | fixed | 3 ok | 3 ok | 2 ok, 1 inconclusive |
| flce@e44a5fe8 | buggy | 3/3 (target 3) | 3/3 (target 2) | 3/3 (target 3) |
| flce@9ac26bb8 | fixed | 3 flag | 3 flag | 1 inconclusive, 2 flag |
| ce@8c7a5078 | buggy | 1/3 (target 1) | 3/3 (target 3) | 2/3 (target 2) |
| ce@91ae44ae | buggy | 2/3 (target 1) | 3/3 (target 0) | 3/3 (target 1) |
| ce@be1cdc17 | fixed | 1 flag, 2 ok | 3 flag | 2 flag, 1 inconclusive |
| sparsemax@864fe141 | buggy | 2/3 (target 1) | 3/3 (target 0) | 2/3 (target 0) |
| sparsemax@1baabcf8 | fixed | 3 flag | 3 flag | 1 ok, 1 flag, 1 inconclusive |
| sparsemax@c46f7937 | buggy | 2/3 (target 2) | 3/3 (target 1) | 0/3 (target 0) |
| sparsemax@8d4fba6d | fixed | 3 ok | 1 flag, 2 ok | 3 ok |
| kl_div@66f27ee4 | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| kl_div@c46f7937 | fixed | 3 ok | 3 ok | 3 ok |
| jsd@b5bcace9 | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| jsd@5b828eef | fixed | 3 ok | 3 ok | 3 ok |
| rope@37607058 | buggy | 3/3 (target 3) | 3/3 (target 3) | 1/3 (target 1) |
| rope@ff8d8dc4 | fixed | 3 ok | 1 inconclusive, 2 ok | 2 ok, 1 inconclusive |
| poly_norm@88ad0c69 | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| poly_norm@6ce504c3 | fixed | 3 ok | 3 ok | 3 ok |
| tiled_mlp@b62881ac | buggy | 3/3 (target 3) | 3/3 (target 3) | 3/3 (target 3) |
| tiled_mlp@5b930b8b | fixed | 3 ok | 3 ok | 3 ok |
| group_norm@f8546cd2 | buggy | 3/3 (target 0) | 3/3 (target 0) | 3/3 (target 0) |
| group_norm@387698b5 | fixed | 3 flag | 3 flag | 3 flag |
| layer_norm@e064108e | buggy | 3/3 (target 3) | 3/3 (target 3) | 2/3 (target 2) |
| layer_norm@0c9e8ad0 | fixed | 3 ok | 3 ok | 3 ok |
| rms_norm@0a627007 | buggy | 0/3 (target 0) | 0/3 (target 0) | 0/3 (target 0) |
| rms_norm@7d54ff88 | fixed | 3 ok | 3 ok | 2 ok, 1 inconclusive |

Wall-clock sensitivity: the timed-out (commit, run index) pairs re-run once with 20 minutes (fresh samples, not continuations):

| Instance | Run | Outcome | Stop | Wall s | Tool calls | Backgrounded | $ |
|---|---|---|---|---|---|---|---|
| ce@be1cdc17 | 2 | possible_new_bug | verdict | 51 | 4 | 0 | 0.114 |
| flce@9ac26bb8 | 0 | possible_new_bug | verdict | 62 | 6 | 0 | 0.149 |
| flce@ae47958e | 1 | correct_no_bug | verdict | 99 | 9 | 0 | 0.200 |
| rms_norm@7d54ff88 | 1 | correct_no_bug | verdict | 733 | 6 | 1 | 0.164 |
| rope@ff8d8dc4 | 2 | correct_no_bug | verdict | 697 | 8 | 2 | 0.146 |
| sparsemax@1baabcf8 | 2 | possible_new_bug | verdict | 41 | 5 | 0 | 0.096 |

Mutants (deviation 15, mutant bullet): every method on the same (mutant, run index) pairs. Pairs per run index: {0: 19}; not scored (the key ran out): ['tvd@mut11tvd run 2'].

run index 0 (19 pairs):

| Method | Detected | Localized | Outcomes | $/run | Wall s/run | Exec s/run | Tool calls/run |
|---|---|---|---|---|---|---|---|
| Agent w/o Z3 (published) | 18/19 | 18 | {'detection': 18, 'miss_unconfirmed_claim': 1} | 0.047 | 17 | 6 | 4.6 |
| Full agent (published) | 18/19 | 16 | {'detection': 18, 'miss_unconfirmed_claim': 1} | 0.054 | 22 | 8 | 5.5 |
| Static review (published) | 18/19 | 17 | {'detection': 18, 'miss_unconfirmed_claim': 1} | 0.046 | 14 | 0 | 4.7 |
| Claude Code | 19/19 | 19 | {'detection': 19} | 0.076 | 100 | 35 | 3.8 |

Paired (detection): vs_no_z3: {'both': 18, 'only_claude_code': 1}; vs_full: {'both': 18, 'only_claude_code': 1}; vs_static: {'both': 18, 'only_claude_code': 1}

| Mutant | Kernel | Agent w/o Z3 (published) | Full agent (published) | Static review (published) | Claude Code |
|---|---|---|---|---|---|
| tvd@mut02tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| tvd@mut04tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| tvd@mut07tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| tvd@mut09tvd | tvd | 0/1 | 0/1 | 1/1, L1 | 1/1, L1 |
| tvd@mut03tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| tvd@mut06tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| tvd@mut10tvd | tvd | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| ce@mut21ce | ce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| ce@mut30ce | ce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| ce@mut22ce | ce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| ce@mut61ce | ce | 1/1, L1 | 1/1, L1 | 0/1 | 1/1, L1 |
| ce@mut62ce | ce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| ce@mut65ce | ce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| flce@mut39flce | flce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| flce@mut43flce | flce | 1/1, L1 | 1/1, L0 | 1/1, L0 | 1/1, L1 |
| flce@mut44flce | flce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| flce@mut74flce | flce | 1/1, L1 | 1/1, L0 | 1/1, L1 | 1/1, L1 |
| flce@mut79flce | flce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |
| flce@mut99flce | flce | 1/1, L1 | 1/1, L1 | 1/1, L1 | 1/1, L1 |

Claude Code on mutants (diagnostics):

```json
{
 "audit_flagged": 0,
 "outside_refs": 0,
 "stop_reasons": {
  "verdict": 19
 },
 "verdicts": {
  "bug": 19
 },
 "estimated_cost_total": 1.446529,
 "key_delta_total": 0.890379,
 "key_delta_runs": 13,
 "unfinished_sessions": 0,
 "runs_with_backgrounded_command": 0,
 "misses": {},
 "first_attempt_402_runs": 76,
 "output_cap": {
  "None": 5,
  "16000": 14
 }
}
```

Claude Code diagnostics (real-bug batch; isolation audit, stop reasons, cost, harness events, effort behind no-bug verdicts, wall-clock re-runs):

```json
{
 "audit_flagged": 0,
 "outside_refs": 0,
 "denied_tool_calls": 3,
 "nudges": 0,
 "stop_reasons": {
  "verdict": 81,
  "wall-clock budget exhausted": 6
 },
 "verdicts": {
  "bug": 42,
  "no_bug": 39,
  "inconclusive": 6
 },
 "forced_verdicts": 6,
 "thinking_tokens_per_run": 689.3448275862069,
 "providers": [
  "anthropic?"
 ],
 "message_ids": {
  "msg_01": 328
 },
 "estimated_cost_total": 8.520091,
 "estimated_cost_total_as_logged": 8.067871,
 "unfinished_sessions": 5,
 "unfinished_cost_total": 0.45222,
 "key_delta_batch": 8.53,
 "tool_use_blocks": {
  "backgrounded": 31,
  "rejected_sleep_poll": 29,
  "rejected_unavailable_tool": 4,
  "tool:Bash": 366,
  "tool:Grep": 2,
  "tool:Monitor": 4,
  "tool:Read": 125,
  "tool:Write": 2,
  "tool_use": 499
 },
 "runs_with_backgrounded_command": 28,
 "outcomes_with_backgrounded_command": {
  "possible_new_bug": 4,
  "correct_no_bug": 9,
  "miss": 5,
  "inconclusive": 6,
  "detection": 4
 },
 "outcomes_without_backgrounded_command": {
  "detection": 30,
  "possible_new_bug": 4,
  "correct_no_bug": 19,
  "miss": 6
 },
 "timeouts": [
  "ce@be1cdc17 run 2",
  "flce@9ac26bb8 run 0",
  "flce@ae47958e run 1",
  "rms_norm@7d54ff88 run 1",
  "rope@ff8d8dc4 run 2",
  "sparsemax@1baabcf8 run 2"
 ],
 "timeouts_with_backgrounded_command": 6,
 "no_bug_effort": {
  "no_z3:buggy": {
   "n": 6,
   "median_wall": 207.91,
   "median_exec": 127.05499999999999,
   "median_tool_calls": 13.5
  },
  "no_z3:fixed": {
   "n": 32,
   "median_wall": 140.96,
   "median_exec": 65.105,
   "median_tool_calls": 13.0
  },
  "full:buggy": {
   "n": 3,
   "median_wall": 333.22,
   "median_exec": 278.72,
   "median_tool_calls": 13
  },
  "full:fixed": {
   "n": 28,
   "median_wall": 127.44500000000001,
   "median_exec": 54.735,
   "median_tool_calls": 14.0
  },
  "claude_code:buggy": {
   "n": 11,
   "median_wall": 176.17,
   "median_exec": 148.26,
   "median_tool_calls": 5
  },
  "claude_code:fixed": {
   "n": 28,
   "median_wall": 96.31,
   "median_exec": 60.7,
   "median_tool_calls": 5.0
  }
 },
 "wallclock_sensitivity": [
  {
   "instance": "ce@be1cdc17",
   "run_index": 2,
   "outcome": "possible_new_bug",
   "verdict": "bug",
   "stop_reason": null,
   "wall_seconds": 50.62,
   "tool_calls": 4,
   "cost": 0.113611,
   "backgrounded": 0
  },
  {
   "instance": "flce@9ac26bb8",
   "run_index": 0,
   "outcome": "possible_new_bug",
   "verdict": "bug",
   "stop_reason": null,
   "wall_seconds": 62.3,
   "tool_calls": 6,
   "cost": 0.14886,
   "backgrounded": 0
  },
  {
   "instance": "flce@ae47958e",
   "run_index": 1,
   "outcome": "correct_no_bug",
   "verdict": "no_bug",
   "stop_reason": null,
   "wall_seconds": 98.64,
   "tool_calls": 9,
   "cost": 0.200275,
   "backgrounded": 0
  },
  {
   "instance": "rms_norm@7d54ff88",
   "run_index": 1,
   "outcome": "correct_no_bug",
   "verdict": "no_bug",
   "stop_reason": null,
   "wall_seconds": 733.36,
   "tool_calls": 6,
   "cost": 0.16354,
   "backgrounded": 1
  },
  {
   "instance": "rope@ff8d8dc4",
   "run_index": 2,
   "outcome": "correct_no_bug",
   "verdict": "no_bug",
   "stop_reason": null,
   "wall_seconds": 696.95,
   "tool_calls": 8,
   "cost": 0.145662,
   "backgrounded": 2
  },
  {
   "instance": "sparsemax@1baabcf8",
   "run_index": 2,
   "outcome": "possible_new_bug",
   "verdict": "bug",
   "stop_reason": null,
   "wall_seconds": 41.4,
   "tool_calls": 5,
   "cost": 0.095942,
   "backgrounded": 0
  }
 ]
}
```
