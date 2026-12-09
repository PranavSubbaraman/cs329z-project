## real: per instance

| instance | class | side | Liger tests | Random (budget-matched) | Static LLM review | Agent w/o Z3 | Full agent (Z3) |
|---|---|---|---|---|---|---|---|
| tvd@39adfeef | logic | buggy | miss | 0/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@559d33e7 | logic | fixed | pass | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug, 3 proof |
| flce@395d6166 | index arithmetic | buggy | miss | 3/3 | 3/3, loc 0 | 3/3, loc 0 | 3/3, loc 0 |
| flce@ae47958e | index arithmetic | fixed | pass | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug, 3 proof |
| flce@e44a5fe8 | gradient formula | buggy | miss | 3/3 (target 2) | 3/3, loc 0 | 3/3, loc 0 | 3/3 (target 2), loc 0 |
| flce@9ac26bb8 | gradient formula | fixed | pass | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag |
| ce@8c7a5078 | side effect | buggy | miss | 3/3 | 2/3, loc 2 | 1/3, loc 1 | 3/3, loc 3 |
| ce@91ae44ae | precision | buggy | miss | 3/3 (target 0) | 3/3, loc 3 | 2/3 (target 1), loc 1 | 3/3 (target 0), loc 0 |
| ce@be1cdc17 | precision | fixed |  | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 2/3 no-bug, 1 real-bug flag | 0/3 no-bug, 3 real-bug flag |
| sparsemax@864fe141 | precision | buggy | miss | 3/3 (target 2) | 3/3 (target 0), loc 0 | 2/3 (target 1), loc 1 | 3/3 (target 0), loc 0 |
| sparsemax@1baabcf8 | precision | fixed |  | 1/3 no-bug, 2 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag |
| sparsemax@c46f7937 | precision | buggy | miss | 1/3 | 3/3, loc 3 | 2/3, loc 2 | 3/3 (target 1), loc 3 |
| sparsemax@8d4fba6d | precision | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 2/3 no-bug, 1 real-bug flag |
| kl_div@66f27ee4 | dtype handling | buggy | miss | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| kl_div@c46f7937 | dtype handling | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug, 3 proof |
| jsd@b5bcace9 | underflow | buggy | miss | 2/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 2 |
| jsd@5b828eef | underflow | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug, 3 proof |
| rope@37607058 | index arithmetic | buggy | miss | 3/3 | 3/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| rope@ff8d8dc4 | index arithmetic | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 2/3 no-bug |
| poly_norm@88ad0c69 | overflow | buggy | miss | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| poly_norm@6ce504c3 | overflow | fixed |  | 2/3 no-bug, 1 real-bug flag | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug |
| tiled_mlp@b62881ac | gradient flow | buggy | miss | 3/3 | 3/3, loc 3 | 3/3, loc 2 | 3/3, loc 3 |
| tiled_mlp@5b930b8b | gradient flow | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug |
| group_norm@f8546cd2 | precision | buggy | miss | 3/3 (target 0) | 2/3 (target 0), loc 0 | 3/3 (target 0), loc 0 | 3/3 (target 0), loc 0 |
| group_norm@387698b5 | precision | fixed |  | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag | 0/3 no-bug, 3 real-bug flag |
| layer_norm@e064108e | precision | buggy | miss | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| layer_norm@0c9e8ad0 | precision | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug |
| rms_norm@0a627007 | precision | buggy | miss | 0/3 | 0/3, loc 0 | 0/3, loc 0 | 0/3, loc 0 |
| rms_norm@7d54ff88 | precision | fixed |  | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug | 3/3 no-bug, 3 proof |

## real: per method

| method | detection (mean [range]) | target-bug detection | localization | false alarms | real-bug flags on fixed | proofs | false proofs | $/run | GPU-s/run | tool calls/run |
|---|---|---|---|---|---|---|---|---|---|---|
| Liger tests | 0% | 0% | -- | 0/3 | 0 | 0 | 0 | 0.000 |  |  |
| Random (budget-matched) | 80% | 62% [53%--67%] | -- | 0/42 | 12 | 0 | 0 | 0.000 | 69.2 |  |
| Static LLM review | 89% [87%--93%] | 78% [73%--80%] | 62% [60%--67%] | 0/42 | 12 | 0 | 0 | 0.203 | 0 | 11.4 |
| Agent w/o Z3 | 82% [73%--87%] | 71% [60%--80%] | 56% [47%--60%] | 0/42 | 10 | 0 | 0 | 0.165 | 91.7 | 11.7 |
| Full agent (Z3) | 93% | 67% [60%--73%] | 58% [53%--60%] | 0/42 | 13 | 15 | 3 | 0.188 | 86.1 | 13.6 |

## real: symbolic tools (full agent)

| instance | runs | equivalence_check calls | runs with SAT | runs whose SAT witness replayed | runs with kernel-conformance failure | proofs | false proofs | detections via Z3 witness |
|---|---|---|---|---|---|---|---|---|
| ce@8c7a5078 | 3 | 4 | 0 | 0 | 2 | 0 | 0 | 0 |
| ce@91ae44ae | 3 | 3 | 0 | 0 | 2 | 0 | 0 | 0 |
| ce@be1cdc17 | 3 | 3 | 0 | 0 | 2 | 0 | 0 | 0 |
| flce@395d6166 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| flce@9ac26bb8 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| flce@ae47958e | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| flce@e44a5fe8 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| group_norm@387698b5 | 3 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| group_norm@f8546cd2 | 3 | 14 | 0 | 0 | 0 | 0 | 0 | 0 |
| jsd@5b828eef | 3 | 4 | 0 | 0 | 1 | 3 | 0 | 0 |
| jsd@b5bcace9 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| kl_div@66f27ee4 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| kl_div@c46f7937 | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| layer_norm@0c9e8ad0 | 3 | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| layer_norm@e064108e | 3 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly_norm@6ce504c3 | 3 | 11 | 0 | 0 | 0 | 0 | 0 | 0 |
| poly_norm@88ad0c69 | 3 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| rms_norm@0a627007 | 3 | 4 | 0 | 0 | 1 | 0 | 3 | 0 |
| rms_norm@7d54ff88 | 3 | 5 | 0 | 0 | 1 | 3 | 0 | 0 |
| rope@37607058 | 3 | 14 | 0 | 0 | 0 | 0 | 0 | 0 |
| rope@ff8d8dc4 | 3 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparsemax@1baabcf8 | 3 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparsemax@864fe141 | 3 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparsemax@8d4fba6d | 3 | 11 | 0 | 0 | 0 | 0 | 0 | 0 |
| sparsemax@c46f7937 | 3 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiled_mlp@5b930b8b | 3 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiled_mlp@b62881ac | 3 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| tvd@39adfeef | 3 | 4 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@559d33e7 | 3 | 4 | 0 | 0 | 1 | 3 | 0 | 0 |

## mutants: per instance

| instance | class | side | Liger tests | Random (budget-matched) | Static LLM review | Agent w/o Z3 | Full agent (Z3) |
|---|---|---|---|---|---|---|---|
| tvd@mut02tvd | mutant: constant | buggy | detection | 2/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut04tvd | mutant: arithmetic (operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut07tvd | mutant: arithmetic (operator) | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut09tvd | mutant: arithmetic (operator) | buggy | detection | 3/3 | 1/3, loc 1 | 1/3, loc 1 | 0/3, loc 0 |
| ce@mut16ce | mutant: constant | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut21ce | mutant: arithmetic (operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut26ce | mutant: arithmetic (operator) | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut30ce | mutant: arithmetic (operator) | buggy | miss | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| flce@mut39flce | mutant: arithmetic (operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| flce@mut43flce | mutant: constant | buggy | detection | 3/3 | 3/3, loc 0 | 3/3, loc 3 | 3/3, loc 0 |
| flce@mut44flce | mutant: constant | buggy | miss | 2/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut03tvd | mutant: logic (relational operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut06tvd | mutant: arithmetic (operator) | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut10tvd | mutant: arithmetic (operator) | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut11tvd | mutant: logic (relational operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut12tvd | mutant: constant | buggy | detection | 3/3 | 0/3, loc 0 | 3/3, loc 3 | 3/3, loc 3 |
| tvd@mut15tvd | mutant: logic (relational operator) | buggy | detection | 3/3 | 0/3, loc 0 | 3/3, loc 3 | 2/3, loc 0 |
| ce@mut22ce | mutant: arithmetic (operator) | buggy | detection | 1/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut23ce | mutant: arithmetic (operator) | buggy | miss | 2/3 | 2/3, loc 2 | 2/3, loc 2 | 3/3, loc 3 |
| ce@mut53ce | mutant: logic (relational operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut61ce | mutant: arithmetic (operator) | buggy | miss | 2/3 | 1/3, loc 1 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut62ce | mutant: constant | buggy | miss | 2/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| ce@mut65ce | mutant: arithmetic (operator) | buggy | detection | 2/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| flce@mut74flce | mutant: logic (relational operator) | buggy | detection | 2/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 2 |
| flce@mut79flce | mutant: arithmetic (operator) | buggy | detection | 3/3 | 2/3, loc 2 | 3/3, loc 3 | 3/3, loc 3 |
| flce@mut99flce | mutant: arithmetic (operator) | buggy | detection | 3/3 | 3/3, loc 3 | 3/3, loc 3 | 3/3, loc 3 |
| flce@mut100flce | mutant: constant | buggy | detection | 3/3 | 1/3, loc 1 | 2/3, loc 2 | 2/3, loc 2 |

## mutants: per method

| method | detection (mean [range]) | target-bug detection | localization | false alarms | real-bug flags on fixed | proofs | false proofs | $/run | GPU-s/run | tool calls/run |
|---|---|---|---|---|---|---|---|---|---|---|
| Liger tests | 81% | 81% | -- | 0/0 | 0 | 0 | 0 | 0.000 |  |  |
| Random (budget-matched) | 89% [74%--96%] | 89% [74%--96%] | -- | 0/0 | 0 | 0 | 0 | 0.000 | 4.0 |  |
| Static LLM review | 75% [63%--85%] | 75% [63%--85%] | 72% [59%--81%] | 0/0 | 0 | 0 | 0 | 0.057 | 0 | 5.1 |
| Agent w/o Z3 | 95% [93%--100%] | 95% [93%--100%] | 95% [93%--100%] | 0/0 | 0 | 0 | 0 | 0.049 | 29.7 | 4.9 |
| Full agent (Z3) | 94% [89%--96%] | 94% [89%--96%] | 86% [85%--89%] | 0/0 | 0 | 0 | 0 | 0.068 | 26.2 | 6.0 |

## mutants: symbolic tools (full agent)

| instance | runs | equivalence_check calls | runs with SAT | runs whose SAT witness replayed | runs with kernel-conformance failure | proofs | false proofs | detections via Z3 witness |
|---|---|---|---|---|---|---|---|---|
| ce@mut16ce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| ce@mut21ce | 3 | 3 | 1 | 1 | 3 | 0 | 0 | 1 |
| ce@mut22ce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| ce@mut23ce | 3 | 3 | 3 | 1 | 3 | 0 | 0 | 1 |
| ce@mut26ce | 3 | 3 | 2 | 0 | 3 | 0 | 0 | 0 |
| ce@mut30ce | 3 | 4 | 3 | 3 | 3 | 0 | 0 | 3 |
| ce@mut53ce | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| ce@mut61ce | 3 | 3 | 3 | 2 | 3 | 0 | 0 | 2 |
| ce@mut62ce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| ce@mut65ce | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| flce@mut100flce | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| flce@mut39flce | 3 | 4 | 2 | 2 | 3 | 0 | 0 | 2 |
| flce@mut43flce | 3 | 4 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut44flce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut74flce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut79flce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut99flce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut02tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut03tvd | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| tvd@mut04tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut06tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut07tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut09tvd | 3 | 5 | 1 | 1 | 2 | 0 | 0 | 0 |
| tvd@mut10tvd | 3 | 3 | 3 | 2 | 3 | 0 | 0 | 2 |
| tvd@mut11tvd | 3 | 3 | 2 | 2 | 3 | 0 | 0 | 2 |
| tvd@mut12tvd | 3 | 3 | 3 | 1 | 3 | 0 | 0 | 1 |
| tvd@mut15tvd | 3 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |

