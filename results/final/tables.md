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

## real: per method

| method | detection (mean [range]) | target-bug detection | localization | false alarms | real-bug flags on fixed | proofs | false proofs | $/run | GPU-s/run | tool calls/run |
|---|---|---|---|---|---|---|---|---|---|---|
| Liger tests | 0% | 0% | -- | 0/3 | 0 | 0 | 0 | 0.000 |  |  |
| Random (budget-matched) | 75% | 67% [50%--75%] | -- | 0/9 | 3 | 0 | 0 | 0.000 | 28.2 |  |
| Static LLM review | 92% [75%--100%] | 92% [75%--100%] | 42% [25%--50%] | 0/9 | 3 | 0 | 0 | 0.207 | 0 | 11.0 |
| Agent w/o Z3 | 83% [75%--100%] | 83% [75%--100%] | 33% [25%--50%] | 0/9 | 3 | 0 | 0 | 0.161 | 77.3 | 11.8 |
| Full agent (Z3) | 100% | 92% [75%--100%] | 50% | 0/9 | 3 | 6 | 0 | 0.164 | 63.8 | 12.3 |

## real: symbolic tools (full agent)

| instance | runs | equivalence_check calls | runs with SAT | runs whose SAT witness replayed | runs with kernel-conformance failure | proofs | false proofs | detections via Z3 witness |
|---|---|---|---|---|---|---|---|---|
| ce@8c7a5078 | 3 | 4 | 0 | 0 | 2 | 0 | 0 | 0 |
| flce@395d6166 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| flce@9ac26bb8 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| flce@ae47958e | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| flce@e44a5fe8 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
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

## mutants: per method

| method | detection (mean [range]) | target-bug detection | localization | false alarms | real-bug flags on fixed | proofs | false proofs | $/run | GPU-s/run | tool calls/run |
|---|---|---|---|---|---|---|---|---|---|---|
| Liger tests | 82% | 82% | -- | 0/0 | 0 | 0 | 0 | 0.000 |  |  |
| Random (budget-matched) | 94% [91%--100%] | 94% [91%--100%] | -- | 0/0 | 0 | 0 | 0 | 0.000 | 3.3 |  |
| Static LLM review | 85% [64%--100%] | 85% [64%--100%] | 76% [55%--91%] | 0/0 | 0 | 0 | 0 | 0.071 | 0 | 5.8 |
| Agent w/o Z3 | 94% [91%--100%] | 94% [91%--100%] | 94% [91%--100%] | 0/0 | 0 | 0 | 0 | 0.045 | 5.2 | 4.8 |
| Full agent (Z3) | 91% | 91% | 82% | 0/0 | 0 | 0 | 0 | 0.068 | 8.9 | 6.2 |

## mutants: symbolic tools (full agent)

| instance | runs | equivalence_check calls | runs with SAT | runs whose SAT witness replayed | runs with kernel-conformance failure | proofs | false proofs | detections via Z3 witness |
|---|---|---|---|---|---|---|---|---|
| ce@mut16ce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| ce@mut21ce | 3 | 3 | 1 | 1 | 3 | 0 | 0 | 1 |
| ce@mut26ce | 3 | 3 | 2 | 0 | 3 | 0 | 0 | 0 |
| ce@mut30ce | 3 | 4 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut39flce | 3 | 4 | 2 | 2 | 3 | 0 | 0 | 2 |
| flce@mut43flce | 3 | 4 | 3 | 3 | 3 | 0 | 0 | 3 |
| flce@mut44flce | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut02tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut04tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut07tvd | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 3 |
| tvd@mut09tvd | 3 | 5 | 1 | 1 | 2 | 0 | 0 | 0 |

