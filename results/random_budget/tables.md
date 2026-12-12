# Random testing with more budget (PREREGISTRATION.md deviation 12)

Plan: 120 of the published 1x runs found a violation and are reused at every budget; 29 were re-run to 5x the matched seconds (and 200 specs on TVD); 19 fixed-commit runs with seeds 1000 and 2000 are not re-run. Fixed-commit columns use seed 0 at every budget, including 1x.

## Real bugs, original set (7 instances)

| budget | detection | target-bug detection | detections | false alarms (seed 0) | real-bug flags on fixed (seed 0) | specs/run |
|---|---|---|---|---|---|---|
| 1x (published) | 75% | 67% [50--75%] | 9/12 | 0/3 | 1 | 27 |
| 3x seconds | 92% [75--100%] | 83% [50--100%] | 11/12 | 0/3 | 1 | 64 |
| 5x seconds | 92% [75--100%] | 83% [50--100%] | 11/12 | 0/3 | 1 | 100 |

## Real bugs, expansion set (22 instances)

| budget | detection | target-bug detection | detections | false alarms (seed 0) | real-bug flags on fixed (seed 0) | specs/run |
|---|---|---|---|---|---|---|
| 1x (published) | 82% | 61% [55--64%] | 27/33 | 0/11 | 2 | 37 |
| 3x seconds | 91% | 67% [55--73%] | 30/33 | 0/11 | 3 | 92 |
| 5x seconds | 94% [91--100%] | 70% [64--73%] | 31/33 | 0/11 | 3 | 129 |

## Real bugs, pooled (15 bugs, 14 fixed commits)

| budget | detection | target-bug detection | detections | false alarms (seed 0) | real-bug flags on fixed (seed 0) | specs/run |
|---|---|---|---|---|---|---|
| 1x (published) | 80% | 62% [53--67%] | 36/45 | 0/14 | 3 | 35 |
| 3x seconds | 91% [87--93%] | 71% [53--80%] | 41/45 | 0/14 | 4 | 85 |
| 5x seconds | 93% | 73% [60--80%] | 42/45 | 0/14 | 4 | 122 |

## All 27 mutants

| budget | detection | target-bug detection | detections | specs/run |
|---|---|---|---|---|
| 1x (published) | 89% [74--96%] | 89% [74--96%] | 72/81 | 4 |
| 3x seconds | 100% | 100% | 81/81 | 5 |
| 5x seconds | 100% | 100% | 81/81 | 5 |

## TVD (P1 and the TVD mutants), including the 200-spec cap

| budget | P1 detections / 3 | P1 target | flags on P1's fixed commit (seed 0) | TVD mutant runs killed |
|---|---|---|---|---|
| 1x (published) | 0 | 0 | 0 | 29/30 |
| 3x seconds | 2 | 2 | 0 | 30/30 |
| 5x seconds | 2 | 2 | 0 | 30/30 |
| 200 specs | 3 | 3 | 0 | 30/30 |

## Per instance

Runs with a confirmed detection (buggy) or flag (fixed) / runs; @ the counterexample's spec index per seed (- = none); 'not target' = the counterexample also violates on the fixed commit.

| instance | side | 1x (published) | 3x seconds | 5x seconds | 200 specs |
|---|---|---|---|---|---|
| tvd@39adfeef | buggy | 0/3 @-,-,- | 2/3 @38,-,40 | 2/3 @38,-,40 | 3/3 @38,134,40 |
| tvd@559d33e7 | fixed | 0/1 @- | 0/1 @- | 0/1 @- | 0/1 @- |
| flce@395d6166 | buggy | 3/3 @10,1,4 | 3/3 @10,1,4 | 3/3 @10,1,4 |  |
| flce@ae47958e | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| flce@e44a5fe8 | buggy | 3/3 (1 not target) @0,1,2 | 3/3 (1 not target) @0,1,2 | 3/3 (1 not target) @0,1,2 |  |
| flce@9ac26bb8 | fixed | 1/1 @10 | 1/1 @10 | 1/1 @10 |  |
| ce@8c7a5078 | buggy | 3/3 @0,0,2 | 3/3 @0,0,2 | 3/3 @0,0,2 |  |
| tvd@mut02tvd | buggy | 2/3 @1,-,5 | 3/3 @1,23,5 | 3/3 @1,23,5 | 3/3 @1,23,5 |
| tvd@mut04tvd | buggy | 3/3 @0,0,0 | 3/3 @0,0,0 | 3/3 @0,0,0 | 3/3 @0,0,0 |
| tvd@mut07tvd | buggy | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 |
| tvd@mut09tvd | buggy | 3/3 @0,6,3 | 3/3 @0,6,3 | 3/3 @0,6,3 | 3/3 @0,6,3 |
| ce@mut16ce | buggy | 3/3 @0,0,0 | 3/3 @0,0,0 | 3/3 @0,0,0 |  |
| ce@mut21ce | buggy | 3/3 @3,0,0 | 3/3 @3,0,0 | 3/3 @3,0,0 |  |
| ce@mut26ce | buggy | 3/3 @3,0,0 | 3/3 @3,0,0 | 3/3 @3,0,0 |  |
| ce@mut30ce | buggy | 3/3 @3,8,0 | 3/3 @3,8,0 | 3/3 @3,8,0 |  |
| flce@mut39flce | buggy | 3/3 @0,2,1 | 3/3 @0,2,1 | 3/3 @0,2,1 |  |
| flce@mut43flce | buggy | 3/3 @8,3,3 | 3/3 @8,3,3 | 3/3 @8,3,3 |  |
| flce@mut44flce | buggy | 2/3 @-,1,0 | 3/3 @10,1,0 | 3/3 @10,1,0 |  |
| ce@91ae44ae | buggy | 3/3 (3 not target) @0,0,2 | 3/3 (3 not target) @0,0,2 | 3/3 (3 not target) @0,0,2 |  |
| ce@be1cdc17 | fixed | 1/1 @0 | 1/1 @0 | 1/1 @0 |  |
| sparsemax@864fe141 | buggy | 3/3 (1 not target) @20,19,32 | 3/3 (1 not target) @20,19,32 | 3/3 (1 not target) @20,19,32 |  |
| sparsemax@1baabcf8 | fixed | 0/1 @- | 1/1 @497 | 1/1 @497 |  |
| sparsemax@c46f7937 | buggy | 1/3 @-,19,- | 3/3 @497,19,172 | 3/3 @497,19,172 |  |
| sparsemax@8d4fba6d | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| kl_div@66f27ee4 | buggy | 3/3 @2,0,10 | 3/3 @2,0,10 | 3/3 @2,0,10 |  |
| kl_div@c46f7937 | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| jsd@b5bcace9 | buggy | 2/3 @15,-,43 | 2/3 @15,-,43 | 3/3 @15,306,43 |  |
| jsd@5b828eef | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| rope@37607058 | buggy | 3/3 @20,7,2 | 3/3 @20,7,2 | 3/3 @20,7,2 |  |
| rope@ff8d8dc4 | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| poly_norm@88ad0c69 | buggy | 3/3 @0,4,3 | 3/3 @0,4,3 | 3/3 @0,4,3 |  |
| poly_norm@6ce504c3 | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| tiled_mlp@b62881ac | buggy | 3/3 @0,0,1 | 3/3 @0,0,1 | 3/3 @0,0,1 |  |
| tiled_mlp@5b930b8b | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| group_norm@f8546cd2 | buggy | 3/3 (3 not target) @0,0,2 | 3/3 (3 not target) @0,0,2 | 3/3 (3 not target) @0,0,2 |  |
| group_norm@387698b5 | fixed | 1/1 @0 | 1/1 @0 | 1/1 @0 |  |
| layer_norm@e064108e | buggy | 3/3 @3,36,35 | 3/3 @3,36,35 | 3/3 @3,36,35 |  |
| layer_norm@0c9e8ad0 | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| rms_norm@0a627007 | buggy | 0/3 @-,-,- | 1/3 (1 not target) @-,19,- | 1/3 (1 not target) @-,19,- |  |
| rms_norm@7d54ff88 | fixed | 0/1 @- | 0/1 @- | 0/1 @- |  |
| tvd@mut03tvd | buggy | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 |
| tvd@mut06tvd | buggy | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 |
| tvd@mut10tvd | buggy | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 | 3/3 @1,0,0 |
| tvd@mut11tvd | buggy | 3/3 @0,0,0 | 3/3 @0,0,0 | 3/3 @0,0,0 | 3/3 @0,0,0 |
| tvd@mut12tvd | buggy | 3/3 @4,0,5 | 3/3 @4,0,5 | 3/3 @4,0,5 | 3/3 @4,0,5 |
| tvd@mut15tvd | buggy | 3/3 @0,2,3 | 3/3 @0,2,3 | 3/3 @0,2,3 | 3/3 @0,2,3 |
| ce@mut22ce | buggy | 1/3 @-,0,- | 3/3 @3,0,13 | 3/3 @3,0,13 |  |
| ce@mut23ce | buggy | 2/3 @-,1,5 | 3/3 @35,1,5 | 3/3 @35,1,5 |  |
| ce@mut53ce | buggy | 3/3 @3,0,0 | 3/3 @3,0,0 | 3/3 @3,0,0 |  |
| ce@mut61ce | buggy | 2/3 @-,1,5 | 3/3 @35,1,5 | 3/3 @35,1,5 |  |
| ce@mut62ce | buggy | 2/3 @-,1,5 | 3/3 @35,1,5 | 3/3 @35,1,5 |  |
| ce@mut65ce | buggy | 2/3 @-,1,5 | 3/3 @31,1,5 | 3/3 @31,1,5 |  |
| flce@mut74flce | buggy | 2/3 @-,1,3 | 3/3 @19,1,3 | 3/3 @19,1,3 |  |
| flce@mut79flce | buggy | 3/3 @8,3,3 | 3/3 @8,3,3 | 3/3 @8,3,3 |  |
| flce@mut99flce | buggy | 3/3 @0,1,0 | 3/3 @0,1,0 | 3/3 @0,1,0 |  |
| flce@mut100flce | buggy | 3/3 @9,6,11 | 3/3 @9,6,11 | 3/3 @9,6,11 |  |

Check: the 1x budget read off the re-run runs matches the published 1x run in 27/29 runs (same verdict, same counterexample).
- ce@mut22ce run0: published ['no_bug', None, 3], read off ['bug', 3, 4]
- ce@mut22ce run2: published ['no_bug', None, 3], read off ['bug', 13, 14]

Timing: the same specs took 0.97x the published runs' execution seconds (median over 29 runs; p10 0.55, p90 1.12).

Runs finished by the first pass (10x seconds and 200 specs, all seeds) that the plan does not use (not scored, not replayed):

- layer_norm@0c9e8ad0 run1: bug at spec 403 ['grad_compare'], 270.523 s
- poly_norm@6ce504c3 run2: bug at spec 441 ['grad_compare', 'layout_invariance'], 381.151 s
- rms_norm@7d54ff88 run1: bug at spec 19 ['grad_compare'], 897.95 s
- rope@ff8d8dc4 run2: no_bug, 639.677 s
- sparsemax@8d4fba6d run1: no_bug, 2981.06 s
- sparsemax@8d4fba6d run2: no_bug, 1272.844 s
- tiled_mlp@5b930b8b run2: no_bug, 653.068 s
- flce@ae47958e run1: no_bug, 2145.519 s
- flce@ae47958e run2: no_bug, 1022.69 s
