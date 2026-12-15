# Stage 1 report

**Verdict: REJECTED IN THIS TEST NETWORK.** Floor: TRACKS. Ceiling: DOES NOT TRACK.

## Tracking slopes (95% interval)

| N | Cluster | Floor | Ceiling |
|---|---|---|---|
| 1024 | smart | **0.78** [0.75, 0.81] | **0.28** [0.13, 0.42] |
| 1024 | random | none* | 0.52 [0.37, 0.68] |
| 512 | smart | 0.81 [0.77, 0.85] | 0.03 [−0.09, 0.15] |
| 512 | random | none* | 0.32 [0.16, 0.48] |

All six `p` values were used for each slope. *Random-cluster leak almost never falls to 0.30 (`above range` in 119 of 120 networks), so every `p` was dropped.

The random ceiling slope is not smaller than the smart one, so the ceiling does not depend on smart clusters. Ceilings vary widely between networks (`figures/limits.png`).

## Order test (N = 512, no failed pairs)

| p | n | Pair | Smart | Random |
|---|---|---|---|---|
| 0.5 | 16 | near | 0.650 | 0.186 |
| 0.5 | 16 | far | 0.000 | 0.041 |
| 0.5 | 64 | near | 0.700 | 0.341 |
| 0.5 | 64 | far | 0.000 | 0.191 |
| 0.8 | 16 | near | 0.460 | 0.079 |
| 0.8 | 16 | far | 0.000 | 0.033 |
| 0.8 | 64 | near | 0.528 | 0.190 |
| 0.8 | 64 | far | 0.001 | 0.101 |

## Predictions

Floor tracks (75%): yes. Ceiling tracks (20%): no. Both (15%): no. Far, smart smaller (90%): yes. Near, smart larger (75%): yes.

## Deviations

All tests passed. Reference check: 58 of 60 cells on the first attempt (misses: N = 1024, n = 4 damage). Claude created the repository with Richard's permission. The same facts were used at all sizes. See `DEVIATIONS.md`.

## Run time

Tests 70 s, main run 364 s, order test 16 s.
