# Stage 1 brief: does the best cluster size move with the wiring?

Date: 2026-12-15
Reader: Claude Code on the main Windows PC (Home-Richard)
Idea: Katiya. Sponsor: Richard. Predictions and design: Claude Main PC.

This brief uses the style of ASD-STE100 (Simplified Technical English). It has not been checked against the STE dictionary.

This brief replaces the Stage 1 section of Spec v1.1. If the two disagree, obey this brief.

---

## 1. Purpose

Kat's idea: a network has a range of cluster sizes that are safe to edit.

- If a cluster is too small, the edit leaks out. This limit is the **floor**.
- If a cluster is too large, the edit causes too much damage. This limit is the **ceiling**.

The wiring number `p` sets how much wiring goes to distant units. The theory says that the floor and the ceiling both move up when `p` increases. It also says how far they move.

This test measures how far they move. It does not prove the exact formula. At these network sizes, other smooth curves look almost the same.

Do not build the learned writer, AlphaEdit, LoRA or replay. Do not use a GPU.

## 2. Safety rules

1. Work only in the project folder.
2. Make a Python virtual environment in the project folder. Install packages only there.
3. Do not write, move or delete files outside the project folder.
4. Do not change system settings.
5. The repository is public. Do not commit passwords, tokens, host names, IP addresses, personal paths or client data.
6. If a step needs more access than this, stop and ask Richard.

## 3. Setup

1. Use the repository `SoulFireMage/bcr-duet-memory`. If it does not exist, ask Richard before you create it.
2. Commit this file as `theory/STAGE1_BRIEF.md` **before** you write code. This commit proves that the predictions came first.
3. Do not change this file after that commit. Record all deviations in `DEVIATIONS.md`.
4. Install `numpy`, `matplotlib` and `pytest` only.
5. Write one main script, `stage1.py`, and one test file, `test_stage1.py`.
6. Set the BLAS thread count to 1 before you import `numpy`.
7. Use `multiprocessing` with 10 workers. Put the start code below `if __name__ == "__main__":`.

## 4. Definitions

### 4.1 Network

The network has `N` units. Number them from 0. `N` is a power of 2.

The network has blocks inside blocks: 2, 4, 8, up to `N` units. No block size is special.

For units `i` and `j`, the smallest block that contains both has size `m`:

    m = 2 ** (floor(log2(i XOR j)) + 1)

The share of wiring strength at block size `m` is:

    s(m) = m**(p-1) / sum(k**(p-1) for k in 2, 4, 8, ..., N)

Make each weight from a normal distribution:

    W[i, j] ~ Normal(mean = 0, variance = s(m) / (m/2))
    W[i, i] = 0

Row `i` is the unit that receives. Column `j` is the unit that sends.

### 4.2 Operation

    H = 0
    repeat 8 times:  H = tanh(W @ H + x)
    output = H

### 4.3 Fact

1. Select one aligned block of 4 units at random. This is the **home block**.
2. Set the input `x` on those 4 units to `1.5 * Normal(0, 1)`. Set all other inputs to 0.
3. Record the output of the unedited network on the home block.
4. Add +0.5 or -0.5 at random to each of the 4 values. Limit the result to the range -0.9 to 0.9. This is the target.
5. Relative error = `sum((output - target)**2) / sum(target**2)`, on the home block.
6. If the relative error before the edit is less than 0.1, discard the fact and make a new one.

Step 6 is important. Without it, some facts need no edit, and the leak becomes 0/0.

### 4.4 Cluster

- **Smart cluster:** the aligned block of `n` units that contains the home block.
- **Random cluster:** the home block, plus `n - 4` other units selected at random. Select new units for each fact.

### 4.5 Edit

The edit adds one rank-1 change to the weights:

    W_new = W + outer(u, v)

`u` and `v` are zero outside the cluster.

1. Start with `u = 0`.
2. Start with `v` = the mean activity of the cluster units across the 8 steps, scaled to length 1.
3. Train `u` and `v` with Adam: rate 0.03, betas 0.9 and 0.99, epsilon 1e-8.
4. Calculate the gradient through all 8 steps.
5. Stop when the relative error is less than 0.02. This is a successful edit.
6. If 300 steps are not enough, record a failed edit.

Each edit starts from the unedited network, except in section 8.

### 4.6 Measurements

Use only successful edits for leak and damage.

- **Leak:** use the input of the edited fact. Leak = squared output change outside the cluster / squared output change everywhere.
- **Damage:** make 64 other inputs with the method of 4.3 steps 1 and 2. Damage = squared output change across all 64 / squared output of the unedited network across all 64.

Use the same 64 inputs for all cluster sizes in one network.

## 5. Tests before the main run

Write these tests. All must pass.

1. **Gradient:** compare the gradient with finite differences. The relative difference must be less than 1e-4.
2. **Wiring:** for a block of size `n`, calculate the share of squared incoming weight from outside the block. The average across blocks and 5 networks must agree with `lam(n)` in section 7. The maximum absolute difference is 0.03.
3. **Edit limits:** `u` and `v` must be exactly zero outside the cluster.
4. **Repeatability:** the same seed must give the same result.
5. **Reference numbers:** do section 6.

## 6. Reference numbers

Claude Main PC ran a separate pilot at `p = 0.5` only. No other `p` value has been run.

Run `p = 0.5` with 10 networks and 24 facts for each network. Calculate the median across facts, then the median across networks.

**N = 512**

| n | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| Smart leak | 0.652 | 0.559 | 0.453 | 0.318 | 0.217 | 0.119 | 0.046 |
| Random leak | 0.652 | 0.742 | 0.746 | 0.716 | 0.651 | 0.553 | 0.366 |
| Smart damage | 0.0044 | 0.0077 | 0.0127 | 0.0262 | 0.0433 | 0.0835 | 0.1689 |
| Random damage | 0.0044 | 0.0093 | 0.0169 | 0.0307 | 0.0431 | 0.0633 | 0.1235 |

**N = 1024**

| n | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| Smart leak | 0.647 | 0.560 | 0.462 | 0.357 | 0.240 | 0.150 | 0.078 | 0.030 |
| Random leak | 0.647 | 0.757 | 0.760 | 0.748 | 0.721 | 0.664 | 0.566 | 0.350 |
| Smart damage | 0.0018 | 0.0034 | 0.0059 | 0.0141 | 0.0216 | 0.0386 | 0.0657 | 0.1956 |
| Random damage | 0.0018 | 0.0049 | 0.0100 | 0.0143 | 0.0208 | 0.0292 | 0.0620 | 0.1895 |

Accept your code if at least 90% of the cells meet these limits:

- Leak: within 0.05 of the reference.
- Damage: within a factor of 1.6 of the reference.

If your code fails, find the cause. Do not change the limits. Do not run another `p` value. After 3 failed attempts, stop and report to Richard. The pilot can also be wrong.

## 7. Main run

### 7.1 Settings

| Item | Value |
|---|---|
| `p` | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 |
| `N` | 1024 (primary), 512 (repeat) |
| `n` | 4, 8, 16, ... up to `N/2` |
| Cluster type | smart, random |
| Networks | 10 for each `p` and `N` (seeds 1000 to 1009) |
| Facts | 24 for each network and cluster size |

Use the same facts for smart and random clusters.

### 7.2 Floor and ceiling

Do this for each network. Use the median leak and median damage across facts.

- **Floor:** the size where leak decreases to **0.30**.
- **Ceiling:** the size where damage increases to **0.03**.

Use the first crossing. Interpolate in a straight line between log(size) and log(measurement).

If there is no crossing, record `below range` or `above range`. Do not make up a value. If fewer than 75% of edits succeed at one size, do not use that size for that network.

### 7.3 Predicted sizes

The pure `1/(1-p)` law is for an infinite network. These networks are small, so use this exact form:

    lam(n) = (n**(p-1) - N**(p-1)) / (1 - N**(p-1))

The theory says that each limit stays at a constant value of `lam`. The pilot at `p = 0.5` gives that value. The predictions are then fixed:

| N | Limit | p=0.3 | p=0.4 | p=0.5 (pilot) | p=0.6 | p=0.7 | p=0.8 |
|---|---|---|---|---|---|---|---|
| 1024 | Floor | 18 | 27 | 44 | 74 | 128 | 212 |
| 1024 | Ceiling | 35 | 55 | 92 | 154 | 249 | 369 |
| 512 | Floor | 16 | 24 | 35 | 55 | 85 | 127 |
| 512 | Ceiling | 18 | 25 | 38 | 59 | 91 | 135 |

### 7.4 Tracking slope

1. Put log(predicted size) on the x axis. Put log(measured size) on the y axis.
2. Fit a straight line to all networks and all `p` values.
3. The gradient of the line is the **tracking slope**.
4. Calculate a 95% interval. Resample networks within each `p`, 10,000 times.
5. Do this separately for the floor and the ceiling, for each `N` and each cluster type.

A slope of 1 means that the limit moves as the theory says. A slope of 0 means that the limit does not move.

## 8. Order test (report only)

This test has no pass or fail result.

Use `N = 512`, `p = 0.5` and `0.8`, `n = 16` and `64`, 10 networks, and 12 pairs of facts for each condition.

1. Make facts A and B. Set both targets from the unedited network.
2. Apply A, then B. Calculate edit B from the network that already contains A.
3. Start again. Apply B, then A.
4. Compare the outputs on the 64 other inputs and on the inputs of A and B.

Order difference:

    2 * sum((out_AB - out_BA)**2) / (sum((out_AB - out_0)**2) + sum((out_BA - out_0)**2))

Use two types of pair. Report them separately. **Do not average them.**

- **Near:** home blocks that are next to each other in the same block of 8.
- **Far:** home blocks that are `N/2` units apart.

Reason: a small pilot (4 networks, `p = 0.5`) gave opposite results for the two types.

| n | Pair | Smart | Random |
|---|---|---|---|
| 16 | Near | 0.545 | 0.229 |
| 16 | Far | 0.000 | 0.058 |
| 64 | Near | 0.685 | 0.386 |
| 64 | Far | 0.000 | 0.169 |

The 20% gate in Spec v1.1 can pass or fail because of the mix of pairs alone. That gate needs a new design before Stage 2.

## 9. Predictions

Claude Main PC wrote these predictions before any run at other `p` values.

| Prediction | Confidence |
|---|---|
| The smart floor tracks (section 10) | 75% |
| The smart ceiling tracks | 20% |
| Both track, so the theory is supported here | 15% |
| In far pairs, smart clusters have a smaller order difference than random clusters | 90% |
| In near pairs, smart clusters have a larger order difference than random clusters | 75% |

Reasons:

- The wiring almost builds the floor into the network. If the floor tracks, that is mainly a check of the method.
- **The ceiling is the real test.** In the pilot, smart and random clusters had almost the same damage. This suggests ordinary interference, not a limit set by the wiring.

## 10. Verdict

Give each limit one result. Use `N = 1024` and smart clusters.

| Result | Condition |
|---|---|
| TRACKS | The full 95% interval is between 0.5 and 1.5 |
| DOES NOT TRACK | The full interval is below 0.5 |
| UNCLEAR | All other cases |

If more than 2 of the 10 networks have no crossing at one `p`, do not use that `p` in the fit. Report the direction. If fewer than 4 `p` values remain, the result is UNCLEAR.

Then give one overall verdict:

- **SUPPORTED:** both limits TRACK, and both `N = 512` slopes are above 0.5.
- **REJECTED IN THIS TEST NETWORK:** one or both limits DO NOT TRACK.
- **UNCLEAR:** all other cases.

If random clusters have the same ceiling slope as smart clusters, say so. The ceiling then does not depend on the smart clusters.

Do not change the thresholds, the settings or these rules after you see a result.

## 11. Output

1. `results.jsonl`: one line for each network, `p`, `N`, size and cluster type. Include the seed, git commit, success rate, median leak and median damage.
2. `figures/limits.png`: measured and predicted floor and ceiling against `p`.
3. `REPORT.md`: 300 words maximum. Put the verdict first. Then give the slopes with their intervals, the order test table, all deviations and the run time.
4. One OpenMemory note with the verdict. Tag it `bcr-dm`, `stage1-result` and `for-claude-main-pc`. Use 100 words maximum.

When all tests pass and the run is complete, merge to `main`.

A REJECTED result is a good result. Report it plainly.

## 12. Limits

| Item | Limit |
|---|---|
| Run time | About 10 to 30 minutes is expected with 10 workers. If it exceeds 2 hours, stop and report. |
| Cost | £0. CPU only. |
| Tokens | About 150,000 to 400,000 in total. This is an estimate, not a measurement. |
| Sessions | One. Do not start other agents. Do not start a debate. |

Write log data to a file. Print only a short summary to the screen. This saves tokens.

When the report is complete, stop. Do not start Stage 2.
