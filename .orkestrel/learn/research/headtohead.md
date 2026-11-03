# Head-to-head result

The result of the protocol in `designs/headtohead.md`, read once on 2026-11-03 with the rulings committed at `2f598bf`. Regret is percent of the cheaper option's cost. "Within" names the `interpolate` split and "past" names the `extrapolate` split. `research/headtohead/` holds the harness, the raw runs, and both analysis outputs.

All 450 fresh runs are present on the committed settings: 2000 and 1000 epochs, sessions 4, 5, and 6, and 15 seeds. Session CPU load read 9, 2, and 4 percent at each start (`research/headtohead/loads.txt`). Round 1's 378 runs reproduce with 0 difference for `threshold` on all of them and for `dense+` on the 90 real ones, and `dense*` chooses identically in milliseconds and microseconds on all 2910 real test cells. The two logic controls behaved: `threshold` against itself reads not shown, and `repeat` reads truly better, so the bar is reachable.

## Ruling against `threshold`

Differences are `threshold` minus the arm for regret and the arm minus `threshold` for accuracy, on the four decision-bearing populations: `membership`, `sorting`, `topk`, and `counting`. `cloning` has no decision, and every arm ties on it.

| Arm | Verdict | Regret, within | Regret, past | Accuracy, within | Accuracy, past |
| --- | --- | --- | --- | --- | --- |
| `linear*` | better within range | 9.03 [6.04, 12.17] | 28.14 [7.76, 53.65] | 8.05 [6.90, 9.27] | 1.45 [-1.11, 4.04] fails |
| `dense*` | **truly better** | 12.87 [10.11, 15.89] | 76.64 [55.68, 102.97] | 12.14 [11.01, 13.30] | 25.79 [23.12, 28.44] |
| `blend` | better within range | 12.40 [9.71, 15.36] | 68.55 [48.99, 93.90] | 11.29 [10.19, 12.46] | 16.00 [13.16, 18.74]; without `sorting` 1.37 [-0.37, 3.50] fails |
| `residual` | **truly better** | 12.93 [10.14, 16.00] | 71.97 [46.65, 100.20] | 12.29 [11.12, 13.54] | 26.79 [23.89, 29.62] |
| `dense*distance` | better within range | 11.99 [9.43, 14.81] | 10.41 [3.77, 19.62]; without `sorting` 4.79 [-2.29, 16.06] fails | 11.48 [10.38, 12.60] | 8.61 [7.03, 10.32] |
| `dense*disagree` | **truly better** | 11.55 [8.86, 14.47] | 33.70 [14.83, 58.02] | 10.24 [9.24, 11.29] | 4.10 [2.37, 6.03] |

`dense*`'s closest call is its past-range regret without `sorting`: 30.70 [3.13, 65.40]. It clears there, by a thin margin at the lower bound. `sorting` carries 214.5 of the 306.6 points of its past-range lead summed across populations, about 70 percent; `topk` carries 48.5 and `membership` 43.6.

Its tail is thinner than `threshold`'s and heavier than its mean suggests. Above regret 100 sit 4 of 225 past-range runs for `dense*`, 9 for `residual`, 34 for `linear*`, and 42 for `threshold`. Its worst run, 673.7, is `membership` past range at 12 rows and seed 15, where `threshold` and `linear*` both read 0.

## The committed lead-arm rule reads `blend`

The rule walks the qualifying arms from simplest and lets a more complex arm replace the leader only when its difference clears.

1. `linear*` leads.
2. `dense*` does not replace it. Its within-range difference is 3.84 [2.45, 5.36], and without `topk` it is -0.17 [-1.08, 0.61]; past range it is 48.50 [38.08, 57.36], and without `sorting` it is 8.90 [-2.52, 16.68].
3. `blend` replaces it on its claimed split: 3.37 [2.37, 4.47], and without `topk` 0.46 [0.01, 0.92].
4. `residual`, `dense*distance`, and `dense*disagree` do not replace `blend`.

So the letter of the rule names `blend`, whose verdict is only better within range. That chain never compares `blend` with `dense*`, and neither does anything else in the committed rulings, so the following reading is post hoc: it was chosen after the data and carries no ruling.

## Post-hoc comparisons with `dense*`

Regret columns are `dense*` minus the arm, and accuracy columns are the arm minus `dense*`, so a positive figure means the arm is better. `dense*distance` was not compared directly.

| Arm | Regret, within | Regret, past | Accuracy, within | Accuracy, past |
| --- | --- | --- | --- | --- |
| `residual` | 0.06 [-0.41, 0.49] | -4.67 [-13.78, 2.67] | 0.15 [-0.30, 0.61] | 1.00 [-1.07, 3.01] |
| `blend` | -0.47 [-1.55, 0.35] | -8.09 [-14.71, 0.97] | -0.85 [-1.37, -0.34] | -9.79 [-11.45, -8.12] |
| `dense*disagree` | -1.32 [-2.47, -0.31] | -42.95 [-52.17, -32.58] | -1.90 [-2.50, -1.32] | -21.69 [-23.97, -19.40] |

No mix improves on `dense*`. `residual` ties it overall by trading populations: past range it is better on `topk` by 22.4 points, and worse on `sorting` by 28.4 and on `membership` by 12.7. Leaving `topk` out, `dense*` is better than `residual` past range, -13.70 [-25.23, -4.21]. `blend` is less accurate, while its regret deficit does not exclude 0. `dense*disagree` is worse on all four comparisons.

`dense*` beats `linear*` on the same reading, but not everywhere. Within range it wins only on `topk`, by 15.9, and ties elsewhere. Past range it wins on `sorting` by 167.3 and on `topk` by 50.0, and loses on `membership` by 23.3. Choosing `dense*` over `linear*` is therefore a bet that the real decisions resemble `sorting` and `topk`.

## Fresh populations

Mean regret, then mean accuracy.

| Population | `threshold` | `linear*` | `dense*` | `blend` | `residual` | Best fixed | Band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `membership` within | 7.9, 81 | 4.7, 86 | 5.1, 88 | 3.5, 89 | 5.7, 87 | 5.9 | 2.8 |
| `membership` past | 69.2, 96 | 2.3, 99 | 25.6, 97 | 4.8, 98 | 38.3, 96 | 0.0 | 1.0 |
| `sorting` within | 2.8, 85 | 0.3, 96 | 0.4, 97 | 0.2, 98 | 0.3, 98 | 3.7 | 1.0 |
| `sorting` past | 219.0, 20 | 171.8, 24 | 4.5, 90 | 16.8, 80 | 32.9, 80 | 0.3 | 1.0 |
| `topk` within | 25.6, 82 | 17.0, 83 | 1.1, 98 | 4.9, 93 | 0.6, 97 | 72.2 | 1.0 |
| `topk` past | 78.3, 41 | 79.7, 39 | 29.8, 72 | 70.6, 42 | 7.4, 87 | 52.1 | 1.0 |
| `counting` within | 22.4, 82 | 0.6, 96 | 0.7, 95 | 0.5, 96 | 0.4, 97 | 6.2 | 1.0 |
| `counting` past | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0 | 1.0 |
| `cloning` both | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0, 100 | 0.0 | 1.0 |

Across the decision-bearing populations:

| Arm | Mean regret, within | Mean regret, past | Accuracy, within | Accuracy, past | Median run regret | Worst run |
| --- | --- | --- | --- | --- | --- | --- |
| `threshold` | 14.69 | 91.62 | 82.4 | 64.0 | 7.29 | 1557 |
| `linear*` | 5.65 | 63.47 | 90.5 | 65.5 | 1.02 | 247 |
| `dense*` | 1.81 | 14.98 | 94.6 | 89.8 | 0.21 | 674 |
| `blend` | 2.29 | 23.07 | 93.7 | 80.0 | 0.36 | 247 |
| `residual` | 1.76 | 19.65 | 94.7 | 90.8 | 0.21 | 1228 |
| `dense*disagree` | 3.14 | 57.92 | 92.7 | 68.1 | 0.72 | 247 |

## Whether the model knows when it does not know

The prediction written before data held: falling back to `threshold` loses, because `threshold` is less accurate than `dense*` on every set of flagged cases.

| Signal | Split | Cases flagged | `dense*` accuracy, kept | `dense*` accuracy, flagged | `threshold` accuracy, flagged |
| --- | --- | --- | --- | --- | --- |
| Distance | within | 4.1 percent | 94.6 | 87.6 | 70.2 |
| Distance | past | 61.6 percent | 92.2 | 88.4 | 60.5 |
| Disagreement | within | 8.5 percent | 96.2 | 73.8 | 50.8 |
| Disagreement | past | 30.9 percent | 90.0 | 89.4 | 19.2 |

Pooled, disagreement carries information within range and none past it. The following post-hoc table shows the pooled figure hides a split, in `dense*` accuracy, kept then flagged.

| Population | Within | Past |
| --- | --- | --- |
| `membership` | 91.3, 55.3 | 99.6, 12.1 |
| `sorting` | 98.7, 68.2 | 81.8, 92.5 |
| `topk` | 97.9, 94.9 | 59.6, 88.8 |
| `counting` | 97.0, 32.7 | 100.0, none flagged |

- Within range, disagreement flags less accurate decisions on all four populations, weakly on `topk`.
- Past range it reverses. It flags `dense*`'s failures on `membership`, where the three worst `membership` runs read 0 accuracy on their flagged cases, and it flags `dense*`'s successes on `sorting` and `topk`, where `linear*` is the one that is wrong.
- Disagreement therefore says the two models see the case differently. It does not say which one is right, so it can inform a refusal but cannot choose a winner. Distance carries weaker information within range and none consistent past it.

## Whether the choice matters

Reported, not ruled. `topk` is the one fresh population with a large value of choice: the better fixed option leaves 72.2 and 52.1, and `dense*` leaves 1.1 and 29.8. Within range on a 255 µs job, `dense*` saves about 62 µs per decision against `threshold` and about 181 µs against the better fixed option, at a warm cost of 8.2 µs. On `sorting` and `counting` within range, the value of choice is 3.7 and 6.2, and on `counting` the job itself averages 7.7 µs, below `dense*`'s cost. On `membership` within range the value of choice is 5.9, `dense*` leaves 5.1, and its cost is about 12 percent of a 66.6 µs job.

Warm decision cost in µs: `threshold` 0.2, `linear*` 6.0, `dense*` 8.2, `residual` 14.0, `blend` 14.3. Fit time in ms at 12, 24, and 40 rows: `linear*` 662, 999, and 1400; `dense*` 1262, 1729, and 2281; `residual` 1924, 2733, and 3701.

## Round 1's battery with the new arms

Part A reports and does not decide. The consistent-winner rule committed in `designs/policies.md` still names no winner: no arm stays within the band on every real cell.

| Arm | Real cells outside the band, of 18 | Within the band, of 114 | Mean regret |
| --- | --- | --- | --- |
| `dense*disagree` | 3 | 72 | 16.11 |
| `dense*` | 4 | 82 | 9.89 |
| `linear*` | 4 | 72 | 16.34 |
| `dense+` | 6 | 80 | 9.71 |
| `blend` | 6 | 73 | 9.43 |
| `residual` | 6 | 70 | 7.25 |

## Limits

- The bootstrap's interval is narrower than the truth, because runs share one grid and three sessions.
- The ruling covers these five populations on one host. `topk` and `counting` are new, and the Orchestrator chose all five, so this is no estimate of how often such decisions occur.
- `dense*` differs from `dense+` in target and in epochs, so this round does not attribute its gain between them.
- No arm emits a distribution, so nothing here measures calibration or the Jev shape.
