# Head-to-head

Decides whether the dense policy is truly better than `threshold`, and whether mixing it with the linear policy improves it. The user asked for quality first and performance after (`plan.md` O11), so this protocol scores decision quality and reports cost without charging it. It is fixed before any data it reads exists. A change after data is an override, stated with the raw figures first.

## What this round adds

`research/battery.md` named no consistent winner. Its data has been read, so it cannot confirm its own result. This round therefore judges on sessions and populations no policy has touched.

## Arms

All fit on the natural log of cost, because F9 showed `log1p` is not scale-free: a change of unit only shifts a log target, which the fit's normalization removes. Each trains for 2000 epochs at rate 0.1. A pilot on the development surface outside the battery read regret at 18 rows of 4.60, 3.53, and 3.35 at 1000, 2000, and 4000 epochs, and at 54 rows of 0.25, 0.23, and 0.21; 2000 is the fewest with a gain over the tie band at the small row counts the real populations use.

| Arm | Definition |
| --- | --- |
| `threshold` | the control: `fitCostRule`, unchanged |
| `dense*` | `hidden: 8` |
| `linear*` | `hidden: 0` |
| `blend` | the mean of the `linear*` and `dense*` estimates |
| `residual` | `linear*`, plus an 8-unit dense fit on what `linear*` leaves unexplained |
| `dense*distance` | `dense*`, falling back to `threshold` on a case farther from its training rows than any training row is from the rest |
| `dense*disagree` | `dense*`, falling back to `threshold` where `linear*` and `dense*` disagree |

`dense+`, the round 1 arm with 1000 epochs on `log1p`, runs as a reference only.

## A prediction, written before data

The two fallback arms will probably lose. In `research/battery.md`, past the training range, `threshold` reads 227.0 on `sorting`, 227.2 on `power`, and 47.6 on `xor`, against 3.5, 1.0, and 5.0 for `dense+`. A fallback to `threshold` trades those cases away. They run because the user approved the refusal and because they cost little, and because what the signals flag is informative whether or not the fallback helps. Round 1's data also shaped the mix candidates: `linear+` and `dense+` fail in different places, reading 2.6 and 90.8 on `membership` past range and 243.2 and 3.5 on `sorting` past range.

## Part A: the round 1 battery

These arms run on round 1's exact splits, seeds, and noise. They join round 1's recorded arms in its tables, and the rule committed in `designs/policies.md` applies. Part A reports; it does not decide the head-to-head.

Controls, each voiding the run until explained:

- `threshold` reproduces its round 1 regret on every run, within 1e-9, which proves the splits match.
- `dense+` reproduces its round 1 regret on every real run, within 1e-9.
- `dense*` fitted in milliseconds and in microseconds chooses the same on every real test cell.

## Part B: the fresh confirmation

Only this part rules. Three process sessions are measured after this protocol is committed, apart in time. Each population runs 3 row counts, 2 splits, and 15 seeds, so each fitting session carries equal weight.

| Population | Option A | Option B | Status |
| --- | --- | --- | --- |
| `membership`, `sorting`, `cloning` | as in `designs/policies.md` | | fresh sessions |
| `topk` | sort everything, then slice | keep a bounded sorted window | fresh: a scout at `k` up to 192 read no crossover, so `k` widened to 64 per factor before this commit; only the scout's win counts were read |
| `counting` | sort by comparison | count within the known range | fresh |

A population is decision-bearing when its better fixed option's mean accuracy across its runs falls below 99, so one noisy cell cannot reclassify it. A tie band is the larger of 1 and that cell's A/A regret, from the arm `repeat`. The `extrapolate` split offers 38 training cells, so its 40-row runs train on all 38.

Each record carries its settings, and the analysis refuses anything but 450 unique runs on 2000 and 1000 epochs, sessions 4, 5, and 6, and 15 seeds.

## Rulings

All are written before data, and all compare an arm against `threshold` on decision-bearing populations, as `threshold` minus the arm, paired by run. A confidence interval is a 95 percent stratified bootstrap with 10,000 resamples, across population, split, and row count.

A difference **clears** only when all three of these hold, so no single population or session can carry a verdict:

- Its lower bound is above 0.
- Its lower bound stays above 0 with the population that contributes the largest mean difference left out.
- Its mean difference is above 0 in each of the three fitting sessions.

An arm is **truly better** only when all of these hold:

1. Its regret difference clears within the training range.
2. Its regret difference clears past the training range.
3. Its accuracy difference clears on each split.
4. On no population and split does its mean regret exceed `threshold`'s by more than the band.
5. On populations with no decision, its mean regret stays within the band of `threshold`'s.

An arm is **better within range** when 1, 3 within range, 4 within range, and 5 hold. Otherwise the ruling for it is **not shown**.

To keep the choice among arms from being a selection on one held-out set:

- Only `truly better` or `better within range` arms qualify, read once.
- The simplest qualifying arm leads, in the order `linear*`, `dense*`, `blend`, `residual`, `dense*distance`, `dense*disagree`.
- A more complex arm replaces it only when its own paired regret difference against the leader clears on each split its verdict claims, with the leader's verdict at least matched.

Two controls test the verdict logic itself. `threshold` against itself must read not shown. `repeat`, which reads each test cell's measured cost in the fitting session, is a reachable upper reference: if it cannot pass, the bar is unreachable on this design, and the report says so.

## Reports

Each reported beside the verdicts:

- Regret, absolute regret with its denominator, accuracy, and the worst single run, per arm.
- For each refusal signal: how often it flags a case, and the accuracy of `dense*` on the cases it flags against the cases it keeps. This reads whether the model knows when it does not know, which the Jev shape needs.
- Warm decision cost and fit time, as inputs to the performance pass that follows quality. Cost is not charged in any ruling.

## Limits

- The bootstrap treats runs in a stratum as exchangeable, yet they share one grid and three sessions, and an `extrapolate` stratum shares one test set, so its interval is narrower than the truth. The session-sign and leave-one-out conditions guard against that in part. A verdict is a reading on this host, not a guarantee.
- "Within the training range" names the `interpolate` split, which draws test cells at random from the grid, so some sit outside the training rows' hull.
- `dense*distance` measures distance in the training rows' standardized `log1p` inputs.
- The ruling covers these five populations. It claims no calibrated probability, language understanding, or production gain, and no arm emits a distribution.
- Round 1's data informed the arms and the prediction. Only part B's sessions and the `topk` and `counting` populations are unread.

## Budget

One process at a time, on this order: session 4; part A real, about 9 minutes; session 5; part A synthetic, about 44 minutes; session 6; part B, about 35 minutes. Time is not a constraint here, so any cut is recorded with its reason. Every result is read once, after all of these end.

## Pre-launch review

One independent review tested this protocol and its instrument before any fresh session was measured. It confirmed no test cost reaches a fit, that the arms and the log target are as stated, that the analysis applies the rulings, and that the new populations are fair. Its findings shaped the `clears` rule above, the settings check, and the decision-bearing wording. Reviewer and writer share a vendor, so that agreement shows less.
