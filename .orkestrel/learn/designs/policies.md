# Policy battery

Pushes the five decision policies on populations where the options trade places, and rules on which one to choose. This protocol is fixed before any battery result exists. A change after data is an override, and the record states it with the raw figures first.

## Question

Which of `inline`, `threshold`, `formula`, `linear`, and `dense` chooses best, where does each win, and does the difference matter?

## Why this population

The execution-cost population has no decision: inline is cheapest on every recorded workload (`plan.md` F2), and the user deferred the worker route (`plan.md` O9). Each population here has two legal options that return equal results, named A and B. `inline` means "always choose A", the default option.

## Arms

Each arm calls the production helpers in `app/core` and `src/core`. A population's first input maps to `count` and its second to `factors`, within their bounds of 512 and 48, and A and B map to `inline` and `worker`, so these are the shipped policies and not reimplementations.

| Arm | Definition |
| --- | --- |
| `inline` | always A |
| `threshold` | `fitCostRule` |
| `formula` | `fitCostLine` for each option, `predictCostFormula` |
| `linear` | `hidden: 0`, `COST_EPOCHS`, `COST_TRAINING`, `predictCosts`: the policy as shipped |
| `dense` | `hidden: 8`, `COST_EPOCHS`, `COST_TRAINING`, `predictCosts`: the policy as shipped |
| `linear+` | `linear` given a longer fit, with settings a pilot picks on a development population outside the battery |
| `dense+` | `dense` given a longer fit, with the same settings |
| `selected` | an added arm outside the five: holds out a third of the training rows, scores `inline`, `threshold`, `formula`, `linear+`, and `dense+` on them, and takes the simplest within the tie band of the best, then uses that family's fit on all training rows |

## Controls

An instrument counts only after it has failed. Each control must behave as stated, or the run is void until the cause is found.

| Control | Must show |
| --- | --- |
| `oracle` | regret 0 and accuracy 100 on every cell |
| `worst`, which always takes the costlier option | regret above every real arm on every population with a decision |
| `shuffled`, `dense+` fitted with costs permuted across rows | no accuracy advantage over the better fixed option beyond the tie band, on the noiseless runs of every population |
| `constant`, noiseless, 108 rows | every fitted arm chooses A on all test cells |
| `affine`, noiseless, 108 rows | `formula` regret within the tie band of 0 |
| `xor`, noiseless, 108 rows | `linear+` regret above `dense+`, because its additive log features cannot express the interaction |

## Populations

Real populations decide the ruling. Synthetic populations explain it and carry no claim about how often a shape occurs.

Real, measured in three separate process sessions with no added delay, results compared for equality on every cell:

| Name | Option A | Option B | Inputs |
| --- | --- | --- | --- |
| `membership` | scan an array with `includes` per lookup | build a `Set`, then `has` per lookup | list size, lookup count |
| `sorting` | insertion sort | `toSorted` | list size, percent of positions displaced |
| `cloning` | `cloneJSONValue` from `@orkestrel/contract` | `structuredClone` | record count, string length |

A real population with no crossover stays in the battery as a no-decision row. Each real run fits on one session's medians and scores on the other two sessions' medians.

Synthetic, with known expected costs. `s` is the product of the inputs, `u` and `v` are their normalized logs, and `w` is the normalized log of `s`:

| Name | Home of | A | B |
| --- | --- | --- | --- |
| `constant` | `inline` | `1 + 0.002s` | `3 + 0.004s` |
| `reversed` | `threshold`, as a fixed choice of B | `3 + 0.004s` | `1 + 0.002s` |
| `affine` | `formula` | `1 + 0.01s` | `20 + 0.002s` |
| `power` | `linear` | `0.02 s^1.3` | `1.5 s^0.6` |
| `factors` | `linear` | `1 + 0.6b + 0.001a` | `8 + 0.1b + 0.001a` |
| `band` | `dense` | `2 + 30w` | A times `1.6 - 1.2 exp(-((w - 0.55) / 0.15)^2)` |
| `xor` | `dense` | `10 exp(3p)`, `p = (u - 0.5)(v - 0.5)` | `10 exp(-3p)` |
| `faint` | `inline`, against chasing noise | `5 + 0.002s` | `5.2 + 0.00204s` |

## Dimensions

| Dimension | Values |
| --- | --- |
| Seeds | 5 per cell |
| Training rows, synthetic | 18, 54, 108 of a 216-cell grid |
| Training rows, real | 12, 24, 40 of a 64-cell grid |
| Training noise, synthetic | none, and log-normal with sigma 0.25; test costs stay noiseless |
| Split | `interpolate`, every unused cell; `extrapolate`, training from the smallest 60 percent by `s` and testing on the largest 40 percent |

## Metrics

A cell is one combination of population, noise, row count, and split, averaged over its seeds.

- **Regret percent.** Mean of chosen cost minus the cheaper option's cost, over the mean cheaper cost, times 100. This is the primary metric.
- **Accuracy.** Share of test decisions that took the cheaper option, each decision weighted equally.
- **Value of choice.** The regret percent of the better fixed option, which is the most any policy can save.
- **Warm overhead.** Median time for one decision with a reused predictor. Real populations also report regret with it charged.

## Rulings

Written before data.

- **Tie band.** Two arms tie in a cell when their regret percent differs by less than 1.
- **Cell winner.** The simplest arm within the tie band of the lowest regret, in the order `inline`, `threshold`, `formula`, `linear`, `dense`.
- **Consistent winner.** An arm wins consistently only when, on every real population at every row count, its mean regret percent stays within the tie band of the best arm, and it holds the most cell wins across the whole battery. Otherwise the ruling is no consistent winner, and the result is a map of where each arm wins.
- **Matters.** A choice matters on a real population when its value of choice is at least 5 percent and the best arm's regret stays below that value with warm overhead charged.
- **Shipped and pushed.** `linear+` and `dense+` take the place of `linear` and `dense` in the ruling when they beat them. Both are reported, because a gain from a longer fit is a finding about training.
- **Scope of the ruling.** It covers these populations on this host. It claims no calibrated probability, language understanding, or production gain.

## Budget

One process at a time, with a 30-minute cap on the battery. When the pilot's measured fit time puts the battery past that cap, cut seeds first, and record the cut.

## Settings fixed before battery data

- **Longer fit.** 1000 epochs at rate 0.1, for `linear+` and `dense+`. The pilot ran on a development surface outside the battery, at 54 rows with noise sigma 0.25, over 3 seeds. Mean regret percent there, `linear` then `dense`: 68.51 and 7.50 at the shipped 160 epochs and rate 0.03; 0.11 and 0.35 at the chosen setting. Every setting at 1000 epochs or more reads 0.70 or below, except rate 0.3 at 4000 epochs, where `dense` reads 1.89. Rate 0.3 degrades `dense` with length, so the choice stays at rate 0.1, at the fewest epochs that reach the `linear` floor of 0.11.
- **Seeds, recorded cut.** Measured fit cost puts 5 seeds on the synthetic populations at about 48 minutes, so they run 3 seeds, at about 29 minutes. The real populations decide the ruling, are cheaper, and keep 5 seeds, at about 10 minutes, as a separate run.
- **Amendment, made before any battery result was read.** The `@orkestrel/agent` campaign's consultation (`research/conventions.md`) showed a fixed band can misread noise as a difference. On real cells, the tie band is the larger of 1 and that cell's A/A regret: the regret of the arm `repeat`, which takes the cheaper option as measured in the fitting session and is scored on the other two. Synthetic cells keep the band of 1, because their test costs are noiseless. Every table reports the base rate of A, the `inline` row, and, on real cells, absolute regret with its denominator. Scores on the other two sessions are one point observation per fitting session, and the ruling says so.
- **Real cost unit.** Real costs enter the fits in microseconds. The regressors train on `log1p` of the cost, which flattens sub-millisecond values to near zero, so milliseconds would handicap them by unit alone. The other arms do not depend on scale. The real populations also run once in milliseconds, as a sensitivity reading that takes no part in the ruling.
