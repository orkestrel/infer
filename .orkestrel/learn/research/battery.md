# Policy battery result

The result of the protocol in `designs/policies.md`, read once on 2026-11-03 with the rules committed at `ac0d5ec`. One independent review tested the harness and this reading. Its limit: reviewer and writer share a vendor, so their agreement shows less.

`research/battery/` holds the harness, the raw runs, and the analysis output. Regret is percent of the cheaper option's cost, the real rows are in microseconds, and an arm's `+` names the longer fit of 1000 epochs at rate 0.1.

## Ruling

**No consistent winner.** No arm stays within the band on every real cell.

| Arm | Real cells outside the band, of 18 | Cell wins, of 114 | Within the band, of 114 | Mean regret | Mean accuracy |
| --- | --- | --- | --- | --- | --- |
| `inline` | 18 | 30 | 30 | 198.41 | 50.5 |
| `threshold` | 6 | 35 | 55 | 33.27 | 74.1 |
| `formula` | 6 | 9 | 59 | 36.69 | 72.6 |
| `linear` | 9 | 0 | 44 | 59.60 | 66.5 |
| `linear+` | 5 | 13 | 65 | 19.96 | 77.3 |
| `dense` | 8 | 1 | 32 | 25.97 | 75.0 |
| `dense+` | 3 | 26 | 89 | 9.71 | 86.8 |
| `selected` | 7 | not scored | 71 | 43.04 | 80.2 |

- `dense+` leads on cells within the band, mean regret, and mean accuracy. `threshold` holds the most cell wins, because the winner rule awards a tie to the simplest arm, and every fitted arm ties on `cloning` and most of `reversed`. `dense` has the smaller worst gap on real cells, 213.0 against 228.9.
- `dense+` misses the band only on the three `membership` extrapolate cells: 228.9, 31.3, and 12.3. At 12 rows one seed of the five read 1110.9 and the others 0, 0, 7.8, and 26.0. It stays within the band on all nine real interpolate cells.
- On real cells that carry a decision, `dense+` is within the band on 9 of 12, because the six `cloning` cells give every fitted arm a free cell.

## Where each arm wins

Mean regret by population and split. "Value" is the better fixed option's regret: the most any policy can save. "Base A" is the share of test decisions where A is cheaper.

| Population | `inline` | `threshold` | `formula` | `linear` | `linear+` | `dense` | `dense+` | Value | Base A | Most wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `membership` interpolate | 1282.5 | 12.8 | 15.5 | 8.5 | 6.9 | 7.9 | 5.7 | 8.5 | 14 | `threshold` 3/3 |
| `membership` extrapolate | 1520.6 | 100.4 | 0.0 | 44.7 | 2.6 | 73.7 | 90.8 | 0.0 | 0 | `threshold` 2/3 |
| `sorting` interpolate | 212.7 | 2.2 | 1.5 | 113.9 | 1.2 | 21.8 | 0.6 | 3.8 | 63 | `threshold` 1/3 |
| `sorting` extrapolate | 243.2 | 227.0 | 227.1 | 243.2 | 243.2 | 102.5 | 3.5 | 0.3 | 12 | `dense+` 3/3 |
| `cloning` interpolate | 574.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | `threshold` 3/3 |
| `cloning` extrapolate | 561.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | `threshold` 3/3 |
| `constant` interpolate | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 0.0 | 0.0 | 100 | `inline` 6/6 |
| `constant` extrapolate | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100 | `inline` 6/6 |
| `reversed` interpolate | 124.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 1.4 | 0.0 | 0 | `threshold` 6/6 |
| `reversed` extrapolate | 111.5 | 0.0 | 3.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | `threshold` 6/6 |
| `affine` interpolate | 70.2 | 1.3 | 0.2 | 70.2 | 4.2 | 33.1 | 0.4 | 70.2 | 83 | `threshold` 5/6 |
| `affine` extrapolate | 80.4 | 80.4 | 9.4 | 80.4 | 80.4 | 80.4 | 72.3 | 26.4 | 60 | `formula` 6/6 |
| `power` interpolate | 465.2 | 0.4 | 0.2 | 62.3 | 0.3 | 12.9 | 0.1 | 8.3 | 60 | `threshold` 5/6 |
| `power` extrapolate | 511.2 | 227.2 | 403.1 | 511.2 | 43.7 | 139.5 | 1.0 | 0.0 | 0 | `dense+` 5/6 |
| `factors` interpolate | 51.9 | 26.0 | 33.3 | 14.0 | 0.1 | 6.8 | 1.0 | 36.7 | 59 | `linear+` 6/6 |
| `factors` extrapolate | 64.1 | 21.2 | 19.0 | 64.0 | 0.4 | 27.1 | 11.1 | 15.8 | 39 | `linear+` 6/6 |
| `band` interpolate | 18.0 | 11.3 | 15.3 | 21.4 | 22.1 | 18.8 | 3.3 | 18.0 | 61 | `dense+` 6/6 |
| `band` extrapolate | 5.4 | 36.5 | 36.5 | 36.5 | 36.5 | 36.5 | 35.7 | 5.4 | 75 | `inline` 6/6 |
| `xor` interpolate | 22.9 | 7.7 | 7.9 | 17.7 | 15.1 | 3.1 | 0.8 | 18.5 | 53 | `dense+` 5/6 |
| `xor` extrapolate | 47.6 | 47.6 | 45.3 | 48.6 | 48.5 | 27.8 | 5.0 | 8.3 | 26 | `dense+` 6/6 |
| `faint` interpolate | 0.0 | 0.6 | 0.7 | 0.8 | 0.4 | 1.4 | 1.1 | 0.0 | 100 | `inline` 6/6 |
| `faint` extrapolate | 0.0 | 0.8 | 0.9 | 0.3 | 0.5 | 1.6 | 0.9 | 0.0 | 100 | `inline` 6/6 |

## Whether the choice matters

- **On the real populations, per-case choice does not matter beyond the best fixed option.** The matters rule holds on none of the 18 real cells. Fifteen read a value of choice below 5, and the three `membership` interpolate cells at or above 5 lose it to overhead: the lowest arm reads 4.9, 5.0, and 7.3 uncharged, and the best charged reads 11.4, 14.1, and 14.0.
- **The fixed option itself matters by far more.** `inline` reads 192 to 1520 on the real cells, against a value of choice of at most 11. Fitting one fixed option captures almost all the value there.
- **The per-decision stakes are small.** `membership` interpolate saves about 5 to 7 µs on a 65 µs job, inside its A/A band of 7.8 to 11.6. `sorting` interpolate saves about 7 to 9 µs on a 215 µs job. Warm overhead, in µs: `threshold` 0.2, `formula` 0.2, `linear` 5.8, `dense` 8.2; rebuilt per decision, `linear` 89.5 and `dense` 220.5.
- **On the synthetic shapes with a large value of choice, the right arm saves most of it.** `affine` 70.2, `factors` 36.7, `xor` 18.5, and `band` 18.0 fall to 0.4, 0.1, 0.8, and 3.3. Those shapes carry no claim about how often they occur.

## Findings for the design round

- **Every arm fails hard outside its training range, and none can refuse.** `dense+` reads 72.3 on `affine` extrapolate and 35.7 on `band` extrapolate; `formula` reads 403.1 on `power` extrapolate; `threshold` and `linear+` read 227.0 and 243.2 on `sorting` extrapolate. `dense+` reads about 2.1 on real interpolate cells and about 31.3 on real extrapolate cells. No arm has a way to say a case is unlike its data.
- **`dense+`'s lead depends on the cost unit.** With real costs in milliseconds, mean regret reads `dense` 20.7, `formula` 40.5, `linear+` 41.4, `linear` 56.1, `dense+` 58.8, `threshold` 71.2, against 34.3, 40.7, 42.3, 68.4, 16.8, and 57.1 in microseconds. The regressors train on `log1p` of the cost, which is not scale-free. `CostStudy` feeds milliseconds. The protocol excludes this reading from the ruling, and any choice of `dense+` carries it.
- **The shipped fit settings lose most of the regressors' strength in microseconds.** `linear` and `dense` hold 0 and 1 cell wins, against 13 and 26 for the longer fit. The settings differ in rate as well as epochs, so the gain is not attributed between them.
- **Automatic selection does not rescue the choice.** `selected` reads 43.04, worse than `threshold`. Its holdout comes from the training region, so it cannot see an extrapolation failure.

## Limits

- Real populations are three algorithm pairs on one host. Only `cloning` involves an Orkestrel package, and it has no decision.
- Each score on the other two sessions is one point observation per fitting session. `seed % 3` weights the fitting sessions 2, 2, and 1. Session 1 read 31 percent CPU load at its start, and sessions 2 and 3 read 2 and 1.
- `membership` cost for A is not monotone in lookups, because of the query positions, so arm differences below about 8 points there are noise by the protocol's own band.
- No arm emits a distribution. Nothing here measures calibration or the Jev shape.

## Deviations

- **The `constant` control, as committed, says every fitted arm chooses A; the printed check omitted `linear` and `dense`.** Raw figures on noiseless `constant` at 108 rows, interpolate: `dense` regret 1.40 and accuracy 97.5; every other arm 0.00 and 100. `dense+`, on the same rows and seed, reads 0.00, so the cause reads as the shipped fit settings. The shipped arm is not excluded from any table, and the run stands on that cause.
- **The `shuffled` control cannot fail where the better fixed option is 100 percent accurate:** `constant`, `faint`, and `cloning`. It stays live on the other eight populations.
- **The synthetic battery ran 3 seeds rather than 5,** as recorded in the protocol before data. It ran with 1000 epochs at rate 0.1, set by the launch environment over the harness's default of 2000.
