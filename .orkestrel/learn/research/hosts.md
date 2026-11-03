# Host facts

Measured on 2026-11-03 at commit `9ba461c`, for the design round. Node 26.13.0 with V8 14.6, and headless Chromium 156, on one Windows 11 host. Both ran the same 18-row, 5-feature fit at the learner's defaults with the same seed. `research/hosts/` holds the harness and the comparison output. No other engine ran, so Firefox and WebKit are unread.

## Whether the two hosts agree

| Reading | Result |
| --- | --- |
| Two Node runs of one fit | byte-identical |
| `Math.sqrt`, on 20000 inputs | identical |
| `Math.tanh`, on 20000 inputs | 1000 differ, at most 2 ulps |
| `Math.exp`, on 20000 inputs | 1962 differ, at most 1 ulp |
| `Math.log`, on 20000 inputs | 1240 differ, at most 1 ulp |
| `Math.log1p`, on 20000 inputs | 1190 differ, at most 1 ulp |
| Linear artifact, fitted on each host | byte-identical |
| Dense artifact, fitted on each host | not identical: 55 of 57 coefficients differ, at most 142 ulps and 1.2e-15 |
| One frozen dense artifact, predicted on each host | 8482 of 49152 predictions differ, at most 1.8e-15 |
| Route choices from that frozen artifact, over 512 by 48 workloads | 0 of 24576 flip |
| Route choices from each host's own dense fit | 0 of 24576 flip |
| Smallest margin between the two routes on that grid | 6.0e-5, about ten orders above the noise |

A hosted fit is therefore deterministic and not host-independent at the byte level. ECMAScript fixes `+`, `-`, `*`, and `/` exactly and calls every `Math` result and `**` implementation-approximated, so a kernel that has to match across engines can rely only on the first four. `src/core` uses `Math.tanh`, `Math.sqrt`, and `** 2`. `Math.sqrt` agreed here and is not promised to. A choice survives where its margin exceeds the noise. A stored probability would not match byte for byte, and neither would a choice whose margin falls inside the noise, which this grid never reached.

The grid computes its `log1p` features on each host. That is why the linear artifact matches while its predictions differ on 2401 of 49152.

## Where a fit spends its time

Mean microseconds on the dense artifact and these 18 rows. A fit runs each of the four on every epoch, with validation and cloning from `RegressionFit.step`. The fit's total is wall time for 2000 epochs at the default yield.

| Reading | Node | Chromium |
| --- | --- | --- |
| Whole dense fit | 1383 ms | 1260 ms |
| Whole linear fit, 6 coefficients | 681 ms | 673 ms |
| Gradient | 103 | 77 |
| Reported loss | 82 | 67 |
| Validate the artifact | 138 | 117 |
| Clone and freeze the artifact | 248 | 220 |
| Import into a `Regressor` | 248 | 219 |
| One warm prediction | 5.0 | 3.7 |
| Artifact JSON | 1725 B | 1728 B |

The gradient is about 15 percent of a dense epoch on Node. The rest is the safety and snapshot work around it, which is why a 6-coefficient linear fit costs half as much as a 57-coefficient dense one. These are rough readings from one run, each mean taken after the fit warmed the code, so they rank costs and do not benchmark them.
