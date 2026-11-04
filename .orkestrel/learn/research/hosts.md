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

The first memory reading any row here has had, on Node 26 at `7eae8eb`, from two runs of `research/hosts/memory.mjs` under `--expose-gc`. `research/hosts/memory.txt` holds the second. Chromium is unread.

| Reading | Result |
| --- | --- |
| One retained `Regressor`, 57 parameters | 6260 B, about 110 B a parameter |
| Heap peak over the settled start, during that fit | 41.6 and 47.0 MB, sampled every 50 epochs, which is per-epoch snapshots awaiting collection |
| Process `maxRSS` after that fit | 144.9 and 144.7 MB |
| Artifact, 57 parameters | 1725 B JSON, 801 B gzip, 740 B brotli |
| Validate plus clone, per parameter | 7.10 µs at 57, 3.31 at 289, 2.30 at 1057, 1.56 at 4225, the largest shape the limits admit |

The per-parameter cost falls with size, so scaling up from F15's small artifact overstates it. These size a hashed softmax's weights. The values are stand-ins of realistic spread, and pruning to 10 percent is an assumption about accuracy that nothing has tested.

| Shape | Weights | `Float64Array` | JSON, full | JSON, 4 decimals | 10 percent kept |
| --- | --- | --- | --- | --- | --- |
| 2 by 1024 | 2048 | 16 KB | 39 KB | 15 KB | 2 KB |
| 2 by 4096 | 8192 | 64 KB | 156 KB | 59 KB | 10 KB |
| 4 by 4096 | 16384 | 128 KB | 312 KB | 118 KB | 20 KB |
| 7 by 4096 | 28672 | 224 KB | 546 KB | 207 KB | 36 KB |
| 4 by 65536 | 262144 | 2048 KB | 4995 KB | 1892 KB | 358 KB |

The gradient is about 15 percent of a dense epoch on Node. The rest is the safety and snapshot work around it, which is why a 6-coefficient linear fit costs half as much as a 57-coefficient dense one. These are rough readings from one run, each mean taken after the fit warmed the code, so they rank costs and do not benchmark them.
