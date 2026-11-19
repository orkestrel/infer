# Probe readings: can a TypeScript decision model run, learn, and decide?

Two sealed probe rounds, run 2026-11-19 on Node 22.23.5 through the host lane, with timing runs solo. Each verdict was read against a prediction sealed before its probe code existed. Every instrument carried a negative control, and every control held. The probes are throwaway; a unit that adopts one keeps its cases and assertions only.

## Round one

| Probe | Verdict | Reading |
| --- | --- | --- |
| Gradient: does a hand-written backward for one Llama block match finite differences? | PASS | Worst relative error 5.3e-10, against a 1e-6 limit. One batch overfit from 2.61 to 3.5e-5. |
| Throughput: does a TypeScript CPU forward answer SmolLM2-135M's shape in 450 ms? | FAIL | 32 tokens after a cached 352-token prefix: 4,082 ms on one thread, 983 ms on 15 workers. About 1.9 GFLOP/s on one thread. |
| Signal: do SmolLM2-135M's frozen features carry the triage decision? | FAIL | The frozen mean-pooled feature with a multinomial readout scored 82.2 percent (interval 79.6 to 84.7). The single cutoff scored 74.0, Mica 69.0, and `tev1` 50.0, on spent held rows. It caught 0 of 16 corrections, because training held 15 corrections in 2,375 rows. |

## Round two

### Speed: PASS

A WebAssembly SIMD matrix kernel whose bytes TypeScript builds at run time, using relaxed multiply-add, on 15 workers over one shared `WebAssembly.Memory`:

| Shape | 32 tokens, cached prefix | 384-token cold prefill |
| --- | --- | --- |
| SmolLM2-135M | 207 ms | 1,784 ms |
| dimension 384, 12 layers | 54 ms | 418 ms |

- **Speed against the other arms.** One-thread WebAssembly reads 1,012 ms cached, 4.06 times round one's kernel. A tiled TypeScript kernel reads 1.36 times on one thread and 734 ms on workers.
- **Exactness.** WebAssembly sits at 4.9e-7 relative L2 from the TypeScript kernel. A kernel that skips the last block of each reduction reads 0.247, and fails as its control requires.
- **Controls.**
  - **SIMD in effect:** the scalar build reads 1.82 times slower.
  - **Scaling:** the 30-layer shape over the 3-layer shape reads 9.99 times on one thread and 11.40 on workers.
- **int8.** One f32 scale per row runs 1.03 times the f32 time, so it gains no speed when the work is compute-bound. On the real weights, ` Paris` stays second, and the feature cosine to f32 has a median of 0.9992 and a minimum of 0.9943 over 200 rows.

### Rare class: YES

Data: the 2,770 training and calibration rows (17 corrections), over 5 repeats of stratified 5-fold cross-validation. The held rows were never read.

| Arm | Correction AUC (95% interval) | Caught of 17 | False corrections |
| --- | --- | --- | --- |
| unweighted multinomial | 0.838 (0.772 to 0.898) | 0.0 | 0.0 |
| inverse-frequency weighted multinomial | 0.848 (0.751 to 0.915) | 1.6 | 39.8 |
| balanced binary head, cut at 0.5 | 0.840 (0.753 to 0.909) | 4.6 | 107.2 |
| control: binary head on shuffled labels | 0.462 (0.390 to 0.536) | 0.8 | 128.6 |

The frozen features rank corrections in every arm. The round-one miss is a decision-rule problem, not a missing signal. No cut tried catches many corrections without many false ones.

### Binding forms in numeric kernels

Each form's time is shown as a ratio over the contained form (`let` in a `for` head, plus a block-local accumulator). Every form sat within 1e-5 relative L2 of a Float64 reference.

| Kernel | Loop head only | Per-call entity `#` fields | `reduce` and `map` |
| --- | --- | --- | --- |
| matrix-vector 1536 by 576 | 1.29 | 1.59 | 7.82 |
| matrix-vector 576 by 1536 | 1.29 | 1.59 | 7.93 |
| matrix multiply 32 by 576 by 1536 | 1.19 | 1.53 | 6.83 |
| dot product over 576 | 1.51 | 1.77 | 8.53 |

The identical-copy control reads 0.99 to 1.02. Running the inner pass twice reads 1.96.

### Binding forms in `@orkestrel/contract` at `e4e10c4`

The candidate rewrote the bench-hot walks in the contained form. `test:src` passed 2,881 of 2,881 on both trees. The comparison ran through `interleave.ts`: 20 rounds, solo, one fresh process per sample.

| Case | Candidate against base | Bar (larger of identical sides and spread) |
| --- | --- | --- |
| compiled discriminated union | −29.14% | 1.73% |
| database query door, ten conditions | −26.51% | 1.00% |
| compiled object guard, plan misses | −22.21% | 1.23% |
| `readPresence` over six names | −18.99% | 0.48% |
| `parseEnum` over 14 codes | −17.98% | 0.51% |
| compiled six-column row guard | −17.39% | 0.87% |
| clone of a 1,000-key record | −6.96% | 0.56% |
| compiled array guard | +15.67% | 1.42% |

The array rewrite also turned a one-pass `Array.from(indices, mapper)` copy into preallocate-then-write, so its loop form is confounded. The control repeated a quarter of the clone's record walk. It read +14.60% against a 0.70% bar.
