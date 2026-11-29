# s2-seam: outcomes fixed before any result

This file fixes what the probe can return and what each outcome means, before any of its tickets runs.

The probe asks whether WebGPU can chain three compute passes in one command submission and read their result back once. The question is risk 2 in `.orkestrel/learn/designs/both-hosts.md` § 3, and § 2's forward seam (ruling R1) rests on the answer.

Terms used here:

- **Readback:** one `mapAsync` on a mappable staging buffer, then one copy out of its mapped range. The device functions count every readback they make.
- **Gap:** the absolute difference between a device element and its CPU reference element.
- **Bound:** the most a gap may be, computed per element from the CPU side's values before any device value exists.
- **Ratio:** a gap divided by its bound. A check reads `within` when every element's ratio is at most 1 and every value is finite.

## The chain and its shapes

The chain mirrors `Backbone`'s down projection, then `#add`, then the next block's `#normalize` (`src/core/backbones/Backbone.ts:615-668`). Its order on the device is:

1. **Multiply:** a 64-row by 256-column `F32` weight `W` over 4 activation rows of 256 gives 4 product rows of 64.
2. **Add:** each product row is added in place into its residual row of 64.
3. **Norm:** each residual row is RMS-normalized with epsilon 2^-20 and multiplied by 64 gains into the normed rows.

These shapes are small enough for one ordinary ticket. The weight is not square, so a swapped row and column index, or a `rows` used where `columns` belongs, reads different elements.

The hand data comes from a 32-bit linear congruential generator, seeded per tensor (`constants.ts` `SEEDS`):

- the weights and activations lie in [-1, 1);
- the residuals lie in [-4, 4);
- the gains lie in [0.75, 1.25).

The epsilon is a power of two, so the device's single-precision copy of it is exact.

The CPU reference is learn's own code, imported read-only:

- `multiplyRows` (`src/core/helpers.ts:7332`) over a `WebAssembly.Memory`;
- a single-precision add identical to `Backbone`'s `#add`;
- `writeNormedRows` (`src/core/helpers.ts:9481`);
- the row scale from `computeRowScale` (`src/core/helpers.ts:9446`).

## The bound, fixed before the comparison

WGSL has no double precision. It lets an inexact single-precision add or multiply take either neighbour, gives division 2.5 units in the last place (ULP) and `inverseSqrt` 2 ULP, and may flush subnormals to zero. The bound therefore takes 2^-23 per device rounding and 2^-126 per flush. It takes 2^-24 per host store to single precision and 2^-53 per double rounding.

The bound has the shape of the strict decoder rule's kernel arm (`.orkestrel/learn/plan.md` § State, "The kernel arm passes within a bound"). It is `γ(n)` times the row's absolute products, plus the reference's own rounding, plus an underflow term. Here `γ(n) = n·u / (1 − n·u)`, and `helpers.ts` computes every bound below.

- **Multiply, per element:** `(γ(256) + 2^-24 + 258·2^-53)·M + 512·2^-126`. `γ` is taken at `u = 2^-23`, and `M` is the element's sum of `|w·x|` over the 256 columns.
- **Residual end to end:** `(1 + 2^-23)·E_p + (2^-23 + 2^-24)·(|r| + |p|) + 2^-126`. `E_p` is the multiply bound, `r` the hand residual, and `p` the CPU product.
- **Normed end to end:** `(ρ·|y_i| + |g_i|·s·(E_a,i + |a_i|·‖E_a‖/‖a‖))·(1 + 2^-10) + 4·2^-126`, per row. The parts are:
  - `ρ = ½γ(64) + 5.75·2^-23 + 2^-24 + 8·2^-53` is the norm's own relative error;
  - `s` is the CPU row scale;
  - `a` is the CPU residual row and `E_a` is its bound;
  - the `|a_i|·‖E_a‖/‖a‖` term bounds the change of the row scale under the input error.

  The `(1 + 2^-10)` factor covers second-order terms. That holds only while the largest `‖E_a‖/‖a‖` over the rows, recorded as `linear`, stays under 2^-10, and the probe asserts it.
- **Add stage alone**, over the device's own products: `(2^-23 + 2^-24)·(|r| + |p̂|) + 2^-126`.
- **Norm stage alone**, over the device's own residuals: `ρ·|y|·(1 + 2^-10) + 4·2^-126`.

Each run reads five checks: the multiply, the add stage, the norm stage, the residual end to end, and the normed end to end. The stage checks locate a fault. The end-to-end checks answer the brief.

## Arms

The probe runs these arms:

- **Passes,** the arm the outcome reads: three compute passes in one command encoder, three copies into one staging buffer, one submission, and one readback.
- **Split,** the discriminator: each pass in its own submission, with its output read back before the next pass is encoded. The data stays in the device buffers between passes.
- **Dispatches,** an observation only: the three stages as three dispatches in one compute pass, with one submission and one readback.
- **Control:** the passes arm with the weight transposed.

## Outcomes

Exactly one outcome reads. The probe tries them in this order:

1. **Unread.** The route gives no `navigator.gpu`, no adapter, or no device: the "opens a device on the route" case fails. The seam is not read. This is a fact about the route, which `s2-adapter` owns. The probe runs again only on a route the Orchestrator names.
2. **Void.** The control lands within its bound, or the `linear` precondition fails. The instrument cannot fail, so neither arm's reading counts. The probe is fixed and rerun, and the change is reported as a post-result change.
3. **Chains with one readback.** The passes arm makes 1 submission and 1 readback, reports no scoped or uncaptured error, and reads `within` on all five checks.
   - **For `s2-types`:** build the forward seam as R1 designs it. One asynchronous call encodes the whole forward, submits it once, and reads it back once. Intermediate tensors stay as device buffers, so the seam's types need no per-pass host step.
   - The dispatches arm's result goes to `s2-wgsl`'s pass planner as an observation.
4. **Needs a readback between passes.** The passes arm misses a check or reports a device error, and the split arm reads `within` on all five checks with no error.
   - **For `s2-types`:** this is the stop at `designs/both-hosts.md` § 5, row Seam. A design question comes before `s2-types`, because one submission and one readback per forward does not hold. `s2-types` waits on that question's ruling.
5. **Fails.** Both the passes arm and the split arm miss a check, or a shader fails to compile, or the device reports an error. The fault is in a kernel or in the bound, not in the chaining. The checks name the stage.
   - The probe gets one repair inside its folder, reported as a post-result change. If it still fails, it stops and reports.
   - **For `s2-types`:** it waits. No seam type is built on an unread chain.

## Controls

- **Transposed weight, which must fail.** The passes arm runs with `transpose(W)`, row-major 256 by 64, in the weight buffer, while the shaders still read it as 64 by 256. The CPU reference and every bound stay those of `W`. The `multiply` check and the `normed end to end` check must each read a finite element past its bound, with a ratio above 1.
  - The transposed read is a wrong index inside the domain the claim covers. The expected ratio is many times the bound, because the gap is the size of `M`.
  - Observation: the add-stage and norm-stage checks read the device's own inputs, so they are expected to stay within their bounds under the control. That shows the stage checks locate the fault.
- **Linear range, which is asserted.** `0 < linear < 2^-10`. Otherwise the end-to-end norm bound is refused.
- **Refusals.** A check refuses an empty input, mismatched lengths, and any non-finite value. A refusal never reads as `within`.

## Observations, not criteria

The timing ticket reads these in milliseconds, reporting the minimum, median, 90th percentile, and maximum of each:

- **Empty submission:** 100 timed samples after 10 warm-ups. Each submits an empty command buffer and awaits `onSubmittedWorkDone`.
- **Empty readback:** 100 timed samples after 10 warm-ups. Each copies 4 bytes into a mappable buffer, submits, maps, reads, and unmaps.
- **The passes arm:** 50 timed samples after 5 warm-ups, from encoding through the one readback, with the inputs written once beforehand.

The page records `crossOriginIsolated`, which sets the timer's resolution.

On a fallback adapter, WGSL runs on the CPU. Its timings can't support a verdict on graphics speed, so they are reported as the fallback's and that verdict is refused.

## Not carried by this brief

The design's table in § 3, risk 3, and its unit row in § 4 also place a speed reading inside `s2-seam`: the 0.8B logits matrix at 1 and 64 rows against the WebAssembly kernel, on a hardware adapter. This brief's objective names only the chain and the empty pass's time, and the protocol says the brief's own lines win. This probe does not read risk 3, and the Orchestrator places it.
