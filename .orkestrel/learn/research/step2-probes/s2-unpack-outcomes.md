# `s2-unpack`: the outcomes, fixed before any run

Written 2026-11-29 in phase A, before any ticket ran. The Orchestrator commits this file before the
first ticket; any change after a result exists is reported as a post-result change, with its date
and reason.

## Terms

- **WGSL:** WebGPU's shader language. **Adapter:** the graphics device WebGPU reports. A
  **fallback adapter** runs WGSL on the CPU.
- **The CPU decode:** `widenTensor` (`src/core/helpers.ts:1651`), with the block decoders it calls
  (`decodeQ80`, `decodeQ50`, `decodeQ4K`, `decodeQ6K`, from `src/core/helpers.ts:1475`).
- **Bit equality:** the device's single-precision value has the same 32 bits as the CPU decode's,
  signed zeros included.
- **The rule:** the committed decoder rule (`plan.md` § State, `s1-decode-read`), as
  `judgeDecodeLevels` in `tests/setup.ts` implements it, with the CPU decode as the reference in
  `F32`: an element passes when its gap is at most half its step, plus `max(step × share, floor)`,
  plus the reference's single-precision unit, plus `2^-23 × |shift|`, or by the end case. The rule
  reads `Q8_0`, `Q5_0`, `Q4_K`, and `Q6_K`; it has no BF16 row.
- **Interquartile spread:** the range from the 25th to the 75th percentile of one arm's samples.

## What the probe does

- **Ticket 1** (`unpack.page.ts`): in a cross-origin isolated Chromium page, one hand tensor of each
  format, decoded by one WGSL invocation per element, read back as bits, and compared with the CPU
  decode of the same bytes. It runs on the route's default adapter, then on a forced fallback
  adapter when the page offers one.
  - The tensors: BF16, 512 elements; `Q8_0` and `Q5_0`, 16 blocks each; `Q4_K` and `Q6_K`, 8 blocks
    each (`constants.ts`). Their codes come from a fixed seed. Their scales are set on purpose: one,
    a subnormal half, the least subnormal half, negative zero, zero, the greatest finite half, minus
    one, and ordinary values. BF16 carries zero, negative zero, subnormals, and both finite extremes.
    No scale or value is infinite or NaN, since the CPU refuses such a scale.
  - **Storage:** the installed `lib.dom.d.ts` (`node_modules/@typescript/typescript-win32-x64/lib/`)
    names no `GPUFeatureName` that adds 8- or 16-bit storage integers; `shader-f16` adds a float
    type alone. So the shader reads bytes out of packed 32-bit words, and widens each half by integer
    operations alone. The page records the adapter's features and WGSL language features beside the
    reading.
- **Ticket 2** (`timing.page.ts`, solo, hardware adapter only): the 0.8B logits matrix's shape,
  248,320 × 1,024 in `Q8_0`, 270,172,160 bytes of placeholder codes with positive finite scales of
  2^-10 to 2^-6, split into storage bindings as the device's limits need. It times one multiply at 1
  and at 64 activation rows, readback included, interleaved with learn's WebAssembly `Q8_0` kernel
  (`ThreadExecutor`, opcode `multiplyQ8_0`, `src/core/constants.ts:1997`) on 15 Web Workers in the
  same page.

## Per format: which comparison applies, and why

Every format reads by **bit equality**. Each WGSL entry performs the same single-precision
operations in the same order as the CPU decode, and every one of them is exact but the `Q4_K`
subtraction:

| Format | Operations | Why bit equality applies |
| --- | --- | --- |
| BF16 | the 16 stored bits shifted into a word's high half | integer only; no floating operation |
| `Q8_0` | code × `d` | an 8-bit code times an 11-bit half is at most 19 significant bits, so the product is exact in single precision; the CPU's `Math.fround` of the exact double product is the same value |
| `Q5_0` | (code − 16) × `d` | a 5-bit code times an 11-bit half is exact, as for `Q8_0` |
| `Q6_K` | (`d` × sub-scale) × (code − 32) | `d` times a signed byte is at most 18 significant bits, and that times a code of magnitude at most 32 at most 23; both products are exact |
| `Q4_K` | (`d` × scale) × nibble − `dmin` × minimum | the three products are exact (at most 21 significant bits); the one rounding is the subtraction. The CPU's double subtraction of two multiples of 2^-24 under 2^27 is exact, and `Math.fround` rounds it once; WGSL rounds the single-precision subtraction once. A fused multiply-add rounds the same exact value once too |

- Every nonzero value is at least 2^-24 in magnitude, a normal single-precision number, so a
  device that flushes subnormal results changes no element.
- **Unverified, which this probe reads:** that every adapter rounds the `Q4_K` subtraction
  correctly in single precision, keeps the sign of zero, and leaves a bit pattern unchanged through
  `bitcast`. The WGSL specification was not read offline; the device's reading settles it.

## Per format: the outcomes

| Outcome | Reads when | Means for `s2-wgsl` and claim 2 |
| --- | --- | --- |
| **Equal** | every element's bits equal the CPU decode's | The unpack is exact on that adapter. `s2-wgsl` promotes these entries and their hand tensors as bit-exact cases on both families, and claim 2's kernel bound carries the multiply's summation alone. |
| **Within the rule** | some bits differ, no device value is infinite or NaN, and every element passes the rule; not open to BF16 | The argument above fails on that adapter. The reading names the cause it can see: how many differences are a zero's sign alone, and the largest gap in units in the last place. `s2-wgsl` reads that format's decode by the rule, not by bits, and claim 2's bound adds the decode's own gap. The cause is named before `s2-wgsl` builds on that format. |
| **Failing** | an element fails the rule, a device value is infinite or NaN, or a BF16 element's bits differ | The unpack is wrong or the device miscomputes. `s2-wgsl` does not start that format. A wrong unpack is fixed inside this probe and read again as a post-result change; a device fault opens a design question on risk 5. |

- The default route's adapter decides each format's outcome. The forced fallback adapter's reading
  is reported beside it under the same table, as claim 2's second family. No fallback adapter on
  the page is reported as absent.

## The controls, and how each must fail

Each control plants its fault in the bytes the device reads; the CPU decodes the clean bytes. The
probe predicts, from the CPU decode of the clean and the planted bytes, exactly which elements the
fault moves, and every predicted element lies in the planted block.

- **Nibble swap, `Q4_K` block 2.** The two nibbles of each of the block's 128 code bytes trade
  places, so the device reads each low nibble as the high one. The block's `d` and `dmin` are both
  2^-7 and each of its sub-block scales is at least 1, so each moved code moves its value by at least
  one step, while the rule allows half a step plus under 2^-19.
- **Scale flip, `Q8_0` block 9.** The low exponent bit of the block's scale, 0x2000 (2^-7), is set,
  so the scale doubles to 2^-6. Every element with a nonzero code moves by at least one step; the
  rule allows about 0.56 of one.
- **How each must fail, on each adapter:**
  - By bits, the device's unequal elements are exactly the predicted elements, together with any
    the clean reading of that format already showed. The predicted elements are not empty and lie
    in the planted block alone.
  - By the rule, when the clean reading of that format passes it: failures in the planted block
    alone, exactly as many as the predicted elements.
- **When a control does not fail so,** the instrument is broken on that adapter: its format
  readings there are refused, the probe is repaired, and the rerun is reported as a post-result
  change.

## An observation, not an outcome

The page also reads `unpack2x16float` over all 65,536 half patterns, NaNs left out, against the
integer widening. Equal means `s2-wgsl` may use the built-in for scales; a difference, counted
apart for subnormal halves, means it keeps the integer widening this probe uses.

## The timing

- **Refused** at once when the default adapter is a fallback adapter: its `isFallbackAdapter`
  reads true, or its vendor, architecture, device, or description names a software renderer
  (SwiftShader, WARP, the basic render driver, llvmpipe). No timing runs.
- **Each sample.**
  - Device arm: from writing the activation rows through copying the output rows out of the mapped
    readback buffer, so one submission and one readback, readback included. The device multiplies
    by unrounded single-precision activations, as the design's graphics numerics state.
  - WebAssembly arm: around `ThreadExecutor.multiply` in the fast mode, learn's default. It
    quantizes the activation rows to `Q8_0` on the calling thread first, as
    `ACTIVATION_FORMATS` pairs them, and leaves its output in memory the page reads directly.
- **Interleaving.** Each arm runs 2 untimed warm-ups at each row count, then takes 31 samples at 1
  row and 11 at 64 rows. The arms alternate, the device first on even samples and the WebAssembly
  arm first on odd ones.
- **Preconditions, each able to fail.** A failed one refuses the timing and names which.
  - **The device's products.** Checked on the matrix's first, second, middle, and last rows and on
    each binding's first, second, and last rows, at the first and the last activation row, against
    the double-precision product over the CPU decode. Each must sit within `γ(40) × M`, where `M` is
    the row's sum of absolute products, since one output passes through at most 32 products and sums
    and 5 reductions. These rows also read the binding split: a row at a binding's edge lands where
    the unsplit matrix puts it.
  - **The WebAssembly arm's products,** on the same rows, within 5% of `M`. This checks the
    probe's wiring of offsets, not the kernel's accuracy, which learn's own tests prove.
  - **Calibration.** In each arm, the even and the odd samples are identical sides interleaved, and
    each half's interquartile spread must overlap the other's.
- **Per row count:** *ahead* when the device's 75th percentile sits below the WebAssembly arm's
  25th; *behind* when the device's 25th sits above the WebAssembly arm's 75th; *level* otherwise.
  Level is not ahead.

| Outcome | Reads when | Means for `s2-wgsl` and claim 4 |
| --- | --- | --- |
| **The device ahead at 1 row** | ahead at 1 row, whatever 64 reads | Risk 3 retires. One dispatch and one readback per token already beat 15 workers on the largest matrix, so claim 4's decode rate is reachable with one readback a token. `s2-wgsl` takes this kernel's shape as its floor. |
| **Ahead only at 64** | not ahead at 1 row, ahead at 64 | The device wins prefill but loses a decode row to dispatch and readback. Claim 4's prefill arm stands. Its decode arm needs the forward seam's single readback, and `s2-gpu` must cut what one token reads back, such as returning the chosen token or a short top list instead of 993,280 bytes of logits. That is a design question, priced before `s2-gpu`. |
| **Behind at both** | ahead at neither | This kernel loses at both counts. `s2-wgsl` opens with a kernel design question (wider reads, tiling, subgroups where the adapter offers them) before claim 4 is read, and claim 4 is at risk. |
| **Refused** | a fallback adapter, or a failed precondition | Claim 4 cannot be read on this route. The adapter route from `s2-adapter` is reconsidered, or the failed precondition is repaired and read again as a post-result change. |

The timings are observations, not acceptance criteria. Each reading is reported with its spread,
every raw sample, the bindings used, and the host's load from the lane's status at the run.

## Choices recorded

- Risk 3's timing sits here, as the brief states, though the design's § 3 placed it in `s2-seam`.
- The page files end in `.page.ts`, so the shared `probe` project, which collects
  `tmp/probes/**/*.test.ts` under Node, never collects them. The probe's config keeps its own Vite
  cache under this folder.
- `.agents/skills/orkestrel-harden/scripts/interleave.ts` compares two commands; these arms are two
  functions in one page, so the page interleaves them itself.
- The installed `lib.dom.d.ts` declares no `GPUBufferUsage` or `GPUMapMode` value, so `constants.ts`
  names the WebGPU specification's flag values, and the page records whether its own globals agree.
- The adapter route reaches the browser by the environment alone: `PLAYWRIGHT_CHANNEL`, read by
  `configs/browsers.ts`, and the probe's own `S2_UNPACK_ARGS` and `S2_UNPACK_HEADLESS`.
