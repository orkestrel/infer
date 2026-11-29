# `s2-unpack`, brief 4: how its committed outcomes read, fixed before any run

Written 2026-11-29 in brief 4's draft phase, before its ticket ran. The three outcomes and the
control are the brief's own, committed in `.orkestrel/learn/research/step2-probes/README.md` before
the brief was sent. This file fixes the kernel, its bound at its own depth, and how the probe reads
each outcome from its numbers. Brief 1's `outcomes.md` and brief 2's `outcomes-2.md` stand
unchanged.

## The decode kernel (`ROW_SHADER` in `constants.ts`, entry `rowQ8_0`)

- **A repack at upload, which the brief admits.** The host splits the matrix into two word-aligned
  arrays and uploads both: each row's 1,024 codes, block after block, as 64 `vec4<u32>` words, and
  each row's 32 half scales as 16 words. Bytes move unchanged: 254,279,680 code bytes and
  15,892,480 scale bytes, the matrix's 270,172,160 in all. Their time is reported apart: the host's
  split, and the upload with the pipeline's build, up to the queue's completion.
- **The loads.** A workgroup holds 8 weight rows, 32 lanes a row. Lane `l` reads the row's words
  `l` and `32 + l`, so each load across a row's 32 lanes covers 512 contiguous bytes. Each word
  holds 16 codes of block `l / 2` or `16 + l / 2`. `unpack2x16float` widens that block's scale;
  brief 1 read it exact on this card for every non-NaN half.
- **No private arrays.** The codes and scales stay in named registers. Brief 2's vector entry kept
  its decoded codes in a private array indexed in a loop, which a compiler may keep in memory
  (unverified; this kernel avoids the question).
- **The arithmetic.** Each lane takes four `vec4` dot products a word, multiplies each word's sum by
  its block's scale, and adds the two.
- **The reduction.** Two stages through workgroup memory: 8 lanes of a row sum 4 lanes each, then
  one lane sums those 8. So each activation row costs two barriers.
- **Not used:** `subgroups`. A subgroup sum's order is unspecified, and the reduction it replaces
  costs two barriers. So the kernel runs unchanged on any adapter, and no Intel reading applies.

## The bound at the kernel's own depth

The kernel arm's formula, `γ(19) × M`, where `M` is the row's sum of absolute products. The depth
is counted as brief 3's ruling counts, leaving out exact additions onto a zero start:

| Step | Roundings |
| --- | --- |
| a `vec4` dot (a product and 3 additions) | 4 |
| joining a word's four dots | 3 |
| the word's scale | 1 |
| joining a lane's two words | 1 |
| the first reduction stage (4 lanes) | 3 |
| the second reduction stage (8 sums, onto a zero start) | 7 |
| **total** | **19** |

- Widening a code to `f32` and widening a scale are exact.
- Every one of the 248,320 rows is checked, at the first and the last activation row, against the
  double-precision product over the stored codes and scales.
- Beside the bound, each check reports its largest ratio to brief 1's `γ(40) × M` and how many rows
  sit past it.
- Brief 2's vector entry gets the same full check at its own depth, `γ(43) × M`. The WebAssembly
  arm keeps brief 1's sampled check, within 5% of `M`.

## How each reading is taken

- **Arms.** At each row count, every sample times all four of these, in an order that rotates one
  place per sample:
  - the decode kernel, whole;
  - brief 2's vector entry, whole;
  - learn's WebAssembly kernel on 15 workers, as brief 1 timed it;
  - the readback alone.

  "Whole" runs from writing the activations through copying the output rows out. Each device
  multiply is also timed alone by its pass's two timestamps. Each arm takes 2 untimed warm-ups, then
  31 samples at 1 row and 31 at 4 rows. The 4-row reading is an observation; only the 1-row reading
  decides the outcome.
- **Spreads and verdicts,** as briefs 1 and 2 read them. Ahead means the arm's 75th percentile sits
  below the WebAssembly arm's 25th. Behind means its 25th sits above the WebAssembly arm's 75th.
  Level is everything else, and is not ahead.
- **Bytes a second:** the matrix's 270,172,160 bytes over each device multiply's median pass, an
  observation.

## The three outcomes, read in this order at 1 row

1. **Ahead at 1 row:** the decode kernel's whole run is ahead of the WebAssembly arm's whole run.
2. **Its multiply alone ahead, its whole run not:** not 1, and the decode kernel's timestamped pass
   is ahead of the WebAssembly arm's whole run.
3. **Behind:** neither.

The README states what each means for `s2-wgsl` and claim 4.

## Preconditions; a failure refuses the reading and names which

- The decode kernel's product on every row within `γ(19) × M`, and brief 2's vector entry's within
  `γ(43) × M`, at both row counts.
- The WebAssembly arm's product on brief 1's sampled rows within 5% of `M`.
- Calibration: in each of the four arms, the even and the odd samples sit inside each other's
  spread.
- **The control, which must fail.** At each row count, after the timed samples, the low exponent
  bit of row 124,161's block 9 scale is toggled in the repacked copy's scales: the same half brief
  2's control toggled. Run once, the decode kernel's output must fail the full check in **exactly one
  row, 124,161**. The word is then written back, and no timed sample carries the fault.

## Choices recorded

- The 4-row count fits the same ticket, so it is read beside 1 row.
- The repacked copy and brief 2's original copy live on the device together. Each arm reads its own
  copy, through its own binding layout, and the arms share the activation and output buffers.
- The repacked codes fit one binding on this card: 254,279,680 bytes against its 2,147,483,644-byte
  limit. A device whose limit refuses them refuses the arm.
- Results go to `tmp/probes/s2-unpack/results-decode-nvidia-turing-default.json`.
