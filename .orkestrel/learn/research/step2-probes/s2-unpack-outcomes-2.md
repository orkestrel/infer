# `s2-unpack`, brief 2: how its committed outcomes read, fixed before any run

Written 2026-11-29 in brief 2's draft phase, before its ticket ran. The four outcomes and the
control are the brief's own, committed in `.orkestrel/learn/research/step2-probes/README.md` before
the brief was sent; this file fixes how the probe reads them from its numbers, and the roofline
the brief asks for. Brief 1's `outcomes.md` stands unchanged.

**The Orchestrator's amendment, before any result** (2026-11-29): the faster kernel's product is held
to the same bound formula at its own longest rounding path, `γ(43) × M` for the vector entry and
`γ(63) × M` for the tiled entry, and its ratio to brief 1's `γ(40) × M` is reported beside it. (Corrected
the same day, still before any result: the amendment first read `γ(65)`, which counted the tiled
entry's two exact additions onto a zero start as roundings; counted as the vector entry's 43 is,
the tiled entry's longest path is 32 within a block and 31 joining blocks, 63.) The
brief's "the same bound" means the same formula, which the kernel arm's rule writes at the
summation's own depth; holding a deeper summation to a shallower depth's bound would fail a correct
kernel. A row past its own entry's bound fails the precondition.

## The roofline for the NVIDIA GeForce GTX 1660 SUPER (observations, not criteria)

**Unverified: from memory, not from a source read in this session.** The card has 6 GB of GDDR6 at
14 Gbps on a 192-bit bus, about **336 GB/s**, and 1,408 CUDA cores at a boost clock of about
1,785 MHz, about **5.0 TFLOPS** in single precision. Its PCIe 3.0 ×16 link carries about 15.75 GB/s
in theory.

| Row count | What bounds it | Floor |
| --- | --- | --- |
| 1 | reading the matrix's 270,172,160 bytes once at 336 GB/s | about 0.80 ms |
| 1 | the readback: 993,280 bytes over the link, plus the map's wait (`s2-seam`'s empty 4-byte readback: median 3.065 ms, read) | about 3.1 ms |
| 64 | 16,273,899,520 multiply-adds, 32.5 GFLOP, at 5.0 TFLOPS | about 6.5 ms |
| 64 | the readback: 63,569,920 bytes over the link | about 4.0 ms |

Brief 1's base kernel read 18.68 ms at 1 row, about 14 GB/s with its readback, and 838.66 ms at 64
rows, about 19.4 billion multiply-adds a second, under 1% of the arithmetic figure.

## The faster kernel (`FAST_SHADER` in `constants.ts`)

One shader with two entry points over the binding layout brief 1's kernel shares. The host picks
the entry by row count, so a caller sees one multiply.
- **Below 8 activation rows, `vectorQ8_0`.**
  - Each invocation reads its 34-byte block as 9 words (32-bit) in place of 34 single bytes.
  - It widens 4 signed codes at a time and takes `vec4` dot products with activations read as
    `vec4`.
  - It multiplies by the scale once.
  - One invocation per row sums the 32 lanes after a single barrier: 2 barriers per activation row,
    against brief 1's 6.
- **From 8 rows, `tileQ8_0`.**
  - A workgroup computes 64 weight rows by 64 activation rows.
  - For each of a row's 32 blocks, 256 invocations decode the 64 rows' block and stage it, with the
    64 activations' 32 values, in 16,384 bytes of workgroup memory.
  - Each invocation then accumulates a 4 × 4 tile of outputs.
  - So a decoded weight serves 64 activation rows, and a staged activation serves 64 weight rows.
- **Not used:** `subgroups`. So the kernel asks nothing the Intel card lacks, and the brief's Intel
  reading does not apply.

## How each reading is taken

- **Arms.** At each row count, every sample times all four of these, in an order that rotates one
  place per sample:
  - brief 1's kernel, whole (the base arm);
  - the faster kernel, whole;
  - learn's WebAssembly kernel on 15 workers (the reference arm), as brief 1 timed it;
  - the readback alone: copying the output rows, the map, and the copy out.

  "Whole" means from writing the activations through copying the output rows out, as in brief 1.
  Each device run's compute pass is also timed by its two timestamps (`timestamp-query`), read after
  the wall time stops: that is "the multiply alone". Each arm takes 2 untimed warm-ups, then 31
  samples at 1 row and 11 at 64.
- **Spreads and verdicts,** as brief 1 read them. Ahead means the arm's 75th percentile sits below
  the WebAssembly arm's 25th. Behind means its 25th sits above the WebAssembly arm's 75th. Level is
  everything else, and is not ahead. "The multiply alone ahead" compares the faster kernel's
  timestamped pass with the WebAssembly arm's whole run, which includes no readback.
- **Unverified:** Chromium may round timestamps (to 100 µs, from memory). The raw spans are reported
  as read.

## The four outcomes, read in this order

1. **Ahead at 1 row:** the faster kernel's whole run is ahead of the WebAssembly arm at 1 row.
2. **Ahead at 64 rows only:** not 1, and its whole run is ahead at 64 rows.
3. **Behind at both, the multiply alone ahead:** neither of those, and its timestamped pass is ahead
   of the WebAssembly arm's whole run at 1 row.
4. **Behind at both, the multiply alone behind:** none of the above.

The README states what each means for `s2-wgsl` and claim 4.

## Preconditions; a failure refuses the reading and names which

- **The faster kernel's product.** Checked on **every** one of the 248,320 weight rows, at the first
  and the last activation row, against the double-precision product over the stored codes and
  scales. As drafted, it must sit within brief 1's bound, `γ(40) × M`, where `M` is the row's sum of
  absolute products; the Orchestrator's amendment above replaces that with each entry's own depth.
  - That bound is tighter than the faster kernel's own worst case. The vector entry's longest path
    is 43 roundings: 4 in a dot, 7 joining the dots, 1 for the scale, and 31 joining the lanes. The
    tiled entry's is about 65: up to 33 within a block and up to 32 joining blocks.
  - As drafted, a row past `γ(40) × M` is reported with its ratio and fails this precondition, even
    when it sits inside the kernel's own worst case.
- **Brief 1's kernel and the WebAssembly arm.** Checked on brief 1's sampled rows, within brief 1's
  bounds (`γ(40) × M` and 5% of `M`).
- **Calibration.** In each of the four arms, the even and the odd samples, identical sides
  interleaved, sit inside each other's spread.
- **The control, which must fail.** At each row count, after the timed samples, the device's copy of
  row 124,161 has the low exponent bit of block 9's scale toggled. That halves or doubles the scale;
  the host's matrix stays clean.
  - Run once at that count, the faster kernel's output must fail the full check in **exactly one
    row, 124,161**.
  - That row is none of the sampled rows. Its block starts 2 bytes past a word, so the flipped scale
    is read from a word's upper half, the offset path of `readScale`. The full check covers both
    paths of `readCodes` on every row, since even blocks' codes start 2 bytes past a word.
  - The word is then written back. Every timed sample ran before the plant, so no reading in the
    timing tables carries the fault.

## Choices recorded

- No `subgroups`, so the kernel runs unchanged on any adapter, and there is no Intel ticket.
- The matrix is uploaded once, and every device arm reads that one copy, through one explicit
  binding layout.
- The page names the WebGPU specification's values for `GPUShaderStage.COMPUTE` (0x4) and
  `GPUBufferUsage.QUERY_RESOLVE` (0x200), since the installed `lib.dom.d.ts` declares neither value.
- Results go to `tmp/probes/s2-unpack/results-faster-nvidia-turing-default.json`.
