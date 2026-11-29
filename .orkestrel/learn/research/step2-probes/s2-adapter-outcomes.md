# s2-adapter: outcomes fixed before any run (drafted 2026-11-29, phase A)

Terms: an **adapter** is the graphics device WebGPU reports. A **hardware** adapter is a real
graphics processor; a **fallback** adapter runs the shaders on the CPU. A **route** is the browser
Vitest launches: `chromium` (Playwright's own, resolved by `configs/browsers.ts`) or `system`
(`PLAYWRIGHT_CHANNEL=msedge`; no Chrome install was found at the paths read). The **default
context** is the test browser's usual throwaway profile; a **persistent context** keeps a profile
folder on disk.

## Route reading, one verdict per route and launch

| Verdict | Reads when | Meaning for the design |
| --- | --- | --- |
| `hardware` | An adapter whose fallback marks are false and whose names match neither `swiftshader` nor `basic render` | Claim 4 (graphics faster than CPU) can read on this route |
| `fallback` | A fallback mark is true, or a software name | Correctness claims read; claim 4 is not read on it |
| `none` | `requestAdapter()` gives `null` | No graphics reading on this route |
| `absent` | The page has no `navigator.gpu` | As `none`, and the browser build lacks WebGPU |
| `unstarted` | The page printed no reading | A launch failure. Both routes `unstarted` on every launch: stop and report (deviation) |

- A route whose bare launch is not `hardware` is read once more with `--enable-unsafe-webgpu`,
  `--ignore-gpu-blocklist`, and `--enable-gpu` (chosen from memory of Chromium's documentation;
  no network read confirms it). `hardware` only with flags: the Vitest route needs a launch flag,
  and putting it in `configs/browsers.ts` is a scaffold change (design § 5, "Scaffold" stop).
- `system` hardware and `chromium` not: `PLAYWRIGHT_CHANNEL=msedge` reads claim 4 with no config edit.
- No route `hardware`: the design's "Adapter" stop and the user's decision 2. The device query tells
  a host with no graphics processor from one whose processor the browser does not use.
- Reported beside the verdict, deciding nothing: the limits, the features (`shader-f16`,
  `subgroups`), the WGSL language features, and the adapter a `high-performance` request returns.

**Best route** (chosen by `run.ts`, in this order): verdict (`hardware`, `fallback`, `none`,
`absent`, `unstarted`), then larger `maxStorageBufferBindingSize`, then larger `maxBufferSize`, then
`chromium` before `system` and bare before flags.

## Buffer, 270,172,160 bytes (248,320 rows of 1,088 bytes)

Each allocation holds all its buffers at once, writes every byte, and reads each buffer's first and
last word back through a compute shader that binds it.

| Outcome | Meaning |
| --- | --- |
| Whole matches | One buffer and one binding hold the largest tensor |
| Whole skipped (past `maxBufferSize`) | Row runs are required |
| Whole errors on the binding, split matches | The buffer fits; binding it needs the row-run split |
| Split at the adapter's limit matches | The tensor fits this device |
| Split at the default 134,217,728 bytes matches | It fits a device with only WebGPU's default binding limit |
| A split errors or mismatches | The "Device memory" stop: the hand-off serves such a device |
| No adapter | Buffer and its control unread |

## Store, 811,843,520 placeholder bytes in 16,777,216-byte pieces

Read for IndexedDB, then (after deleting it) for the Cache API, in the same page.

| Outcome | Meaning |
| --- | --- |
| `held`: every piece written, read back, digest equal | The test browser holds the file |
| Failure `QuotaExceededError` (pieces written reported) | The context's quota is under the file; read the persistent context |
| Another failure, or a mismatch | IndexedDB (or the Cache API) fails by that error; a design question for `s2-cache` |

- The persistent-context ticket runs only when IndexedDB or the Cache API is not `held` in the
  default context. Held there and not in the default: `s2-cache`'s and the harness's page proofs
  need a persistent context.
- A default-context result says nothing about disk speed or a user's quota: that profile may be
  held in memory (unverified).
- Cache API against IndexedDB: write and read-back times are reported side by side. They are
  observations (one run each, not a solo ticket), so only held against not held settles anything.

## Controls, each able to fail

| Control | Passes | Fails |
| --- | --- | --- |
| `requestAdapter({ forceFallbackAdapter: true })` | `fallback` or `none` | It reads `hardware`: the verdict rule cannot tell them apart. It discriminates only on a route whose plain request reads `hardware`; elsewhere report it as unable to discriminate. `absent`: unread |
| A storage buffer of `maxBufferSize` + 4 bytes | A validation or memory error, and a 4-byte buffer gives none | No error, or the 4-byte buffer errors |
| The first stored piece read back with one byte changed | Its digest differs from the written piece's | It is equal. No piece read back: unread |
