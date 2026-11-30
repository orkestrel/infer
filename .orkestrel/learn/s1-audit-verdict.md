# Step 1's audit: the verdict and the Orchestrator's rulings

One `orkestrel-falsify` round over learn's step 1 (`92ea53e` to tag `learn-step1-closed`, `36187ae`, and train `fca77f2`), run 2026-11-29 beside step 2's build. Claims: `tmp/units/s1-audit-claims.md`, drafted by `s1-audit-plan` (`planner`, Opus 5.5) and ruled by the Orchestrator, who withdrew 28, 29, 31, 38, and claim 1's 2^31-byte row with their reasons. The Codex route was dark, so each claim went to `reviewer` on the Claude engine that wrote none of its subject, both lanes held (scaffold `.agents/orchestration.md` § Deviation protocol).

| Lane | Engine | Claims | Terminal line |
| --- | --- | --- | --- |
| `s1-audit-sonnet` | Sonnet 5.5 | 1 to 22 (Opus-written subjects) | `VERDICT: FAIL 1, 3, 5, 11, 13, 14, 15, 16, 17, 18, 22; outside the claims: none` |
| `s1-audit-opus` | Opus 5.5 | 23 to 27, 30, 32 to 37, 39 (Sonnet-written) | `VERDICT: FAIL 30, 34, 36, 37; outside the claims: none` |
| `s1-audit-haiku` | Haiku 5.5 | 40 to 43 (both engines) | `VERDICT: FAIL 43; outside the claims: none` |

Every runtime row read a copy of the tag. The Orchestrator reproduced claims 1, 3 and 5, and 18 on `main` (`43ec49a`, journal `tmp/units/s1-audit-repro-1`), and read claim 16's and 18's causes in `main`'s code.

## Per-claim rulings

- **CONFIRMED and stand:** 2, 4, 6 to 10, 12, 19 to 21, 23 to 27, 32, 33, 35, 39, 40 to 42.
- **BROKEN, a correction each, carried into a fix unit:**
  - **1:** the streamed SHA-256 keeps a `Buffer.slice` view as its tail; copy it (`new Uint8Array(bytes.subarray(…))`). Unit `s1-fix`.
  - **3 and 5:** a round whose count equals its row count copies the delta state before the forward from row 0 clears it; copy only when hybrid and the mark is past 0. Unit `s2-cpu-speed` (brief 2), which owns `src/core/forwards/` now.
  - **16:** the image tag check and the row total run after every encode, and an abort in the last image returns a partial with `usage`; check before the first encode, and throw the `{ content: '' }` abort. Unit `s1-fix`.
  - **18, with advisory A1:** `decodePNG` inflates with no bound, and allocates its samples before the data's length check; bound the inflate by the header's need and check before allocating. Unit `s1-fix`.
  - **22:** two guide rows misstate key order; state the integer-like key limit. Unit `s1-fix`.
  - **36:** the renders narrowing case can't see its segment moved one byte later, since the segment and the next key both open with a quote; pin the segment's start and assert the exact splice. Unit `s1-fix`.
- **BROKEN, design questions, ruled:**
  - **13:** a JavaScript object enumerates integer-like keys first and can't carry the request's order; a client that stringifies the same object sends that order too. Ruled a recorded limit: the guide and the claim state it (`s1-fix`, with 22). No code change.
  - **14 and 37:** the streaming parse depends on how the text is split, as the Go copy's does with the same branch order, and on the recorded rows Ollama's pieces and the joined text parse alike, so the replies reading can't witness the pieces. Ruled: learn matches Ollama's parser, the guide records the split dependence as a limit, and the replies reading drops its "Ollama's own token pieces" wording (`s1-fix`). No code change.
- **NOT-EVIDENCED, ruled:**
  - **43:** the sealed presence rows can't tell a 64-token window from 63 or 65. The window is witnessed instead by claim 10's unit rows (the id 64 back penalized, 65 back not) and by Ollama's default `repeat_last_n`, which the settling lane reads from the copy's source. Recorded as witnessed by source and unit rows, not by the sealed set.
  - **34:** CgBI and JPEG restart have no pixel row Ollama witnessed. The settling lane records both from a dedicated Ollama daemon and compares learn's decode; `s1-fix` promotes the two rows if they hold.
- **UNRESOLVED, to settle:**
  - **11, 15, and 17:** they rest on the Ollama copy under `tmp/ref/s1-absorb/ollama/` being v0.40.19's, unverified. The settling lane compares the copy's 45 files with v0.40.19's blobs. If equal, 11 and 17 stand confirmed by the lanes' readings; 15's one difference, a Go hex float (`0x0p99999`) typed `number`, is recorded as a limit.
  - **30:** the Chromium half didn't run through a linked `node_modules`. Ruled: `main` stands in, since `src/core/helpers.ts`'s compiled kernel and the browser test file equal the tag there; the settling lane runs the lane's `Q6_K` mutation against `src:browser` on `main` through `mutate.ts`.
- **Outside the claims, below the bar, carried:**
  - **S1:** the parser's doc example states `'It ships today'` for `'It ships today.'` (`s1-fix`).
  - **S2:** the sampler receives the live sequence (`s2-cpu-speed` brief 2).
  - **The decoder controls sit 1,448 to over 25 million steps from their edges,** so a `>` for `>=` change passes them; `s1-fix` adds one control at an exact edge per format, from the lane's 513 edges.
  - **The mid-body abort's type:** `prepare` rejects with a bare `AbortError` its `@throws` doesn't name (`s1-fix`, the doc).
  - **Claim 35's wording:** the decisive count also reads learn's tokenizer for the prompt; recorded only.
  - **A2 and A3, advisory:** quadratic cost over empty ancillary chunks, and a copy per deflate block; deferred, trigger: a PNG decode past one second in a reading.

## The fix round, its re-audit, and the settling lane (2026-11-29)

- **The fix round:** `s1-fix` (claims 1, 16, 18 with A1, 22, 36, 13, 14, 37, S1, the decoder edges, the `@throws`) folded as `7fd9570`; `s2-cpu-speed` brief 2 (claims 3, 5, S2) as `65fcef5`. Each code fix failed its mutation and passed restored.
- **The re-audit, `s1-reaudit`:** part S (`reviewer`, Sonnet 5.5, over Opus's repairs: 3, 5, S2) and part O (`reviewer`, Opus 5.5, over Sonnet's: 1, 16, 18, 22, 36, the guide lines for 13, 14, and 37, S1, the `@throws`, the decoder edges) each read `VERDICT: PASS`; part G (`verifier`, Haiku 5.5) ran `studies` (154) and `src:browser` (292) on `main`. Their findings below the bar, F1 to F5 and O1 to O5, with the audit's `setupBrowser` proof, are unit `s1-refix`; F6 and F7 are recorded.
- **The settling lane, `s1-audit-settle`** (`verifier`, Sonnet 5.5), on `main`:
  - **11, 15, and 17: CONFIRMED.** All 45 files of the Ollama copy equal tag `v0.40.19`'s blobs (`8ae8acb8…`), the control matching 0 times. 11 and 17 stand on the lanes' readings; 15's Go hex float typed `number` is recorded as a limit.
  - **43: witnessed by source and unit rows,** as ruled: `DefaultOptions()` sets `RepeatLastN: 64` (`api/types.go:1352`, equal at the tag).
  - **34: CONFIRMED** on a dedicated daemon (`size_vram` 0, stopped after): Ollama reads the CgBI PNG and the restart JPEG as their original bytes on learn's decoding, each one-sample control differing. `s1-refix` promotes the two rows.
  - **30, the Chromium half: CONFIRMED** on `main` (`3ab9f91`), the precondition that the files equal the tag replaced by `mutate.ts`'s exact-once match: the `Q6_K` scale index mutation (`+ quarter` to `+ (1 - quarter)`) fails both `Q6_K` cases at `tests/src/browser/kernels/integration.test.ts:138` and `:151`, the `Q4_K` cases passing, and all four pass restored.
- **Step 1's audit closes** with every claim read: confirmed, corrected and re-audited, or ruled.

## Breaches recorded

`s1-audit-opus` ran `python3 --version` while drafting, against `AGENTS.md`'s Python ban; several lanes read with shell commands while drafting against their briefs' no-process line; one ran a stray `sed -i` on `/dev/null`. None changed a file.
