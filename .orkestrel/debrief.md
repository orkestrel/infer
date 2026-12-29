# Debrief Carriers

Open `D<n>` process findings carried from the `2026-12-08` retrospective (closed rows `D1`–`D129` stay preserved in git at tag `archive-wave4-2026-12-28`, `.orkestrel/debrief.md`).

| Id | Owner | Status | Open Scope |
| --- | --- | --- | --- |
| `D23` | `@orkestrel/infer` | Open | Speed-bar mutation seam, Node worker-leak positive control (`getActiveResourcesInfo()` misses workers), and `llama-server /tokenize` parity check. |
| `D39` | `@orkestrel/infer` | Open | Three files remain in the tree: `studies/generation/profiles/sealed-135m-q4km.json`, `sealed-135m-q6k.json`, and `sealed-135m-q8.json`. Decide retention against `studies/generation/` before closing. |
| `D45` | `@orkestrel/infer` | Open | Fresh-clone release-chain proof and `discovery.ts` completion audit. |
| `D50` | `@orkestrel/infer` | Open | `daemon.test.ts` native timer check against `waitForDelay`. |
| `D66` | `@orkestrel/infer` | Open | Confirm `readStudyFreePort` delegates to `createLoopback` and close. |
| `D69` | User | Open | Private artifact page deletion awaits explicit user action. |
| `D96` | `@orkestrel/infer` | Open | Execute POSIX `SIGTERM` branch in `tests/studies/daemon.test.ts` when a POSIX host enters the test set. |
| `D118`, `D119`, `D121`, `D123` | `@orkestrel/scaffold` | Open | Scaffold-owned instruction and rule edits held for the `@orkestrel/scaffold` repository. |

`D106` (post-final-commit `steps.js` receipt and omitted-lines trailer) sits as a standing directive in [`release.md`](release.md). `D114` (`'learn'` fixture keys locked by digest) stays closed permanently.

DEBRIEF: OPEN
