# Library gaps

Each gap is a capability this package needs that no fleet package publishes. A local stand-in stays local until the owning package ships the capability.

| Id | Gap | Evidence | Local stand-in | Reopen when |
| --- | --- | --- | --- | --- |
| G1 | `@orkestrel/worker` publishes no browser face. Its exports are `.` and `./server`; the correlated `Job` and `serveWorker` wire serves `node:worker_threads` alone. | `@orkestrel/worker` `package.json` `exports`; `guides/worker.md` | `CostBrowserExecutor`, `CostBrowserJob`, `CostBrowserWorker` in `app/browser/executors`, and `CostReply` in `app/core/types.ts` | training or inference runs in a browser worker beyond this experiment, which makes it a second consumer |
| G2 | `@orkestrel/test` has no zero-latency event-loop yield. `waitForDelay(0)` measured a mean of 15.4 ms over 64 calls on a Windows host on 2026-11-03, which overran a 5000 ms test timeout and a 5000 ms Study goal deadline. | the failing census and its probe, recorded in this folder's first commit | `waitForTurn` in `tests/setup.ts` | a second package needs to fit or iterate under a host timer in its tests |
