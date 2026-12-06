# ThreadExecutor

How does `ThreadExecutor` partition shares across worker threads and the calling thread's tail share, settle completion, drain concurrently running workers on caller-side traps, and latch fail-closed faults until `destroy()`?

## Reading

Every following row matches a live `(dispatch, caller, workers)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`result`, `drained`, `poisoned`), and overlapping active rows must agree on every outcome key.

## Axes

| column   | part      | from                                                             |
| -------- | --------- | ---------------------------------------------------------------- |
| dispatch | condition | Work partitioning mode (`tail`, `inline`, `workersOnly`)         |
| caller   | condition | Calling thread tail share behavior (`ok`, `throws`)              |
| workers  | condition | Worker pool outcome (`ok`, `fault`, `timeout`, `notReady`)       |
| result   | outcome   | Settled call outcome (`ok`, `threadError`)                       |
| drained  | outcome   | Active workers settled before return/throw (`yes`, `noneNeeded`) |
| poisoned | outcome   | Executor latched fail-closed until `destroy()` (`yes`, `no`)     |

## Faults

| id     | dispatch            | caller | workers  | result      | drained    | poisoned | why                                                                                                          | state | today |
| ------ | ------------------- | ------ | -------- | ----------- | ---------- | -------- | ------------------------------------------------------------------------------------------------------------ | ----- | ----- |
| exec-1 | tail                | ok     | ok       | ok          | yes        | no       | Workers finish `[0, workerCount)` and caller finishes `[callerStart, total)` over disjoint outputs           | holds |       |
| exec-2 | inline              | ok     |          | ok          | noneNeeded | no       | Single-share or below-threshold work runs inline on calling thread after `ready` verification                | holds |       |
| exec-3 | workersOnly         |        | ok       | ok          | yes        | no       | Parallel quantize and vision tile passes settle all dispatched workers without caller tail work              | holds |       |
| exec-4 | tail \| inline      |        | notReady | threadError | noneNeeded | no       | Dispatch before all host workers report `ready` rejects with `THREAD` before writing arguments or bounds     | holds |       |
| exec-5 | tail                | throws | ok       | threadError | yes        | yes      | Caller tail trap drains every dispatched worker in `finally` before rethrowing `THREAD` and latches `#fault` | holds |       |
| exec-6 | tail                | ok     | fault    | threadError | yes        | yes      | Worker fault surfaced in `#settle` rejects with `THREAD` (`context.worker`) and latches `#fault`             | holds |       |
| exec-7 | tail                | throws | fault    | threadError | yes        | yes      | Simultaneous caller trap + worker fault drains safely, reports primary `THREAD`, and latches `#fault`        | holds |       |
| exec-8 | tail \| workersOnly |        | timeout  | threadError | noneNeeded | yes      | Worker wait exceeding `THREAD_TIMEOUT` rejects with `THREAD` and latches `#fault` until `destroy()`          | holds |       |
