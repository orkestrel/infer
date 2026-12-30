# ThreadExecutor

How does `ThreadExecutor` partition shares across worker threads and the calling thread's tail share, settle completion, refuse unready hosts, drain workers on caller traps, and latch fail-closed faults until `destroy()`?

## Reading

Every following row matches a live `(dispatch, caller, workers)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`result`, `drained`, `poisoned`), and overlapping active rows must agree on every outcome key.

## Axes

| column   | part      | from                                                                               |
| -------- | --------- | ---------------------------------------------------------------------------------- |
| dispatch | condition | Work partitioning mode (`tail`, `inline`, `workersOnly`)                           |
| caller   | condition | Calling thread tail share behavior (`ok`, `throws`)                                |
| workers  | condition | Worker pool outcome (`ok`, `fault`, `timeout`, `notReady`, `priorFault`)           |
| result   | outcome   | Settled call outcome (`ok`, `threadError`)                                         |
| drained  | outcome   | Active workers settled before return or throw (`yes`, `waitRefused`, `noneNeeded`) |
| poisoned | outcome   | Executor latched fail-closed (`#fault`) until `destroy()` (`yes`, `no`)            |

## Dispatch and Faults

| id                | dispatch                      | caller | workers    | result      | drained     | poisoned | why                                                                                                                                                | state | today |
| ----------------- | ----------------------------- | ------ | ---------- | ----------- | ----------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| threadExecutor-1  | tail                          | ok     | ok         | ok          | yes         | no       | Workers finish `[0, workerCount)` and caller finishes `[callerStart, total)` over disjoint outputs before `#settle` returns.                       | holds |       |
| threadExecutor-2  | inline                        | ok     | ok         | ok          | noneNeeded  | no       | Single-share dispatch (`caller && shares === 1`) executes inline on the calling thread after verifying `ready === size`.                           | holds |       |
| threadExecutor-3  | workersOnly                   | ok     | ok         | ok          | yes         | no       | Worker-only dispatch (`!caller`) settles all `[0, workerCount)` workers in `#settle` with no calling-thread tail share.                            | holds |       |
| threadExecutor-4  | tail \| inline \| workersOnly |        | notReady   | threadError | noneNeeded  | no       | Dispatch when `ready !== size` rejects with `THREAD` before writing arguments or bounds and leaves `#fault` unset.                                 | holds |       |
| threadExecutor-5  | tail \| inline \| workersOnly |        | priorFault | threadError | noneNeeded  | yes      | Any call after `#fault` is latched immediately rethrows the prior `THREAD` error at `#dispatch` / `#requireKernel` until `destroy()` clears it.    | holds |       |
| threadExecutor-6  | inline                        | throws | ok         | threadError | noneNeeded  | yes      | Inline calling-thread trap (`#call`) wraps into `THREAD`, latches `#fault`, and rethrows with zero dispatched workers.                             | holds |       |
| threadExecutor-7  | tail                          | throws | ok         | threadError | yes         | yes      | Caller tail trap in `#runTail` latches `#fault`, runs `#drainQuietly(workerCount)` in `catch`, and rethrows the primary `THREAD` error.            | holds |       |
| threadExecutor-8  | tail                          | ok     | fault      | threadError | waitRefused | yes      | Worker fault during `#settle` (when host `wait` refuses because the worker never increments `done`) latches `#fault` and throws `THREAD`.          | holds |       |
| threadExecutor-9  | workersOnly                   | ok     | fault      | threadError | waitRefused | yes      | Worker fault during `#dispatch` `!caller` `#settle` latches `#fault` and throws `THREAD` when host `wait` refuses completion.                      | holds |       |
| threadExecutor-10 | tail                          | throws | fault      | threadError | waitRefused | yes      | Simultaneous caller trap and worker fault latches the caller `THREAD` fault, attempts `#drainQuietly(workerCount)`, and rethrows the caller fault. | holds |       |
| threadExecutor-11 | tail \| workersOnly           | ok     | timeout    | threadError | noneNeeded  | yes      | Worker wait exceeding `THREAD_TIMEOUT` throws `THREAD` (`context.done`, `context.size`) and latches `#fault` until `destroy()`.                    | holds |       |
