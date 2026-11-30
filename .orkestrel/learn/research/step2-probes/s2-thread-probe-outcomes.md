# s2-thread-probe: outcomes fixed before any ticket (drafted 2026-11-29)

Terms: the **calling thread** is the thread that calls the backbone and runs its sampler; the
**forward thread** is the prototype's worker, which runs the unchanged `KernelForward` and its own
thread executor over the backbone's shared memory; its **kernel workers** are that executor's
workers, nested inside the forward thread. A **ratio** is the two backbones' tokens a second over
the single backbone's, read to two decimals. A **round** is one reading of every arm.

The prototype is `tmp/probes/s2-thread/` in the main checkout: `ThreadForward.ts` (the calling
thread's side), `thread.ts` (the forward thread's side), `bootstrap.ts` (the worker's entry, which
loads `thread.ts` and the server face through Vite's `runnerImport`), `guards.ts`, `types.ts`,
`shared.ts`, the two tickets' files, and `vitest.config.ts`. Readings go to
`tmp/probes/s2-thread/out/viability.json` and `out/timing.json`.

## Ticket 1: viability (`viability.test.ts`)

On the tiny base (`buildTinyBase`), strict, limit 12: one serial backbone's `predict` of the state
`[263, 0, 5, 200, 33, 17, 90]` is the expected bits. Three forward threads are read in turn: a
first one-worker forward (its bits and controls only, so a thread the process starts once on its
first forward thread is running before the counted pair), then forwards of 1 and 9 kernel workers.
Each backbone's own executor is one idle kernel worker. For each, the process's thread count
(`(Get-Process -Id <pid>).Threads.Count`, as `.agents/platforms/windows.md` reads a process) is read
before the backbone loads, while it runs, after its forward thread's `terminate()` with no destroy
message, and after the backbone's `destroy`.

| Outcome | Meaning |
| --- | --- |
| Every forward's `predict` equals the serial bits through `matchesBits`, and the 9-worker forward's count drop at `terminate()` exceeds the 1-worker forward's by at least 6 (three-quarters of the 8 extra kernel workers) | Viable: the timing ticket runs |
| A forward's bits differ | Not viable: stop and report; the build does not start on this boundary |
| The drop difference is below 6 | Not viable (the nested kernel workers outlive `terminate()`): stop and report |
| The forward thread does not start (`runnerImport` refuses inside a worker, or the worker exits) | Not viable as built: stop and report the error |

Controls, each of which must hold or the ticket's readings are no evidence:

- Another state, `[72]`, read through the same forward, must differ from the serial bits (the bit
  check can fail).
- The worker must answer exactly one command per `predict` (`served` reads 1, then 2), and a
  `predict` after `terminate()` must reject (the bits came through the worker, not a forward on the
  calling thread).
- The 9-worker forward's count rise while it runs must exceed the 1-worker forward's by at least 6
  (the count can see the kernel workers it then reads gone). The difference cancels the backbone's
  own idle worker and any thread the process keeps.

Observations, not outcomes: each forward's start in milliseconds (the worker's `runnerImport` plus
its executor's start), and the count after the backbone's `destroy`.

## Ticket 2: the timing (`timing.test.ts`, `--solo`)

`s2-baseline`'s pool workload: its four requests (`buildRequests`), up to 32 greedy tokens each, on
Qwen3.5-0.8B `q8_0`, fast mode, limit 256, each backbone warmed with its first request before each
timed run. Arms, on one calling thread: one backbone on 15 kernel workers, its four requests in
turn (the single arm, as `s2-baseline` read it); two backbones over the prototype on 8 and 7 kernel
workers, requests 0 and 2 on the first and 1 and 3 on the second, both halves at once (the
reading). Two rounds: round 0 runs the single arm first, round 1 last, and the pair's two runs swap
order between rounds.

| Outcome (the ratio, both rounds) | Meaning |
| --- | --- |
| At or above 1.18 in both rounds | Build `s2-thread` |
| At or below 1 in both rounds | Stop: open the whole-backbone design question |
| Any other pair of readings, a pair split across 1 or across 1.18 included | Report the reading and build |

Controls, each of which must hold in both rounds or the timing is unread (`outcome: "unread"`, the
ticket exits 1):

- The same two prototype backbones running their halves one after the other must read a ratio
  below 1 (the instrument can read a loss).
- The pair's tokens, at once and in turn, must equal the single arm's request by request, with more
  than zero tokens (the arms ran the same work).
- Every ratio is finite and positive.

Observations, not outcomes: each round's tokens a second per backbone (the pair's two sides), the
in-turn ratio, each prototype backbone's start in milliseconds, the pair's resident growth, and the
host's load (`readHost`: free memory, processes, `node.exe`, `conhost.exe`).

## Refusals

- The readings are of this host and these sizes only: the ratio is no claim about other worker
  splits, other bases, drafted generations, or the per-block stop the build adds.
- The prototype runs `embed` and `predict` alone; no round, slot, or drafted path is read.
- Its guards are thin (the fields it reads, not every member) and a malformed message is dropped;
  no fault path is read beyond a `predict` after `terminate()` rejecting.
- The timing is not read against `s2-baseline`'s own two-calling-thread figures (another moment,
  another load); only the ratio within each round is read.
- A ticket that ends on a cap, an interruption, or exit 69 is rerun, and its partial reading is not
  read.

## Recorded choices

- **The source tree.** The probe runs on the main checkout's source, not `s2-pool`'s worktree: the
  worktree holds no `node_modules`, so its sources cannot resolve their packages, and copying it
  would be a write outside the file tools. What the probe drives matches: `ThreadExecutor.ts`,
  `NodeThreadHost.ts`, and the thread start helpers are unchanged between `703f475` and the main
  checkout, and `KernelForward.predict` differs only in `s2-pool`'s added `save` and `load`.
- **The worker's start.** The worker runs an `eval` source that imports `bootstrap.ts`, so Node's
  loader strips its types; `bootstrap.ts` imports only `node:` modules and `vite`.
- **The thread count.** A PowerShell `Get-Process` read per count, spawned from the test.

## Tickets

Each from Git Bash in the main checkout after
`export PATH="/c/Users/<user>/scoop/apps/nodejs22/current:$PATH"`, one background command with a
1,800,000 ms background timeout, rerun on exit 69.

1. Viability (heavy):
   `node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-thread-probe --journal tmp/units/s2-thread-probe-1.jsonl --errors tmp/units/s2-thread-probe-1.err --cap 290 -- node node_modules/vitest/vitest.mjs run --config tmp/probes/s2-thread/vitest.config.ts --reporter=verbose tmp/probes/s2-thread/viability.test.ts`
2. Timing (`--solo`, after the Orchestrator tells the peer sessions):
   `node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-thread-probe --journal tmp/units/s2-thread-probe-2.jsonl --errors tmp/units/s2-thread-probe-2.err --cap 290 --solo -- node node_modules/vitest/vitest.mjs run --config tmp/probes/s2-thread/vitest.config.ts --reporter=verbose tmp/probes/s2-thread/timing.test.ts`

Services and data the commands reach: the `probe` project's setup file `tests/setup.ts`; the tiny
base, built in memory; the Qwen3.5-0.8B file under `QWEN35_ROOT`, read from disk; `powershell.exe`
for the thread counts and `tasklist` for the host reading. No daemon, no network, never port 11434.
