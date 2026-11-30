# s2-cache's outcomes, fixed before any reading

Written 2026-11-29 by the `s2-cache` unit (`opus`, Claude Opus 5.5) after its draft commit `d0ee4b6`
in its worktree, before any ticket ran. Each reading below names its question, its instrument, its
threshold, its outcomes and what each means, the refusals, and each control and how it must fail.
Claims 11 and 12 are `.orkestrel/learn/designs/both-hosts.md` § 1's.

## Refusals that hold for every reading

- A run that collects no test, reports "No test files found", or collects fewer cases than the
  reading names is no reading: the ticket is rerun after the cause is fixed, never read as a pass.
- A reading whose count or digest is missing or not finite is refused, never read as zero or equal.
- A control that passes is a broken instrument: the reading it guards is refused and the unit stops
  and reports.
- **Design § 5's cache stop:** any load that returns bytes from a partial or corrupt entry (a
  digest that differs from the upstream file's, or a resolved read after a planted corruption)
  stops the unit; it reports, and nothing builds on the cache until a design question rules.
- A committed strict digest that moves stops the unit.

## Claim 11: the page caches the file through `@orkestrel/indexeddb`

Instrument: the worktree's `tests/src/browser/sources/CachedSource.test.ts` and the cached-source
case of `tests/src/browser/factories.test.ts`, run in Playwright's Chromium from
`tmp/probes/s2-cache/` (`tests.spec.ts`). Upstream reads go through a real `HTTPSource` whose
`HTTPSourceOptions.fetch` is `createRangeFetch` (`tests/setup.ts`), a protocol-faithful range
fixture whose recorder counts every request. A 70-byte file in 8-byte pieces: 9 pieces, one request
each.

### Row 1: a second load sends no range request, and digests equal

- **Question:** does a second cached source over the same key and database read the whole file
  with no request to the upstream source, and are its bytes the first load's?
- **Threshold:** after the first load the recorder holds 9 requests; after the second it still
  holds 9 (0 sent by the second); the second load's SHA-256 equals the first's and the file's.
  The backbone case: two `createBackbone` loads through `createCachedSource` over the tiny base in
  256-byte pieces, the request count unchanged by the second, both digests the base's.
- **Outcomes:** all hold: claim 11 row 1 reads on tiny files. Any request by the second load: the
  cache misses and the row fails. A digest that differs: the cache stop.

### Row 2: a store aborted partway leaves no entry a later load reads

- **Question:** does an abort planted after 3 of 9 pieces leave no entry, and does the next load
  store the file whole again?
- **Planted abort:** the upstream's `fetch` aborts the read's controller before its 4th request.
- **Threshold:** the first read rejects with `ABORT`; the `pieces` store then holds 3 records and
  the `entries` store none for the key; the next source's load sends 9 requests, digests equal to
  the file, and leaves 9 piece records and an entry of size 70, piece 8.
- **Outcomes:** all hold: row 2 reads. An entry present after the abort, or a later load that sends
  fewer than 9 requests (it read the aborted store's pieces), fails the row; a later load whose
  bytes digest differently is the cache stop.

### Control 11a: one stored byte corrupted is refused on the entry's digest with `SOURCE`

- **How it must fail:** after a whole load writes the entry, the test flips one bit of byte 3 of
  piece 4 in the `pieces` store. A fresh source's whole read must reject with `SOURCE`, its context
  naming the key and index 4; a read of pieces 0 to 3 alone must still resolve to the file's bytes;
  a one-byte read inside piece 4 must reject with `SOURCE`; and the upstream must receive no request
  (the count stays 9). A beside case removes piece 8's record, and a read of the last byte must
  reject with `SOURCE`, context index 8, length 6.
- **A resolved read of piece 4** is the cache stop, not a failed control.

### Control 11b: after the store is cleared, the next load fetches again

- **How it must fail:** both stores cleared after a whole load; the next source's load must send 9
  more requests (18 in all) and digest equal; one more source after it must send none.

### The 0.8B round trip (an observation, its last reading)

- **Instrument:** `tmp/probes/s2-cache/roundtrip.spec.ts` with `global.ts`: the 811,843,520-byte
  `tmp/ref/qwen35/model.gguf` served read-only by `createRangeHandler` on a loopback server, read
  through `HTTPSource` and the cached source in 64 MiB pieces (13 pieces), each load timed with
  `performance.now()` and printed as one JSON line under `--reporter=verbose`.
- **Threshold:** the first load sends 13 requests and digests to the committed `QWEN35_DIGEST`
  (`889ea3b9…`); the reload, a second cached source over a fresh connection in the same page, sends
  0 requests and digests to it too.
- **Outcomes:** both hold: claim 11 reads on the real file, its times and the storage estimate
  recorded as observations, never as bars. A quota refusal (`SOURCE` carrying an IndexedDB `QUOTA`
  cause) records the limit and stops the reading. A digest that differs is the cache stop.

## Claim 12: progress comes through `@orkestrel/emitter`

Instrument: the worktree's `tests/src/core/factories.test.ts` (`createBackbone`) and
`tests/src/core/backbones/Backbone.test.ts` (`generate()`), `src:core` project, Node.

### Row 1: load events never decrease and end at the size exactly once, last

- **Threshold:** over the tiny base read through `createRecordingSource`, more than one read, the
  first at offset 0; the `load` events equal, in order, each read's end and the file's size; their
  bytes sorted ascending equal themselves; exactly one event reports the size, and it is the last;
  the backbone's digest is the base's. An empty file reports exactly `[[0, 0]]`, then `FORMAT`.
- **Outcomes:** all hold: row 1 reads. Any other sequence fails it.

### Row 2: one `token` event per token, before the generator yields it

- **Threshold:** on the tiny hybrid base, strict, a cap of 9: at each yield the recorder already
  holds one event more than the yields before it (`[token, index + 1]`), without a drafter and
  with a scripted drafter that proposes the continuation; the events equal the yielded tokens over
  both generations, and more than one token is yielded. A listener added through `emitter` after
  creation hears every token, and `destroy` leaves `emitter.destroyed` true.
- **Outcomes:** all hold: row 2 reads. An event after its yield reads `index` and fails.

### Row 3: a throwing listener is isolated through the `error` hook

- **Threshold:** a `load` listener that throws: the load completes, the digest is the base's, an
  `embed` returns 16 values, and `error` receives `[failure, 'load']` once per read. A `token`
  listener that throws: the generation yields the tokens and result a backbone with no listener
  yields, and `error` receives `[failure, 'token']` once per token.
- **Outcomes:** all hold: row 3 reads.

### Control 12: the final load event dropped by `mutate.ts`

- **Edit:** `tmp/probes/s2-cache/mutation.md`, `src/core/factories.ts`'s
  `emitter.emit('load', offset + length, size)` made conditional on `offset + length < size`.
- **How it must fail:** the mutated run of `createBackbone > emits one load event after each read`
  exits non-zero with that case failing at its `loads.calls` assertion, read by line in
  `mutation.md.mutated.log`; the restored run exits 0, and the script reports `restored: true` with
  the file's digest proved.

## The checks, each read bare from its journal

Each check passes only on exit 0 read from its own output: the `oxfmt` write over the changed
files, then `format:check`, `lint:check` (0 hits on every case the unit added or touched, no new
`skip`, `skipIf`, or `runIf`), `check`, `test:policy`, the `src:core` and `setup` projects in the
worktree, and the browser tests from the probe folder. `test:guides` reads the edit file
`tmp/units/s2-cache-edits.md`: `patch.ts --plan` resolves every edit, and `mutate.ts` applies it
for one `test:guides` run, which must exit 0, and restores it; the restored run is expected to fail
on the unit's undocumented exports, which is the guide check failing without the rows.
