# learn: compressed GGUF files (`ROADMAP.md` item 3)

## Goal

`@orkestrel/learn` reads compressed GGUF files, `Q8_0` and the 4-bit formats Ollama ships for the fleet's `qwen3.5:*-q4` tags, in `src/core`, on any host.

## Exit criterion

Learn loads Ollama's own files and agrees with Ollama on them, as `guides/learn.md` § Agreement with Ollama reads agreement: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

## Repositories

- **`@orkestrel/learn`:** this repository, with no remote.
- **`@orkestrel/train`:** its own repository beside this one, with no remote. It follows learn by tarball pin.
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the canon.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-debrief` governs the close.

## Before item 3's design round

Item 2's debrief (`.orkestrel/debrief.md`) carries these into item 3. Each runs as its own unit.

1. **Promote the agreement instrument** (debrief D39). Item 2's agreement reading settled its exit criterion from scratch tools. Move them into the tracked Study bundle under `studies/generation/` and cases under `tests/studies/`: the forced reader, the seal and supplement builders, the merged-entry rule, the daemon preparation and run cases, and the two Modelfiles. Move both profiles' Ollama `store` out of scratch, and record the daemon's CPU-only setting in tracked code: `GGML_VK_VISIBLE_DEVICES=-1` beside `CUDA_VISIBLE_DEVICES=-1`, checked by `/api/ps` reading `size_vram` 0. `ROADMAP.md` item 15 owns the set digest's repair.
2. **Move the isolated-page harness** into `tests/setupServer.ts`, binding through `@orkestrel/test/server`'s `createLoopback` and bundling through the declared Vite (debrief D27).
3. **Give the missing seams their seams** (debrief D23):
   - the speed bar's comparison as a function a planted reading drives;
   - a positive control for the Node worker-leak instrument;
   - a reference with one entry per token (llama.cpp's command line or `llama-server /tokenize`), which proves learn's token ids against Ollama's and lets the non-ASCII stratum reach its floor.
4. **Move `HTTPSource` into `src/core`** (debrief D29), as its own reviewed unit. It isn't item 3's design work. First, type-check `src/browser/sources/HTTPSource.ts` under `configs/src/tsconfig.core.json`.

## Open design questions

- **Sealed sets:** whether item 3 reads fresh sets or reuses item 2's, which learn has already answered. `tenets.md` asks for a set "sealed before learn answers it".
- **Study's replay:** `@orkestrel/study`'s keyed replay is too slow at 336 trials (`ROADMAP.md` item 15). Item 2 read learn against the recording directly instead.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Template | The admitted feature list (`guides/learn.md` § Chat templates) | A file the campaign adopts uses a refused feature. Item 3 adopts Ollama's own files, so the absorb round reads their template metadata first. |
| Agreement | One repair round, then a design question | A planted control passes, or a stratum falls short of its decisive floor |

Item 3's design round sets the claims, the release bar, and the other seams' stops.

## Deferred

Each item is owned by learn unless named.

| Item | Trigger |
| --- | --- |
| A direct speed benchmark against llama.cpp and Ollama on the same file, held back by the user's direction of 2026-11-21 | `ROADMAP.md` items 3 and 5 |
| Keeping BF16 weights in memory instead of widening them to F32; decode is memory-bandwidth bound, so this halves the bytes each token reads | `ROADMAP.md` item 3 (compressed files) or item 5 (full strength) |

`guides/learn.md` § Deferred and limits holds the rest of item 2's deferrals, each with its trigger.

## Practices

Learn's practices from item 2's debrief, under the user's ranking of the agent session's lane runs first, until scaffold carries them:
- **Briefs:** every brief starts from scaffold's brief template, carries its role charter's Do, Refuse, and Return lines, and passes `brief.ts --check` before it launches.
- **Writes:** a unit writes a file only through the harness's file-edit tool or a command its brief names, never through a shell redirection, heredoc, `sed -i`, or inline interpreter; no `python`, `python3`, or `py`.
- **Solo tickets:** while any session's solo ticket holds the lane, start no test, build, check, or model work; file reads and edits, read-only `git`, and the lane's status may run.
- **Waiting:** run a lane ticket as a background command with a timeout that covers its queue and its cap, and wait for its notice; never sleep or poll.
- **Isolation:** a unit that runs the browser project or a Study runs in the shared checkout, never in a worktree with a linked `node_modules`.
- **Folds:** tag every commit a record cites before a worktree's branch goes.

## `ROADMAP.md` items item 3 meets

- **Item 15:** item 3's agreement reading is the next sealed read, so it takes the set's digest from `@orkestrel/study`.
- **Item 10:** a dequantizing kernel may need to write a typed array its caller passed in; if a unit shows that need, it goes to the user before the unit builds it.
- **Item 8:** only if a unit edits `FileSource.read`; the `HTTPSource` move doesn't.

## Sequence

1. The carried units: `HTTPSource` (4) and the seams (3) first. The agreement instrument (1) follows once learn re-pins `@orkestrel/study` and `@orkestrel/ollama` to their releases for `@orkestrel/agent` 0.0.49, so no install changes `node_modules` under it. Then the isolated-page harness (2).
2. Item 3's absorb and design rounds. The absorb's reading runs beside the carried units, since it writes nothing.

## State

- **2026-11-21.**
  - `ROADMAP.md` item 2 closed (`02a6fd9`, `ef0d1fc`, and `e670dcd`); train followed with no source change.
  - Item 2's debrief is `.orkestrel/debrief.md`. It stays open until the scaffold session lands its scaffold rows, on the user's word; the scaffold session was told on 2026-11-21 and holds until then.
  - Learn paused so that the agent session's lane runs come first.
- **2026-11-22.**
  - **The user ruled, through the agent session:** learn resumes and starts item 3, re-pinning to `@orkestrel/agent` 0.0.49 when the registry serves it. The scaffold rows aren't landed yet, so § Practices binds learn's units meanwhile.
  - **Re-pins:** `@orkestrel/agent` to `^0.0.49` in learn and train when the agent session reports it served; `@orkestrel/ollama` and `@orkestrel/study` after their re-releases, on the agent session's second message. Learn uses no Ledger API, so 0.0.49's Ledger changes don't reach it.
  - **Lane:** ordinary tickets in queue order; no solo ticket or daemon until item 3's agreement reading, whose window the agent session fits.
- **Next action:** the `HTTPSource` unit's type check under core, then its brief and dispatch, beside item 3's absorb reading.
