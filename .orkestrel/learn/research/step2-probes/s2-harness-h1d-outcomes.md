# s2-harness H1d: outcomes, fixed before the run

The `opus` unit `s2-harness` wrote this on 2026-11-30, after H1's stop and before H1d runs. H1d is
an investigation, not a claim. It answers whether the graphics readback that failed in H1 follows
the launcher or the file's size. No arm is a timing claim, and nothing in the built harness changes
for it.

## The instrument

- **The probe:** `tmp/probes/s2-harness/h1d.test.ts` in the worktree, run as one ordinary heavy
  ticket in the worktree's `probe` project with `--reporter=verbose`.
- **Printing:** every reading prints as it lands, each line prefixed `H1d`. That covers each page's
  adapter (vendor, architecture, fallback), `crossOriginIsolated`, the workers started, and each
  call's time. For the subset reads it covers the load and read times, the scenario count, and the
  digest, or the error's first lines.
- **Arm A, the tiny bases in the harness page:** `openHarnessPage` as built, with `@orkestrel/browser`
  and the switch. It calls `readPageHost`, then runs `FORWARD_PREDICT_CASES` through
  `buildPredictForwardCase` and `createGraphicsForward`, as `src:browser`'s graphics case does, each
  case's output read through `checkPassOutput` against that case's bound.
- **Arm B, the real file in a Playwright page:** the same document,
  `tests/services/ollama/fixtures/harness.html`, served by a Vite server with `openHarnessPage`'s
  settings. The page is opened by `playwright`'s own `chromium.launch` with the launch options
  `resolveBrowser(resolvePinnedBrowser(), …)` returns, `headless: true`, and
  `--force_high_performance_gpu` added to its arguments. It calls `readPageHost`, then
  `readPageAgreement` over the control subset (25 scenarios) on the 0.8B file, served by
  `serveModelFile`.
- **Arm C, the real file in the harness page:** H1's failing call again, `readPageAgreement` over the
  control subset in the page `openHarnessPage` opens, after `readPageHost`. It is the reference, and
  must fail as H1 did.

## The two launchers, read from the installed source before the run

- **The executable:** both launchers start the same file, the path `resolveBrowser` returns for the
  pinned managed Chromium (its `launchOptions.executablePath`). The probe prints the path it passed.
  Playwright, given `executablePath`, starts that file rather than its headless shell. `Browser`,
  given `executable`, skips discovery and starts that file.
- **`@orkestrel/browser`'s switches**
  (`node_modules/@orkestrel/browser/dist/src/server/index.js` lines 50-59 and 682-697): the caller's
  `--force_high_performance_gpu`, then `--remote-debugging-port=0`, `--no-first-run`,
  `--no-default-browser-check`, `--disable-sync`, `--disable-features=msImplicitSignin`,
  `--headless=new`, and `--user-data-dir=<temporary profile>`. It passes no `--no-sandbox` and no
  `--enable-unsafe-swiftshader`.
- **Playwright's switches** (`node_modules/playwright-core/lib/coreBundle.js` lines 36577-36625 and
  45178-45188):
  - its `chromiumSwitches` list, among them `--enable-unsafe-swiftshader`, `--disable-features=`
    with its own list, `--disable-background-timer-throttling`, and
    `--disable-renderer-backgrounding`, and no `--disable-gpu`;
  - then, headless, `--headless`, `--hide-scrollbars`, `--mute-audio`, and `--blink-settings=…`;
  - then `--no-sandbox` (no `chromiumSandbox`);
  - then the caller's arguments, `--force_high_performance_gpu` here, and a pipe for its own
    connection.
- **What differs** (an observation; H1d does not test which difference matters): the headless form
  (`--headless=new` against `--headless`), the sandbox (on against `--no-sandbox`),
  `--enable-unsafe-swiftshader`, and the background throttling switches.

## The outcomes

| # | Reading | Consequence |
| --- | --- | --- |
| 1 | **A maps and B maps, C fails:** every A case's output is within its bound, with no throw; B returns 25 scenarios under the 0.8B digest; C throws. | The failure follows the launcher at the real file's size. Report it; the route goes to review with the evidence. |
| 2 | **A fails:** any A case throws, or reads past its bound. | The launcher's device path fails at any size. Report it. |
| 3 | **B fails too:** B throws, or returns otherwise than 25 scenarios under the digest. | The failure follows the file or the page document, not the launcher. Report it. |
| 4 | **Any other reading,** C mapping among them. | Report it as read. |

An outcome reads from the printed lines, never from the test's exit code alone. Each arm's
assertion only guards that its reading arrived, and C's asserts that it failed.

## Not claimed

No arm's time is a timing claim, and no outcome here changes a threshold of
`.orkestrel/learn/research/step2-probes/s2-harness-outcomes.md`. H1 stays read as a stop.
