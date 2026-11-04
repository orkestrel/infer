# Decision model campaign plan

## Goal and exit criterion

Build a lightweight decision model similar to Jev: typed state and a closed candidate set in, a calibrated distribution or score out, with selection or abstention left to the application. It is environment-agnostic, made and trained in TypeScript, strictly typed, and built on the necessary `@orkestrel` packages.

- **Preparation exit, met on 2026-11-03.** The tree holds the fleet shape, every gate passes, the research sits in this folder, and a session can start from § State without reading the delivered files.
- **Campaign exit, proposed for the design round to fix.** One bounded decision task beats its simplest control on an independent held-out evaluation after its own overhead is counted, with a typed contract and a frozen artifact; or the plan records the loss and the next population, per `research/roadmap.md` § Handoff rule.

## Repositories

| Package | URL | Work |
| --- | --- | --- |
| `@orkestrel/learn` | none; a local repository with no remote, and name and folder provisional | every unit |

## State

| Item | Status | Evidence |
| --- | --- | --- |
| Baseline: the delivered tree imported unchanged | done 2026-11-03 | commit `87a6463` |
| Baseline gates at `87a6463` | read 2026-11-03: lint, types, config, guides, `app:core`, build, `app:server`, `setup`, `app:browser`, `src:styles`, `setup:browser`, journey, and distribution pass. Format fails on 21 files, policy on 145 findings, `src:core` on one timeout, and the Study on one deadline. | commit `45455f7` message |
| Absorb: documents, source, ecosystem | done 2026-11-03 | `research/distillate.md`; `research/code.md`; `research/reuse.md` |
| Cleanup: delivered files, gates, re-pins, law repairs | done 2026-11-03 | commit `45455f7` |
| Tree-wide gates at `45455f7` | green 2026-11-03: format, lint, types, build, `npm test` with 819 passed and 2 skipped, Study, distribution | `ledger.md` |
| One review on numbered claims, and its fix round | done 2026-11-03: claims 3 and 8 repaired in `8542fd4`; the re-audit returned one vacuous assertion, repaired in the commit after `8542fd4` under the fix it prescribed | `ledger.md`; the two commits' messages |
| Shipped command tried | done 2026-11-03: the Node study runs and writes a version 2 report, and the readings agree with F2. The browser study runs under the journey suite and was not opened by hand. | the message of the commit after `8542fd4` |
| Policy battery | done 2026-11-03: no consistent winner; `dense+` leads three aggregates, and per-case choice does not matter beyond the best fixed option on the real populations | `research/battery.md` |
| Head-to-head | done 2026-11-03: `dense*` is truly better than `threshold` on fresh data, and no mix improves on `dense*`; the user ruled to carry `dense*` as an override of the lead-arm rule (O12) | `research/headtohead.md` |
| `src` carries `dense*` | done 2026-11-03: the defaults are 2000 epochs at rate 0.1, `yield` is optional with a zero-delay default, and the guide states the log target | the commit after `ff88a31` |
| `app` carries `dense*` | done 2026-11-03: protocol `reason-cost-v3` and result version 3, the log target, the fit's settings, a reused predictor, `formula` removed, `threshold` as the verdict's control, and the disagreement signal. The Node study runs in about 3 s, and its readings agree with F2 (F13). | the commit after `def7cca` |
| Re-pin to the published wave | done 2026-11-03 at the user's ask: `study` moves to `^0.0.10`, which brings `agent` 0.0.35 and `ollama` 0.0.29; `scaffold` was already 0.0.122; no source changed. Format, lint, types, build, `npm test`, Study, and distribution pass. The visit ran past one step that exits 1 on this host (D15). | commits `447ebf5`, `7eae8eb`; `ledger.md` |
| Reading R1 of the design session's first draft | done 2026-11-03: `interpret` is silently wrong on 53.8 and 70.8 percent of 240 cases per writer, against a bar of 2 percent, and a head compiles to a `QuantitativeDefinition` with 0 of 4000 differing across Node and Chromium | `research/seam.md` |
| Next action | the design session holds its first draft against these readings and takes the first task to the user. Write no source under `src` and no model until it sends a design, write no plain rule because its author has to be blind to the corpus, and keep the tree committed and clean (O16, O17). | O16; O17; Q2 |

## Rulings

| Id | Ruling | Source |
| --- | --- | --- |
| O1 | "I want it aligned with orkestrel packages first and then we can rehash it with the other session and we can refine the idea, which is mainly to have an environment agnostic model, made and trained in typescript, fully using all necessary orkestrel packages, mainly a lightweight decision model similar to something like Jev, especially since we are heavy into type strictness." | user, 2026-11-03 |
| O2 | "Nothing about this project is official yet not even the name nor the folder" | user, 2026-11-03 |
| O3 | "All the research is in the learn folder, don't make the other session read any of this into it's context until you are done and it is ready" | user, 2026-11-03 |
| O4 | "codex is out of usage right now but you can use cursor with Grok 4.7 for the absorb, distill, and map" | user, 2026-11-03 |
| O5 | The preparation holds no design round. O1 places refinement of the idea with the other session, so this campaign's blind round is the first chunk of § Sequence. | Orchestrator |
| O6 | Delivered records leave the tree and stay in commit `87a6463`: handbook, manifest, delivery audit, handoff, changelog, verification logs, raw reports, and the feasibility archive. `@orkestrel/scaffold` `.claude/rules/campaign.md` § Content makes a commit the home of a measurement. | Orchestrator |
| O7 | `@orkestrel/reason` and `@orkestrel/worker` move to `devDependencies`, because only the private `app` imports them and published `src` imports `contract` alone. | Orchestrator |
| O8 | `waitForTurn` replaces `waitForDelay(0)` in the fit tests and the Study. It keeps a real event-loop yield and drops the host timer's minimum delay, so neither the Study's bounds nor a test timeout changes. | Orchestrator |
| O9 | "I think worker is something that should be deferred for generative models which most likely won't be one for our decision model but might be for our other session that works with that but not really something we want to chase yet but still understand" | user, 2026-11-03 |
| O10 | "let's push in the 5 policies, I want them to be pushed for choices and decision quality. I want us to see where each might win over the others and if that matters, and especially hoping for one to consistently win over the others so we can choose the best policy." | user, 2026-11-03 |
| O11 | "Let's go with your recommendation, my priority is quality, speed means nothing if it just means being wrong faster. We need quality then we hone for performance, a faster correct response is what I care for. Trim the fat, if `dense+` is truly better than the rest then that is all I'm worried about and measure it against threshold as you said." On the linear policy: "see if there is a mix they might be able to come up with to improve the results or if that is not possible." | user, 2026-11-03 |
| O12 | "Sounds good, I agree with your assessment, update both src and app accordingly, start with src though." This rules Q5: carry `dense*`, with `threshold` as its control and `linear*` for the disagreement signal, as an override of the committed lead-arm rule, which reads `blend`. The raw figures are in `research/headtohead.md`. | user, 2026-11-03 |
| O13 | The study's target floors a duration at 0.05 ms, half of Chromium's coarsened 0.1 ms clock tick, because such a clock can read 0 and the logarithm of 0 is not finite. The head-to-head ran in Node with a floor its readings never reached, so this floor is new and that round did not test it. Its effect is bounded to rows under 0.05 ms, and the smallest row of three Node sessions is 0.77 ms. A browser with a coarser clock would read further under its real cost. | Orchestrator |
| O14 | `inline` and `worker` stay in the study as fixed reference rows, because a regret reading needs both measured routes. `formula` leaves, and `threshold` becomes the verdict's control, as O12 rules. A fixed route that happened to win is hindsight, so it no longer decides the verdict. | Orchestrator |
| O15 | "My agent session is about to finish but I want you both to work together, you have control of the learn folder and the knowledge of everything we have put together here, therefore I want you to be the implementer but the other has all the information about agent and especially quality and performance knowledge that we really need here so it will run with the design, wait for it to let you know when it's time. In the meantime gather the information you need so you can get the agent session up to speed when it tells you it's ready." | user, 2026-11-03 |
| O16 | The `@orkestrel/agent` campaign's session opened the round, carrying the user's word to it: "I mainly want you to be the design and the other to be the implementer, mainly because you have a deep knowledge of the agent package and how LLMs are supposed to work including the judge model, and our conversations and research have all the information about proper design for quality and performance, I'll let the learn session know and to provide you with the information you need." This agrees with O15. It reads this folder directly and edits nothing here; this session keeps the runner lane, tells it before a long or GPU run, and reports results as raw numbers with the host load and what did not run. GPU work runs only on a dedicated daemon, never 11434. | user, through that session, 2026-11-03 |
| O17 | "I really want to see how we can get the reason, interpret, and other orkestrel packages to work with this, and really lean into the reason package and making this model compatible and use it since we have so much that we can build with reason and interpret, see the others like qualifier, program, rater, brief, etc they all would go really well since they are all strictly typed. Even if we're not super fast, I want us to be right as much as possible while still trying to be performant." And: "it doesn't have to be exactly like those models but that is the direction I'm leaning". This moves the campaign off Agent's judge pipeline, and the first task stays the user's. | user, through that session, 2026-11-03 |
| O18 | "1. Sounds like a good start, then we need to get into structured responses. 2. I don't think you need text from me, the messages you make up are fine." So the first task stands: for each field a recipe needs, which number fills it, or ask. There will be no human voice, which every reading states as a limit, since all writers are language models. Structured responses come after this and are not built yet. | user, through that session, 2026-11-03 |
| F1 | Jev means TypeSafe's Jev: state in, structured decisions with calibrated probabilities out, with software keeping the action. The tree's regressor is not that yet: it estimates elapsed milliseconds and has no calibrated probabilities. | `research/distillate.md` § 1 |
| F2 | On every archived holdout, the learned policies pick inline on all 6 workloads and lose to always-inline by their own overhead. The fitted threshold and formula also collapse to inline. No route crossover exists in the measured population. | `research/distillate.md` § 5 |
| F3 | `src/core` carries one scalar output, one optional `tanh` layer, full-batch updates, and no optimizer state. A wider network, a minibatch, or a classification loss has no path in it. | `research/code.md` § 2 |
| F4 | The worker route loses on this workload at every measured size, because each subject's result costs about as much to copy and check as to compute, so splitting the work saves less than moving it costs. The ratio to inline falls with size and flattens near 1.7 at the 512 by 48 bound, with no crossover inside the bound. A worker pays when compute is heavy against its message. | commit message after `7e8b400` |
| F5 | A decision's cost in `predictCosts` is almost all rebuilding the predictor: 90 µs of 95 for linear and 207 µs of 219 for dense. A reused predictor predicts both routes in 6.2 and 7.8 µs. The study's timing region charges the rebuild on every decision. | commit message after `7e8b400` |
| F6 | `subjects × factors` is a weak size measure for this workload, and small rows mostly measure the input guard. The guard scales with factors alone and took 1.99 ms of 2.17 ms inline at 8 subjects and 24 factors. The study's 192-unit row took longer than its 512-unit row. | commit message after `7e8b400` |
| F7 | No policy wins consistently on the battery. `dense+` comes closest, outside the band on 3 of 18 real cells, all `membership` extrapolate, and within it on all nine real interpolate cells. | `research/battery.md` § Ruling |
| F8 | Every arm fails hard outside its training range, and none can refuse. | `research/battery.md` § Findings for the design round |
| F9 | The regressors' `log1p` target is not scale-free: `dense+` reads 16.8 on real cells in microseconds and 58.8 in milliseconds. | `research/battery.md` § Findings for the design round |
| F10 | `dense*`, with a natural-log target and 2000 epochs at rate 0.1, is truly better than `threshold` on fresh sessions and new populations, within and past the training range. A log target chooses identically in milliseconds and microseconds on 2910 real test cells. | `research/headtohead.md` § Ruling against `threshold` |
| F11 | No mix improves on `dense*`. `residual` ties it by trading populations, and `blend` and the fallback to `threshold` are worse. This reading is post hoc. | `research/headtohead.md` § Post-hoc comparisons with `dense*` |
| F12 | Disagreement between `linear*` and `dense*` flags less accurate decisions within range on all four populations, 73.8 against 96.2 pooled. Past range its direction splits: it flags `dense*`'s failures on `membership` and its successes on `sorting` and `topk`. It can inform a refusal, and it cannot pick the winner. | `research/headtohead.md` § Whether the model knows when it does not know |
| F13 | The application's own task cannot show the edge F10 measured. In 3 of 3 Node sessions at protocol v3, inline is fastest on all 6 held-out workloads, `threshold` fits a fixed inline rule, `dense*` and `linear*` route all 6 correctly with no dispute, and `threshold` wins the comparison by decision overhead alone: regret 0.0 percent against 0.3 for `dense*`. The page says so in those words, and it recommends no policy on that reading. This confirms F2 under the new fit, and it makes Q2 the next thing that can move the result. | the message of the commit after `def7cca` |
| F14 | A fit repeats itself byte for byte on one host, and differs across hosts. `Math.tanh`, `exp`, `log`, and `log1p` differ by up to 2 ulps between Node 26 and Chromium 156, so 55 of 57 dense coefficients differ when fit on each, and a frozen dense artifact's predictions differ on 17 percent of inputs by at most 1.8e-15. No route choice flipped on 24576 workloads, and a stored probability would not match byte for byte. Firefox and WebKit are unread. | `research/hosts.md` |
| F15 | The gradient is about 15 percent of a dense fitting epoch on Node. Validating and cloning the artifact each epoch is about 55 percent, and a 6-coefficient linear fit costs half as much as a 57-coefficient dense one. | `research/hosts.md` |
| F16 | First memory reading, Node only: a retained 57-parameter `Regressor` is 6260 B, and that fit peaks 41.6 and 47.0 MB of heap over its settled start in two runs. Validate plus clone costs about 7 µs a parameter at 57 and 1.6 at 4225. | `research/hosts.md` |
| F17 | Today's `interpret` silently fills wrong values on 53.8 and 70.8 percent of 240 written cases per voice, and about 33 percent on the cleanest subset. Much of it is plain defects: a dead multi-word alias, a word before a period losing its anchor, direction-blind distance, leftover numbers filling fields, and a one-axis recipe match. Both voices are language models and write digits. | `research/seam.md` |
| F18 | A binned head compiles to a `QuantitativeDefinition`, and `groups[0].value` matched a direct sum and matched across Node and Chromium on 4000 of 4000. `result.value` rounds to 4 decimals by default. A factor without `required` reads a missing or unknown input as evidence of 0, and reports success. | `research/seam.md` |

## Decisions

Each is the user's. The recommendation is the Orchestrator's.

| Id | Decision | Recommendation |
| --- | --- | --- |
| Q1 | The package name and the folder. | Decide after the design round fixes the first task, and check the name with `scaffold surface`. `learn` stays until then. |
| Q2 | The first decision task. The research names execution placement, and F2 shows that population has no decision to learn. | Take a task with a real decision population. `@orkestrel/agent`'s `JudgeInterface` is the published seam a local learned judge implements (`research/reuse.md`), and that campaign's session knows which of its decisions are bounded. |
| Q5 | Ruled by O12. Which arm carries into the design round. The committed lead-arm rule reads `blend`, better within range only, by a chain that never compares it with `dense*`. | Carry `dense*`, with `threshold` as its control, and record this as an override of the lead-arm rule. It is the simplest arm that is truly better than `threshold`, clearing regret and accuracy past range, and the post-hoc reading finds `blend` no better on regret and less accurate. Its lead over `linear*` rests on `sorting` and `topk`, so the choice is a bet that real decisions resemble them; the design round tests that on the first real task. `linear*` stays as a steadier reference and supplies the disagreement signal. |
| Q3 | Whether the cost experiment and its visual study stay. They hold the private `app/` tree, the eight scaffold-planned development packages with no import, and `src/styles`, a study stylesheet the package publishes as `./styles`. | Keep the experiment until Q2 is ruled, as the only consumer of the learner. Then drop or shrink it, and stop publishing `./styles` whichever way it goes. |
| Q4 | Ruled by O11. How to act on the battery, which names no consistent winner (F7). | Carry `dense+` as the lead learned candidate and `threshold` as its required control, without shipping either. Run one more pre-registered round on the same battery that adds what F8 and F9 show is missing: a scale-free target and a refusal outside the training range that falls back to the fitted `threshold`. Keep it only if it passes the committed consistent-winner rule. |

## Deferred

| Id | Item | Reopen when |
| --- | --- | --- |
| D1 | A real route crossover across independent sessions, with no artificial delay | Q2 keeps execution placement as a task |
| D2 | Compact tree ensembles | a decision population is informative; the research ranks trees first after the MLP |
| D3 | Calibrated deferral: separate train, development, calibration, and test populations, plus refusal on an unsupported task, feature range, or host | the first task has probabilities to calibrate |
| D4 | A generic candidate API in `types.ts` | one real second consumer has useful held-out outcomes |
| D5 | A local judge adapter over `JudgeInterface` | a task is actually trained for it; a structural match is not semantic compatibility |
| D6 | A semantic artifact identity binding task, features, labels, weights, calibration, and refusal | the first judge or task identity needs it |
| D7 | Language models, a frozen encoder, or distillation | representative data addresses the historical classifier's vocabulary failures, and cheap features plateau |
| D8 | GPU, WASM, ONNX, Transformers.js, or a native backend | a measured whole-batch advantage, including initialization and transfers |
| D9 | Mirrored tests for `RegressionFit`, `CostStudy`, `CostSession`, `CostCommand`, and the browser executors, which integration suites cover today | the design round retains the module |
| D10 | `@types/node` major 24 against the registry's major 26, which `scaffold audit` reports as a question | a change to `engines` or a scaffold floor |
| D11 | Two moderate `npm audit` findings, read and left unrouted by the cleanup | the next dependency visit |
| D12 | Closed by the commit after `def7cca`: `CostStudy.#yield` awaits `yieldRegressionTurn`. | never |
| D13 | `scaffold audit` reports `guides/probe.md`, `guides/scaffold.md`, and `guides/study.md` as different from scaffold 0.0.122's hosted copies, because `scaffold catalog` fetched them from upstream. `guides/study.md` can name surface the installed `@orkestrel/study` 0.0.9 lacks, so read installed declarations before relying on it. | the next scaffold release; rerun `scaffold catalog` then |
| D14 | The study's decision overhead reads cold. `linear` is graded first and reads about 30 µs a decision against 17 for `dense`, the reverse of the head-to-head's warm 6.0 and 8.2. No warm-up decision runs before the timers, and no run has isolated this by swapping the order. | performance tuning, which follows the design round |
| D15 | On this host `scaffold overwrite` exits 1 and `scaffold audit` cannot exit 0, because the `typescript` and `playwright` version reads time out; `curl` read their records at 15.9 MB in 11.6 s and 17.0 MB in 10.5 s. Versions then resolve from the distributed floors. Both pins equal the registry's release, the second overwrite wrote nothing, audit reads no drift, and the visit resumed with `--from verify`. Nothing here edits scaffold. | the next scaffold release, or a visit whose reads complete |
| D16 | R1's corpus, and the extra cells' recipes, cases, and messages, stay out of this repository so the plain rule's author stays blind to them. | that author has finished and every cell has read; then retain them in `research/seam/` |

## Sequence

1. **Design round.** The `@orkestrel/agent` campaign's session runs it from `designs/brief.md` when it says it is ready (O15), with the user's Q1 to Q3 open. Rule on the first task, its typed contract, the artifact shape, the held-out gate written before any data, and package placement.
2. **Types.** Write the contract in `src/core/types.ts` for the ruled task, reconciling it with `JudgeInterface` per `research/reuse.md`.
3. **Implement and gate.** Build the smallest fitting and calibration path the task needs, on `contract`, and hold it to the gate written in chunk 1.
4. **Evaluate.** Drive it through `@orkestrel/study` against the deterministic control.

Constraints that bind every chunk are in `research/distillate.md` § 6: no claim of calibrated probabilities, language understanding, live scheduling gain, or cross-host transfer without its evidence, and no manufactured crossover.
