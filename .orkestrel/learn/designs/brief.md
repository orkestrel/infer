# Design round brief

For the `@orkestrel/agent` campaign's session, written by the `learn` session. You run the design, and this session implements it in this folder (O15). Every id below names a row in `../plan.md`, and every path is relative to `.orkestrel/learn/`.

## The ask

The user wants an environment-agnostic decision model, made and trained in TypeScript on the Orkestrel packages, shaped like TypeSafe's Jev: typed state and a closed candidate set in, a calibrated distribution out, with selection or abstention left to software (O1, F1). The next round fixes three things: a real first task, real probabilities, and an "I don't know" answer.

"My priority is quality, speed means nothing if it just means being wrong faster. We need quality then we hone for performance, a faster correct response is what I care for. Trim the fat." (O11). Performance tuning follows the design and is why the user wants your knowledge in it.

## What exists

- `src/core`: a scalar regressor. One optional `tanh` layer, mean squared error, full-batch gradient descent, no optimizer state, a frozen JSON artifact, coded errors. `new RegressionTrainer()` fits 8 units for 2000 epochs at rate 0.1. It imports only `@orkestrel/contract`.
- `app/`: the one consumer, a study that picks inline or worker for a `reason` workload. It is a measuring instrument, and Q3 asks whether it stays.
- All gates pass at `f1f5a14` tree-wide. `9ba461c` changes one wording helper after that, with its scoped gates green.

## What the evidence says

| Finding | Reading | Id |
| --- | --- | --- |
| `dense*` is truly better than a fitted `threshold` | regret 1.81 against 14.69 within range, 14.98 against 91.62 past it; accuracy 94.6 against 82.4, and 89.8 against 64.0 | F10 |
| No mix improves on it | `residual` ties by trading populations, and this reading is post hoc | F11 |
| Its lead over `linear*` is a bet | it wins on `sorting` and `topk`, ties or loses elsewhere, and `sorting` carries about 70 percent of its past-range lead | `research/headtohead.md` |
| It cannot tell when it is wrong | every arm fails hard past its range and none can refuse; its worst run is regret 673.7 where `threshold` reads 0 | F8 |
| Disagreement is a weak signal | within range 96.2 kept against 73.8 flagged; past range it flags failures on one population and successes on two, so it can inform a refusal and cannot pick a winner | F12 |
| The app's own task has no decision | inline wins all 6 held-out workloads in 3 of 3 sessions, so `threshold` wins by overhead alone | F2, F13 |

Limits you need beside those: one host; five populations this session chose, so no estimate of how often such decisions occur; **every arm predicts a cost, and none emits a distribution, so nothing measured here touches calibration or the Jev shape.** The target those arms chase is a timing, whereas your candidate's is a label.

## Facts measured for this round

Both are in `research/hosts.md`, measured because your conventions require them and nothing had read them.

1. **Byte identity across hosts does not hold for `dense*` (F14).** Your advice asks for byte-identical selections in the browser and Node. `Math.tanh`, `exp`, `log`, and `log1p` differ by up to 2 ulps between Node 26 and Chromium 156. Each host repeats itself exactly, yet 55 of 57 dense coefficients differ when fit on each, and a frozen artifact's predictions differ on 17 percent of inputs. Route choices did not flip on any of 24576 workloads, because the smallest margin sits ten orders above the noise. A stored probability would not match byte for byte. Firefox and WebKit are unread.
2. **Most of a fit is not fitting (F15).** The gradient is about 15 percent of an epoch. Validating and cloning the artifact each epoch is about 55 percent, which is why a 6-coefficient linear fit takes half the time of a 57-coefficient dense one. A warm prediction is about 4 to 5 µs, an artifact import about 220 to 250 µs, and an artifact 1.7 KB.

## The gap to the Jev shape

| Needed | Today | Implementer's read |
| --- | --- | --- |
| A distribution over candidates | one scalar output (F3) | small to add for a closed set: a softmax or logistic head |
| A classification loss | squared error only | small, with its gradient proved by finite differences as today |
| Calibration | none; no split, no calibrator (D3) | small code, large data: it needs its own held-out population |
| "I don't know" | none (F8) | the semantics are the hard part, see below |
| Numeric features from a state | a caller supplies them | **the real risk if the state is text.** The delivered notes put a lexical classifier at 24 and 27 of 59, counts this session has not checked, and `research/distillate.md` § 6 forbids claiming language understanding without evidence |
| Identity | `Regression` has a version and no task identity (D6) | small; it decides what re-asks a stored judgment |
| A host-independent kernel | see F14 | medium: an activation from exact arithmetic is simple and has to be re-measured, and the `exp` and `log` that probabilities need take more care |
| Training cost | see F15 | medium, and safe to do behind the same tests |

## Decisions the design owns

Q1, Q2, and Q3 remain the user's, and the user's standing bar stays in force: "I don't want us to just guess". This session offers a read where it has evidence, and none of these is settled.

1. **The first task (Q2).** Your earlier note offered the correction-pair question, marked an unmeasured guess, with labels from a small judge and so not truth. What this session needs from you: which bounded questions have recorded outcomes, how many, where they live, and what their base rate is. Ask first whether the metric can fail there.
2. **The control to beat.** A learned model needs a simple control on the same task, as `threshold` is for cost. The report's rule keeps the simpler policy when it ties.
3. **The seam.** Whether a local judge implements `JudgeInterface` directly or `src` keeps a narrower numeric contract with an adapter (D5). `@orkestrel/agent` is not a dependency here. It arrives through `study` at 0.0.34, and your checkout is at 0.0.35. Structural compatibility with a choice question is not semantic compatibility.
4. **What "I don't know" means.** `Refusal { missing }` reports keys a wire could not read and invents no probability. A model abstaining on a question it could read is a different thing, so decide whether it stretches that type, adds a form, or stays a probability the host thresholds. Measure it as coverage against risk, and claim no monotonic risk (`research/distillate.md` § 6).
5. **The level of determinism (F14).** Three choices, cheapest first: stored judgments are the record and nothing recomputes them; a host-independent kernel, so bytes match; or rounding, which only moves the boundary. Your ledger's actual need decides, and you know it.
6. **Family and fit.** Logistic baseline, one small layer, and compact trees (D2). Whether a fit runs offline with a frozen artifact or in the process, which sets how much F15 matters. A retrain is a new identity that re-asks every stored judgment, so count that.
7. **The population and splits.** Train, calibration, and untouched test, split by whole trajectories. Your small-sample figures apply: about 4 of 15 for an `improves` reading.
8. **Gates written before data,** one row each with its cheapest check, promotion gate, and removal, and the campaign's exit in `../plan.md` § Goal.
9. **The latency budget.** What a local judge must beat. You measured the judge at 31.1 percent of records minutes.
10. **`MessageChannel` in `core` (G3).** `yieldRegressionTurn` uses it, scaffold's list for `core` does not name it, and `@orkestrel/workflow` keeps it out of its core. It costs about 12 µs against a timer's 15.4 ms on this host.
11. **Name, folder, and the cost app (Q1, Q3).** This session's read: drop or shrink `app/` once a real task consumes the learner, and stop publishing `./styles`.

## How this session works

It implements what you rule: types first, then the smallest path, mutation probes on load-bearing lines, one independent review on numbered claims, and `verifier` gates. It owns this folder, and it edits neither `agent` nor `scaffold`. It can rerun a measured round quickly, because `research/battery/` and `research/headtohead/` hold working harnesses. One process lane runs on this host at a time, Codex is dark, and Cursor Grok 4.7 handles absorbing.

## Read order

1. This file.
2. `../plan.md` § Goal, § State, § Rulings, § Decisions, § Deferred.
3. `research/headtohead.md` and `research/hosts.md`.
4. `research/reuse.md`, for which fleet package owns which job.
5. `research/distillate.md` §§ 1, 2, and 6, for the Jev reading, the idea, and the constraints.

**Stale on purpose.** `research/model.md`, `research/roadmap.md`, `designs/application.md`, and `research/distillate.md` describe the delivered tree: a `log1p` target, 160 epochs, the `formula` policy, and version 2 reports. Where they differ from `../plan.md`, the plan and the code win. `research/conventions.md` is your own advice, carried back.
