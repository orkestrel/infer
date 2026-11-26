# qwn-train reading: protocol, fixed before any row exists

Written 2026-11-25, before the rows were generated, sealed, or embedded. `seal.json` carries this
file's SHA-256 digest beside the rows' digest.

## Rows

- **Domains.** Three logical definitions built with `@orkestrel/reason` 0.0.22 (`4d70ea8`), each a
  domain: `berth` (Berth request), `loan` (Loan application), and `shipment` (Shipment release).
  Each holds two rules: `ready` reads two yes-or-no fields, and the verdict rule reads `ready`, a
  third yes-or-no field, and a count that must be at least 1. A fifth field is a number no rule
  reads.
- **Subjects.** Drawn under a seeded `seededRandom` stream of `@orkestrel/contract`, one seed per
  domain (4101, 4102, 4103), 100 aimed at `met` and 100 at `unmet` per domain. An `unmet` subject
  breaks a uniformly drawn non-empty set of the four conditions.
- **Labels.** `reason`'s own `conclusion` of the definition over the subject, `met` or `unmet`. A
  subject whose conclusion is neither, or whose result is not a success, stops the generator.
- **Text.** The definition's authored name, a space, and `@orkestrel/interpret` 0.0.28's
  (`4803f4f`) `renderSubject` of the subject through a `Narrator` over interpret's shipped general
  words (`DEFAULT_LEXICON`) and one `Glossary` per domain written for this probe. No hosted model
  wrote or labelled any row.
- **Seal.** `rows.jsonl` is written and its SHA-256 digest recorded in `seal.json` before any
  feature exists. Every later step refuses rows whose digest differs.

## Reading

- **Base.** Ollama's `qwen3.5:0.8b-q8_0` blob (`889ea3b9…691f`), through `@orkestrel/learn`'s local
  build at `a5ec9d8`, on a `ThreadExecutor` over `createNodeThreadHost()`, strict, limit 128.
- **Depth.** 12: the mean over the row's tokens of the final-normalized state after block 11, an
  attention block. If the features are priced past 45 minutes, depth 6 replaces it before any fit.
- **Held out.** `shipment`, out of every fit: the head's, the penalty choice's, the calibration's,
  and the control's.
- **Head.** `Trainer` over the `berth` and `loan` rows, question a noul "Does the request meet its
  definition?" with target `met`, 5 folds, 1 repeat, penalties 0.01, 0.1, 1, and 10, default seed.
- **Control.** The same rows, settings, and features, with the labels permuted by a seeded
  Fisher-Yates shuffle (seed 4201).
- **Score.** The AUC of each head's calibrated probability of `met` over the 200 `shipment` rows,
  against `reason`'s labels.
- **Interval.** A paired bootstrap of the `shipment` rows, 2,000 resamples under seed 4301, and the
  95% percentile interval of AUC(head) − AUC(control).
- **Pass.** The interval's lower bound is above 0. **Fail.** It is 0 or below: the unit stops and
  reports.
- **Observations, not criteria.** Each head's accuracy at a probability of 0.5, and the features'
  cost a row.
