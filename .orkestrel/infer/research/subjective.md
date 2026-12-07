# Subjective training, and outside data into our datasets

> **Status note (2026-12-07):** User `2026-11-25` provenance ruling stands; `SchemaMask`, `FinQA` (`train #6`), provenance/dedup/13-gram helpers, and `Wave 3A`/`3B` (`train #7` local `judge` + `ORPO`/`SimPO`) closed by `train@0.0.7`. Track B retains `TAT-QA` fallback, `HelpSteer3`, streaming CSV/NDJSON/lineage reporting, `Confident Learning`, and public order-swap/length-bias helper evaluation. (`@orkestrel/interpret` items excluded from Track B.)

Read on 2026-11-25, at the user's direction: "I would also like you to look into the subjective training as well, how would it work with what we have? … And can we also use what we have on stuff outside our ecosystem to absorb, distill, and map and create improved and cleaned datasets to train on?" Two read-only lanes and a consultation (Claude Fable 5.2, read-only). Nothing was run or built.

**The user's rulings, 2026-11-25:** the recommendations on both decisions stand. **Provenance:** no row whose text or label a hosted model wrote (Anthropic, OpenAI, Google, xAI) enters a fit, and no head or adapter fit on such rows is published. **The outside dataset:** FinQA first, TAT-QA as its fallback, as a probe. "All of this stuff comes after learn and train are fully completed as planned, not now, so keep proper records about this work."

What the fits hold today: the 2,770 base rows are public dialogue text whose labels are where an Opus and an Astra lane agreed, the added rows were labelled by Haiku passes, and 1,133 rows were drafted by an agent lane (`narrate.md`; the retired decision campaign's record in git). So the rule covers every row of the decision heads as they stand, and those heads stay internal and unpublished.

## The answer

**Verdict.** For this pair, "direct, concise, efficient, effective" are rules a script can check, so they belong to the objective work already planned and need no subjective training. Only "which of two right, short sentences reads better" is a judgment. It stays closed until the user asks, and it is added as a separate scoring head, then a separate adapter file, so the objective reading can't move. Outside data comes in with reason as the checker. Rows a hosted model wrote stay out of every fit from today.

Terms: a *head* is a small classifier read from the frozen model's internal features. An *adapter* is a small file of weight changes loaded beside the base model. A *sealed set* is a test set fixed by digest before any model answers it. *Read-back* extracts the verdict and values from a written sentence and compares them with reason's result. A *hosted model* is one reached through Anthropic's, OpenAI's, Google's, or xAI's service. Hours are estimates; no measurement stands behind them.

## The unknown: which of the user's words a rule can measure

| Word | Kind | The check |
| --- | --- | --- |
| correct, accurate | rule | read-back gives reason's verdict, each value, and the cause |
| effective | rule | the share of sealed records with all of those right |
| concise | rule | length against interpret's one-sentence rendering of the same result (`renderAccount`, `line` detail); each value stated once |
| direct | rule | the verdict stands in the opening sentence; no word from a fixed hedge list; no question returned where reason decided |
| efficient | rule | tokens written and time per answer |
| clear | rule in part | a second reader recovers the verdict, values, and cause from the text alone; which of two texts that pass every rule reads better is the one judgment |

## 1. How subjective training would work with what the fleet holds

The stages run in order of price. `rules`, `pick`, and `fit` are objective and deliver the user's words; `judge` and `prefer` are the subjective part.

| Stage | Data | Method | Measure | Guard on the objective sealed read | Price |
| --- | --- | --- | --- | --- | --- |
| `rules` | reason's generated records and interpret's statements | no training; the rule checks in the preceding table | pass rate per rule on the sealed set | it is the objective read | about 1 h, inside the headroom reading (`plan.md:61`) |
| `pick` | the same records | learn's seeded sampler draws a few drafts; keep the shortest that passes read-back | the sealed score as the draft count grows | reason is the checker; stop when the sealed score stops rising | about 3 h probe, after item 4 gives Qwen3.5 generation |
| `fit` | `pick`'s kept drafts | train item 2's adapter, fitted on them | item 2's sealed read with a shuffled-label control | item 2's own close | one arm inside item 2 |
| `judge` | a person's blind choices between two rule-passing texts, both orders | train's `Trainer` with a `choice` question on frozen features | agreement with held-out labels, flips under order swap, score against length, bootstrap interval | a head scores and writes nothing | about 8 h, plus 2 to 3 h of a person's labelling |
| `prefer` | pairs where both texts pass every rule | a preference loss that needs no second model (ORPO or SimPO), over item 2's backward pass, in its own adapter file | `judge`, plus a person's spot check | base against adapter on the same sealed rows, pass and fail conditions committed before the run (`quality.md:52`); removing the file restores the base | about 2 days after item 2; evidence at 0.5 to 4B is thin (outside report § 1) |

`rules` needs four checks added to the headroom reading's protocol and nothing built. It uses the probe's digit read-back, which held 991 of 1,000 sentences (`narrate.md:73`).

## 2. What else is needed

| Piece | Owner | Trigger | Price | Status |
| --- | --- | --- | --- | --- |
| Folds that keep a row `group` together | train | the first set with paired rows or a held-out domain | 4 h | planned (`plan.md:62`) |
| Paired base-against-candidate interval, promoted from the untracked probe | train | item 4's decision read (`plan.md:48`) | 3 h | implied, unbuilt |
| Read-back that sees polarity, swapped values, and a lost label | interpret | `pick`, or item 2's task score | 6 h | planned; its trigger line is stale (see 6) |
| Provenance line per row: source, licence, generator, date, digest, in a file beside the rows | train's leaves; the licence allowlist stays in the consumer (`AGENTS.md:68`) | the first outside row | 2 h probe, 5 h promoted | missing |
| Exact and near-duplicate check, and a 13-word overlap check against the sealed set | train, beside the folds | the first outside row, or generated rows in a sealed read | 5 h | missing |
| `score`, backward pass, adapters, adapter loading | learn and train | train item 2, learn item 6 | their items | planned |
| Order-swap and length-bias sweep | probe first, then train | `judge` | 3 h | missing |
| A person's rewrite as a record | agent (its roadmap item 25) | agent's own | agent's | planned there |

Refused: a dataset package before a second consumer imports one (`orchestration.md:123`); any Python toolkit; a crawler; label-error finding until labels come from somewhere other than reason; a hosted model as a judge whose scores train anything.

## 3. What in the ecosystem helps

- **reason, qualifier, rater, program:** the checker and the label source: verdict, value, cause, with the working.
- **interpret:** writes the reference statement and its shortest form. Its lexicon and glossary change wording by rule, with no training. Its forward pipeline is the base for read-back.
- **contract:** the strict door for outside rows, the seeded subject generator, and the canonical text a duplicate key needs.
- **study:** sealed sets, blind label lanes with planted controls, agreement and kappa, and a history of sealed readings.
- **train and learn:** heads, folds, calibration, the seeded sampler, and later adapters.
- **agent:** judgments as rows, and a person's corrections as judgments.
- **csv, ndjson, html, markdown, msg, browser:** readers. **database, workspace, table:** storage and a review grid. **queue, worker, workflow, supervisor:** many rows, and a task parked until a person answers.
- **ollama:** a local teacher with a schema-bound reply.

The fleet must not become a labelling platform, a crawler, a licence authority, or a preference-training stack. Learn and train import none of reason, interpret, qualifier, or rater; they meet through rows and text (`tenets.md:27`, `narrate.md:80`). The pipeline is consumer code outside the packages until a second consumer needs it.

## 4. What outside is worth taking

| Take | As | Licence | Reason |
| --- | --- | --- | --- |
| Keep-only-checked-answers fine-tuning; best of a few drafts | method | papers | reason is the checker they need |
| Both-orders judging, length regression, bootstrap intervals, 13-word overlap, MinHash | method | papers | plain statistics in TypeScript, no package |
| Code-checked instructions (IFEval) | method | Apache 2.0 | the model for the form rules |
| Qwen3.5 through Ollama as teacher | model | Apache 2.0 | on the host already; no clause on its output |
| Ministral 3, SmolLM3, Phi-4-mini, Gemma 4, DeepSeek-R1 | model | Apache 2.0 or MIT | allowed; none needed yet |
| FinQA, then TAT-QA | dataset | CC BY 4.0, attribution | expert-written numeric questions with checkable answers |
| HelpSteer3 | dataset, held back | CC BY 4.0 | human ratings and edits, no proprietary model's text; for `judge` only, when the user opens it |

Refused:
- **Hosted models:** output from Anthropic, OpenAI, Google, or xAI as a training row or label.
- **Open-weight teachers:** Gemma 1 to 3 and Llama 2; Llama 3.2 and 3.3, which force a name on a distributed model.
- **Model-written sets:** UltraFeedback, UltraChat, WildChat, Arena, and Tulu 3 as a block.
- **Unclear or binding licences:** SHP, the ContractNLI mirror, and the share-alike sets Spider and ARC.

## The rows Claude wrote: what to say, and what the design does

- **Say this.** A committed head in train (arm `A1`, the fourth head of 2026-11-20) was fit on 1,133 drafted rows. The 592 Haiku rewordings and the Sonnet templates sit in untracked probe arms (`narrate.md:19-22,34`).
- **The terms.** Anthropic's commercial terms bar using the service to train "competing AI models", and its consumer terms are broader (outside report § 4). "Competing" is undefined. This is no legal opinion.
- **What limits the exposure.** Nothing is published, learn has no remote, and the heads are classifiers over an open base.
- **What the design does.** No row whose text or label a hosted model wrote enters a fit from today. Every row carries a provenance line, so any fit reruns without a source. Heads fit on such rows stay internal measurements and are refit before any publication. Claude keeps writing code, and interpret's lexicon is package content the user owns; hosted models may grade, never label for training.
- **The cost.** On the register test the head without drafted rows keeps 4 of 68, and with them 39 (`narrate.md:26,34`). The replacements to try are a person's drafts, or Qwen3.5 rewording with read-back, as an arm of item 2's sealed read.

## 5. The outside-data pipeline

1. **Absorb.** Fetch the published file, pin it by size and SHA-256, and record the licence, URL, and date. Check: the digest matches and the licence is on the allowlist.
2. **Distill.** Parse it, then admit each record through a `contract` shape. Check: every dropped row carries its refusal.
3. **Map.** Turn each record into a reason subject and definition, and let reason recompute the answer. Check: keep a row only where reason's value equals the dataset's.
4. **Improve.** interpret writes the record, the statement, and the determination in general words plus the domain's glossary. Check: read-back returns reason's result.
5. **Clean.** Drop exact and near duplicates, refuse any overlap with the sealed set, assign each row's `group`, write its provenance line, and seal by digest before any model answers.

- **The dataset to start with:** FinQA, because experts wrote it, its licence asks only attribution, and its answers are numbers reason can recompute. From memory, each row carries the steps of its calculation; the report read only its licence and authorship.
- **Whole-domain hold-out:** a row's `group` is its source filing, so no page sits in two folds. The sealed set is whole companies never trained on. A separate generated domain with its own glossary is never trained on, so a template can't pass for the skill (`plan.md:62`).
- **"Improved" is measured as:**
  - the share of labels reason confirmed;
  - duplicates removed;
  - zero overlap with the sealed set;
  - a provenance line on every row;
  - one outcome: a fit on the improved rows against a fit on the raw rows, on the same sealed set, with a paired interval and a shuffled control.

## 6. The roadmap

- **Unchanged:** learn's `ROADMAP.md`, every item; train's items 1, 3, 4, and 5; item 2's close condition.
- **Train item 2, stated at its opening:** the generation task with its form rules; a provenance line on every row; folds by `group`.
- **Train, added at the next free number, on trigger:** when the user rules an outside dataset in, run it through the pipeline as a probe, and promote the provenance line and the duplicate and overlap checks with the fit that reads them.
- **Train, added at the next free number, on the user's word after item 2 closes:** `judge`, then `prefer` in its own adapter file, accepted only when the objective sealed read holds.
- **Learn's `plan.md` § Deferred:**
  - the headroom reading gains the form rules;
  - the read-back row's trigger becomes item 2's task score, because it cites a rewording task the ruling of 2026-11-25 replaced;
  - voices wait for the user's word on style.
- **`tenets.md`:** one provenance line, on the user's ruling.

## Not settled, and what settles each

- **Whether the 6,645 base rows' labels came from a hosted model:** agent's labeller lane runs Haiku. Read the `model` field of those judgments.
- **Which committed heads hold drafted rows:** read each head file's recorded dataset digest.
- **Which Anthropic terms apply:** the plan the lanes ran under decides.
- **Whether FinQA's rows carry steps reason can run:** a 1 h probe on a sample file; TAT-QA is the fallback.
- **Whether study's label lanes take a pair as a row:** a 1 h probe with one packet.

## What our packages hold, by part

## Part 1. Subjective training's parts

| Part | Status | What exists, or what is missing | Evidence |
| --- | --- | --- | --- |
| Preference data: pairs | part | No pair type. A pair rides as one `choice` question (two options) over one state text, so `{state,label}` rows can carry it. Both orders must be written by the caller. | `agent/src/core/types.ts:107-111,133,136-139`; `train/src/core/types.ts:23-28` |
| Preference data: votes | part | Many `Judgment` records of one state under different `model` values exist, but a conversation keys them by question id, last write wins, so a vote needs its own id or it replaces the earlier one. | `agent/guides/agent.md:663-665`; `train/guides/train.md:243-246` |
| Preference data: ranks | part | A `score` question gives a distribution over ordered levels; a rank of many items has no type. `reason`'s `Aggregator` reduces number lists (sum and others) for tallying votes. | `agent/src/core/types.ts:119-124,146-150`; `reason/src/core/operators/Aggregator.ts:23-37` |
| Preference data: edits | missing | A person's rewrite of a model's text has no record shape. Approver-authored text and edited arguments are an open agent roadmap item. Searched `agent/src`, `train/src`, `study/src`. | `agent/ROADMAP.md:22` (item 25) |
| Record of a person's verdict beside the model's | part | `judgments.add` stores one record per id with `model`, `sources`, `state`; the training law says to record corrections as judgments. Last write wins, so a correction replaces the judge's answer in place. | `agent/guides/agent.md:663-665,709`; `train/guides/train.md:243-246` |
| Labeller: an agent | part | A model lane exists as consumer script code (Claude Haiku through headless Claude Code, blind, no tools) in agent's `studies/`, not published. `LearnJudge`/`SystemOneJudge` answer typed questions with probabilities. | `agent/studies/labeler.ts:2-14`; `agent/guides/agent.md:874-878` |
| Labeller: a panel | part | Study reads one or two lanes and an optional third that settles a dispute, writes `unknown` where none settles, and reports Cohen's kappa and overlap per class. It labels study verdicts (`achieved`, `unsuccessful`, `unknown`), not training-row preferences. | `study/guides/study.md:362-364`; `study/src/core/types.ts:458`; `study/src/server/labels/types.ts:160-169` |
| Blind labelling controls | exists | Rows get neutral numbers under a repeatable order; authored controls sit among rows and are marked in the map alone; a labeller may flag a row as revealing its arm. | `study/src/server/labels/types.ts:18-24,51-56,100-105,118-125`; `study/guides/study.md:362` |
| Objective: supervised fine-tune | missing | Train fits a linear head over frozen features with Adam; it has no backward pass through the decoder, no adapter, no LoRA. Searched `train/src`, `learn/src` for lora, backward: only a host-adapter comment matched. Planned as train item 2 (reference in TypeScript, then WebAssembly, thread seam, adapters, checkpoints, GGUF LoRA, PEFT safetensors). | `train/guides/train.md:7-12,421-466`; `train/ROADMAP.md:12-22`; `learn/src/core/types.ts:981` |
| Objective: preference optimisation | missing | No DPO-style loss, reference-model pass, or pair loss anywhere. Searched `train`, `learn`, `agent`, `study` for preference, pairwise, reward in `src` and roadmaps: no hit. Would sit beside item 2's backward pass in train. | train/learn/agent/study `src` and `ROADMAP.md` searches |
| Objective: a reward head | exists | A head is a linear readout over mean-pooled features at a chosen depth, with a `choice`, `score`, or `noul` question, calibrated on a held fold. A pairwise or ordinal reward is one more question. It scores; it does not change what the model writes. | `train/guides/train.md:7-12,43-100,421-466`; `learn/src/core/types.ts:1140-1286` |
| Runtime: a backward pass | missing | Train item 2. | `train/ROADMAP.md:12-14` |
| Runtime: adapters | missing | Train item 2 writes GGUF LoRA; learn item 6 loads them; it closes only when an adapter meets `tev1` on the sealed corrections read. | `train/ROADMAP.md:15-22`; `learn/ROADMAP.md:47-50` |
| Runtime: sampling | exists | Seeded sampler with temperature, top-k, top-p; the same seed draws the same sequence on every host. No repetition penalties, min-p, logit bias. | `infer/guides/infer.md:243-246,896-901`; `learn/src/core/types.ts:1377-1418` |
| Runtime: a held-out loss | missing | `predict` returns the last token's logits only, so no per-position log-probability exists. A `score` call is deferred until train item 2's held-out loss. | `learn/src/core/types.ts:1122-1123,1160-1182`; `infer/.orkestrel/infer/plan.md:63`; `infer/.orkestrel/infer/research/narrate.md:75` |
| Runtime: a constrained option readout | missing | Deferred until an arm reads above chance. | `learn/ROADMAP.md:67-68` (item 11) |
| Measure: a sealed pairwise test | part | Sealed sets, a digest committed before unsealing, and a Study run exist for objective reads; `computeAUC` and an operating table exist per label. No pairwise-preference scenario exists. | `scaffold/.claude/rules/quality.md:52`; `infer/guides/infer.md:755-775`; `train/guides/train.md:102-120,658-675` |
| Measure: agreement between judges | exists | `compareStudyLabels`: agreement, kappa, overlap per class over rows both lanes answered, controls aside. | `study/src/server/labels/helpers.ts:71`; `study/src/server/labels/types.ts:160-169` |
| Measure: bias checks | part | The agent guide says to reorder options under a new id to check lean toward the first; Study's repeatable `order` and the `revealed` flag exist. No position-swap or length-bias sweep helper. Searched `agent/src`, `study/src`, `train/src`. | `agent/guides/agent.md:711`; `study/src/server/labels/types.ts:51-56,118-125` |
| Guard: objective correctness does not fall | part | The sealed objective reads exist (learn's Ollama agreement, train's rare-class AUC reads with a permuted-label control of 0.574). `study history` groups sealed results by identity with spread. No base-versus-adapter paired comparison ships; the paired-bootstrap probe is untracked in an untracked probe folder. | `infer/guides/infer.md:755-848`; `train/guides/train.md:479-491`; `study/guides/study.md:348`; `infer/.orkestrel/infer/research/narrate.md:19,47-55` |
| Voice as a mechanism | exists (not judgment) | `interpret`'s `Narrator` words a result from a lexicon and a glossary; overriding a lexicon frame or word restyles the sentence deterministically. Its account promises state only what the result holds. | `interpret/guides/interpret.md:487-499,1149-1196,1298-1343` |

Inference: nothing in the fleet measures a style or preference as right; every present instrument grades a checkable verdict, so a subjective score would need a labeller as ground truth (study's blind lanes) and would be only as good as that agreement.

## Part 2. The outside-data pipeline

| Step | Status | What exists, or what is missing | Evidence |
| --- | --- | --- | --- |
| Bring in: files | exists | Byte reads by range from memory, URL, or file; rows from an NDJSON file or a `Blob`/stream. | `infer/guides/infer.md:29-31`; `train/guides/train.md:191-199,684-697` |
| Bring in: pages | exists | Browser reads a captured page as bounded Markdown or text slices with `url` and `title`; html parses to a typed AST with node spans in the input and a `distill` content pass. | `browser/guides/browser.md:15,499`; `html/guides/html.md:3-5,43-44` |
| Bring in: APIs | part | No HTTP-client package in the fleet; the platform `fetch` is native. An MCP client drives a remote MCP server and surfaces its tools. Searched the package list and READMEs. | `mcp/README.md:3-9`; `learn/src/core/sources/HTTPSource.ts` |
| Bring in: messages | exists | `.msg` and `.eml` parse to `EmailChain` (`from`, `to`, `cc`, `subject`, `date`, `text`, `html`, `attachments`). | `msg/guides/msg.md:3-4,65-66` |
| Bring in: politeness, consent, robots | missing | No robots, rate, or consent handling. Searched `browser/guides/browser.md` and src of browser, html, csv, msg. | `browser/guides/browser.md` (no hit) |
| Read: CSV | part | RFC 4180 parse to typed rows, column inference off by default and conservative; renders back with formula-injection sanitising. It parses a whole string: no incremental parser, so a large file loads fully into memory. Train item 4 (CSV rows through `@orkestrel/csv`) opens on a dataset arriving as CSV. | `csv/guides/csv.md:8-24,297-313,330-339`; `train/ROADMAP.md:29-30` |
| Read: NDJSON | part | Chunked parse that reassembles split lines; strict or lenient. Parse only: no row writer in ndjson or train (train's Node face reads files and writes head files only). Buffer has no size limit. | `ndjson/guides/ndjson.md:7-31`; `train/guides/train.md:684-685` |
| Read: HTML / Markdown | exists | Total parse to a typed AST; sanitise; GFM Markdown parse; conversions both ways. | `html/guides/html.md:8`; `markdown/guides/markdown.md:3-6` |
| Read: mail | exists | See messages above. | `msg/guides/msg.md:3-4` |
| Licence and source with each row | missing | A training row is exactly `{state,label}`; `ROW_KEYS` is `['state','label']` and a record with another member refuses with `FORMAT`. No licence, provenance, or consent field exists in csv, ndjson, html, markdown, msg, table, database, train, or study core. File-level custody exists: agent's studies pin each source file by byte size and SHA-256 and say never to read the private copy. `html` spans and `BrowserContent.url` give page-level origin. | `train/src/core/constants.ts:493`; `train/src/core/validators.ts:26`; `train/guides/train.md:186-188,206-221`; `agent/studies/memory/sources/README.md:3-13`; `html/guides/html.md:44` |
| Map onto a contract | exists | `createContract` compiles a shape to a guard, parser, JSON Schema, and seeded generator; `admitValue` is the strict door, `repairValue` the lossless-repair door. | `contract/guides/contract.md:22-23,42,1312` |
| Typed words from text | part | `interpret`'s forward pipeline (normalise, extract, clarify, format, generate) is rule-based, with no model; `scanNumbers` and `compileEntities` read numbers and tie them to fields; `explain` words each refusal. | `interpret/guides/interpret.md:11-24,73-77,1082-1142` |
| Extract with a local model, checked read-back | part | Ollama's per-call `schema` becomes the wire `format`; the agent loop enforces it (`AgentError` code `SCHEMA`). Learn's own provider refuses `schema`. A read-back for numbers exists as a probe regex (kept 991 of 1,000, caught 300 of 300 planted number changes) and `scanNumbers` (979, 298); neither sees polarity, swapped values, or a lost label. A packaged read-back is deferred. | `ollama/guides/ollama.md:279,673`; `agent/guides/agent.md:163`; `infer/guides/infer.md:316,902-904`; `infer/.orkestrel/infer/research/narrate.md:73`; `infer/.orkestrel/infer/plan.md:64` |
| Check with reason / qualifier / rater / interpret | exists | `reason` results carry `success`, a `trace`, typed `refusals`, and `faults`; qualifier returns eligibility with evidence-rich `findings`; rater returns a line amount with a `Worksheet`; program composes them; interpret words each. A refusal states no value. | `reason/guides/reason.md:8`; `qualifier/README.md:3-9`; `rater/README.md:3-8`; `program/README.md:3-8`; `interpret/guides/interpret.md:1298-1305` |
| Deduplicate | missing | Only whole-set row digests exist. Searched dedup, minhash, simhash, shingle, jaccard, near-duplicate, levenshtein over csv, ndjson, html, markdown, table, database, interpret, reason, contract, codec, learn, train, agent: no matches in a dataset sense. A building block: `canonicalStringify` renders a deterministic key-sorted JSON string; `digestBytes` is SHA-256. | `train/src/core/helpers.ts:1505-1508`; `contract/guides/contract.md:846`; `train/guides/train.md:333` |
| Find leaked test rows | missing | No row-overlap check between a fit set and a sealed set; the sealed-read procedure is by digest and by hand. | `scaffold/.claude/rules/quality.md:52` |
| Repair or drop | part | `repairValue` repairs only losslessly; a refused row stays refused. Trainer refuses empty lists, bad rows, unseen labels, labels with fewer rows than folds. No dataset-level drop-with-reason report. | `contract/guides/contract.md:23,86`; `train/guides/train.md:158-168` |
| Balance | part | Each fit weights a row by `rows / (classes * count)`; no row resampling. | `train/guides/train.md:435-437`; `train/src/core/helpers.ts:477-489` |
| Hold out by group | missing | Folds stratify by the row's own label only; a row `group` is deferred to train item 2's design round, with whole domains held out. | `train/src/core/helpers.ts:336-380`; `infer/.orkestrel/infer/plan.md:62` |
| Seal | part | Study seals results (exact file inventory and digests); a labels file binds to a packet digest. A dataset's test partition is sealed by hand per the quality rule; no builder. | `study/guides/study.md:27-29`; `study/src/server/labels/types.ts:79-92`; `scaffold/.claude/rules/quality.md:52` |
| Version | part | A head file records the SHA-256 of its rows in order as `orkestrel.dataset`; Study results chain by `ancestor`; source files are pinned in a manifest. No dataset-lineage record. | `train/guides/train.md:38-39,462-466`; `study/guides/study.md:237-239`; `agent/studies/memory/sources/manifest.json:1-12` |
| Store | exists | Typed tables with write-time admission over memory, a JSON file, SQLite, or IndexedDB; a virtual workspace of immutable files; a durable queue store; a grid with sort/filter/page for review. | `database/guides/database.md:3-12,76-80`; `workspace/README.md:3-8`; `queue/guides/queue.md:15-22`; `table/README.md:3-8` |
| Run many items | exists | Queue with retries and timeouts; worker over a pool; workflow tasks run concurrently in phases; supervisor leases and journals each attempt. | `queue/README.md:3-8`; `worker/README.md:3-8`; `workflow/guides/workflow.md:10-14`; `supervisor/README.md:3-5,12-19` |
| Generated rows, right by construction | part | A seeded contract draws subjects; reason labels them; interpret narrates them in drawn voices. Built as an untracked probe; train takes them only as one arm of its sealed read; interpret's writing side was then built as its own campaign. | `infer/.orkestrel/infer/research/narrate.md:19-22,82-84`; `infer/.orkestrel/infer/plan.md:62,90-91` |

## Part 4. The shortest paths

| Path | Steps with what exists | First missing piece | Evidence |
| --- | --- | --- | --- |
| One subjective task, as a judge (a pairwise or ordinal reward head) | Render each pair as one state text under both orders; record a person's choices as judgments under distinct ids; `collectJudgmentRows` → `Trainer.execute` (the held fold is calibration) → `createHead` → `createLearnJudge`; read agreement with study's label lanes and `computeAUC` on a set sealed by digest. Runs on Node and in a page. | Folds that keep one prompt's rows together (a row `group`): folds stratify by label only, so both orders of one pair could straddle a fold and inflate the read. | `train/guides/train.md:43-100,223-290`; `train/src/core/helpers.ts:336-380,1625-1670`; `infer/.orkestrel/infer/plan.md:62` |
| One subjective task, as a generator (adapter that changes what is written) | Needs the backward pass, adapters, GGUF LoRA, then learn item 6 to load them. | The per-position log-probability `score` call, then train item 2's backward pass; the loss to optimise comes after. | `train/ROADMAP.md:12-22`; `learn/ROADMAP.md:47-50`; `infer/.orkestrel/infer/plan.md:63` |
| One outside dataset to a clean, checked one | CSV text → `createCSV` rows → `admitValue` against a contract → typed subject → `reason` or `qualifier` gives the checked label → `interpret` writes the state text → rows → `computeDatasetDigest` → `Trainer` or a sealed read. Page or mail sources go through browser, html, or msg first. Rows land in `database` or `workspace`. | A record type that carries source and licence beside `{state,label}`, with a leak and duplicate check against the sealed set, since the train row refuses extra members. Owner by the tenets (inference): pure leaves with their first consumer beside the folds in train, the policy on licence in the consumer. | `csv/guides/csv.md:31-36`; `contract/guides/contract.md:22-23`; `interpret/guides/interpret.md:487-499`; `train/guides/train.md:206-221`; `scaffold/AGENTS.md:66-67`; `infer/.orkestrel/infer/tenets.md:27` |
