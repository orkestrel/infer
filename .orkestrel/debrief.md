# Debrief: the learn decision-model campaign (`ROADMAP.md` item 1)

This is one `orkestrel-debrief` round over `@orkestrel/learn` and `@orkestrel/train`, from 2026-11-19 to 2026-11-20, which closed at learn `391f7b3` and train `dd301bd`. The record is learn's `.orkestrel/learn/` (`plan.md`, `ledger.md`, `tenets.md`, `audit-verdict.md`, `research/probes.md`), the machine-local roster `tmp/units/roster.md`, the unit briefs under `tmp/units/`, and both repositories' commits.

## Field evidence

Two real consumers drove what was built:
- **`@orkestrel/train`** trains every head through learn's public surface and thread hosts. Its own claim 5 reproduced P1's correction AUC exactly, and U13 fitted identical heads at every worker count.
- **`@orkestrel/agent`'s memory-study arm** answered through `LearnJudge` in-process, with `JudgeInterface` unchanged. Its no-model rehearsals held 0 faults and 0 refusals; the last one, on `4c10116b`, reproduced 684 of 684 sentences.

Quality on the consumer's own text was read under sealed rules in `research/probes.md` § The study: the read, and § The study register: the read. No live 4B arm run was spent.

## Artifact audits

| Row | Finding | Ruling |
| --- | --- | --- |
| A1 | Layer and boundary: everything host-free is in `src/core` (GGUF, tokenizer, kernels assembled as WebAssembly in TypeScript, the forward, the judge). `src/server` and `src/browser` hold only byte sources and thread hosts, per `tenets.md`. No application code exists. | Retain |
| A2 | Learn's `NodeThreadHost` and `WebThreadHost` against `@orkestrel/worker` and `@orkestrel/pool`: the fleet's worker is a job facade passing structured-clone messages over a queue and a pool. Learn's hosts share memory under an `Atomics` barrier with a measured 53.8 µs dispatch (U10), which the SIMD kernels need. Train reuses learn's hosts (U13) rather than building its own. | Retain, intentionally excluded: different mechanism |
| A3 | `joinBytes` (learn) and `concatBytes` (`@orkestrel/browser`): two byte joins. | Roadmap: a byte-join primitive in `@orkestrel/codec`, at the next codec pass |
| A4 | `SHA256_PATTERN` (learn) and scaffold's `DIGEST_PATTERN`: two digest patterns. | Roadmap: a shared pattern, when a runtime package owns digests |
| A5 | `WordMerge`'s priority queue: one use, and `@orkestrel/queue` is a job queue, not a heap. | Retain |
| A6 | Test infrastructure: learn's 129 `tests/setup.ts` exports share no name with `@orkestrel/test`'s 334. Seeded data comes from `@orkestrel/contract`'s `seededRandom`, and scratch folders from `@orkestrel/test`'s `createScratch`. | Retain |

## Process retrospective

| Row | What the record shows | Lesson | Bucket |
| --- | --- | --- | --- |
| P1 | The first fresh read held 4 agreed corrections and endurance 12. Each read was spent on its rare class by one look (`research/probes.md` § The fresh read, § The study: the read). Test 2, enriched with sealed per-stratum rates, held 219 and settled the condition (`3583143`). | Size a sealed read for its rare class before labeling: enrich it by recorded strata, and seal the rates with the labels. | Rule additions, one law each (`quality.md` § Instruments) |
| P2 | Exit criterion part 1 named the consumer but read only the mechanism. The study's domain shift surfaced at the rehearsal, after the heads were trained (`ce7f40c`). | When an exit criterion names a consumer, put a quality read on that consumer's own text in the design round. | Skill refinements (`orkestrel-harden` § Run a real consumer) |
| P3 | Generation, Qwen3.5, and the hosts' goals sat in `plan.md` § Deferred, with no sequenced plan of record, until the user asked for solid goals on 2026-11-20 (`2bfb44b`). | A package whose owner states end goals keeps `ROADMAP.md` from its first campaign. | Rule additions (`campaign.md` § Start a session) |
| P4 | The user, 2026-11-20: reports had "too many unexplained abbreviations, acronyms, and ids", and the user was "not even sure if there's anything you are asking me for a decision on". | Write a report to the user in plain language: state up front whether a decision is needed, and define each term. | Rule additions (`writing.md`) |
| P5 | Three withdraw-and-requeue requests in one day ended in a merged schedule: one heavy ticket queued per session, solo tickets announced. Compute took minutes; queue waits took hours. | The sessions' protocol is the fix; see D3. | Skill refinements |
| P6 | An unquoted heredoc expanded backticks in a record write, and a quote in another heredoc broke a shell command. Reading back caught both; quoted heredocs and the Write tool fixed them. | Write a record through the Write tool, or a quoted heredoc. | Harness page (`orkestrel-parallel/references/t3.md` quirks) |

## Instruction-set audit, reconciled

Two lanes on one brief (`tmp/units/debrief-instraudit-brief.md`), each in a clean context and blind to the other: the subjective lane (`reviewer`, 13 findings) and the objective lane (`reviewer` assigned the objective lane, 15 findings). The ledger names each lane's engine. In the Sources column, S*n* is a subjective finding and O-F*n* an objective one.

| Id | Sources | Finding | Bucket | Carrier |
| --- | --- | --- | --- | --- |
| D1 | S1, O-F2 | Probe promotion has three homes with three deadlines; the campaign used the latest, the prune. | Root-reference trims: `quality.md` § Instruments stays the one owner (promote before accepting the work it settled). § Cleanup and `retention.md` cite it. Plus one `campaign.md` law: a command that re-runs a probe is a directive, not a citation. *Divergence ruled:* O classed it as an orchestration-contract refinement; a single owner with references fixes it at the root. | Scaffold session; resident fix: U17 |
| D2 | S5, O-F1 | A scope-changing steer went to a running child with no `<unit>-brief-<n>.md` (U9, U10, U12), and child reports were never captured as files. | Orchestration-contract refinements: re-dispatch through a numbered brief whenever scope, acceptance, or a stated fact changes; the child-task harness page's Continue row, and a capture-the-report quirk. | Scaffold session |
| D3 | S3 | `orkestrel-parallel` § Share an execution lane says to send no handover message. Three sessions needed messages every round and agreed a protocol on 2026-11-20. | Skill refinements: announce a `--solo` ticket's label and duration, withdraw an unstarted ticket on a peer's request, and send nothing else. | Scaffold session |
| D4 | S2 | The Orchestrator wrote, proved, and closed its own repairs: R2 (`d625452`) and the memory ceiling (`cc8a5f1`). | Orchestration-contract refinements: a closure check by a reader that didn't write the repair, and the Orchestrator's own edit takes its § Work loop size. | Scaffold session (owner: the user, root contract); resident fix now: an independent closure check of R2 |
| D5 | S6, O-F4 | Gates drifted from `verifier` to the Orchestrator after the verifier thread died ("The verifier thread `2faca753` is gone; the Orchestrator runs the lane itself"). | Charter refinements (`verifier.md` § Pace): a lane journal is the receipt, except for the Orchestrator's own change, which `verifier` reads. Orchestration-contract refinements: a § Routing carve-out. | Scaffold session |
| D6 | S13, O-F4 | The ledger has no role-cell value for a peer session's unit ("The agent session, in its checkout"). | Rule additions: "or the Orchestrator of the package whose session ran the unit". | Scaffold session |
| D7 | S4, O-F12 | Read-only shell reads were recorded as deviations at least ten times; the charters disagree (`planner.md`: "Run no command"; `planner.toml`: "Use read-only inspection commands"). | Charter refinements: writers use the shell for listed checks and read-only reads, and report anything that writes, installs, or starts a process. | Scaffold session |
| D8 | S8, O-F6 | `orkestrel-falsify` asks a verdict file to name engines, which `campaign.md` forbids. | Rule additions (O's remedy, ruled): extend `campaign.md`'s exception to a verdict file's lane-engine column, because engine independence is the evidence the size gate's independence law reads. S's remedy, dropping engines, is ruled out for that reason. | Scaffold session |
| D9 | O-F5 | Parallel writers took "contiguous blocks" in kind-centralized files, which clashes with "shared files are report-only": 18 conflicts and 4 duplicate families at the U2–U4 merge. | Orchestration-contract refinements: disjoint declaration regions plus a shared list of new names checked by `surface`; otherwise serialize. | Scaffold session |
| D10 | O-F7 | The barrel `index.test.ts` export list went stale three times (U1, U5, train U13). | Rule additions (`tests.md`): a change adding or removing a barrel export updates that list in the same change, and the brief names the file. | Scaffold session |
| D11 | O-F9 | A lone writer on a shared lane has no test rule: 19 briefs said "no test run", and 7 units returned red. | Orchestration-contract refinements: a lone writer runs its touched-file test through `lane.ts` (light). | Scaffold session |
| D12 | O-F10 | The `\u`-escape law collides with a writing tool that decodes escapes, causing 2 policy failures. | Rule additions (`workspace.md` § Text integrity): use `String.fromCodePoint(0x…)` where the tool decodes. | Scaffold session |
| D13 | O-F8 | The brief template has no executor value for an orchestrator child task; 25 briefs carry `NATIVE_SUBAGENT`. | Skill refinements: a child-task executor value in the template and in `brief.ts`. | Scaffold session |
| D14 | O-F13 | The detach wrapper (`tmp/units/runs/detach.ts`) was reused across the campaign but stayed in `tmp/`. | Skill refinements: `lane.ts --detach`. | Scaffold session |
| D15 | O-F15 | Python was reached for by reflex three times; no form for a one-off program is sanctioned. | Rule additions (`AGENTS.md`): no `python`, `python3`, or `py`; a one-off is a TypeScript file under `tmp/probes/`. | Scaffold session (owner: the user, root contract) |
| D16 | O-F11, S9, S10, S11 | Charter wording: `opus` has no rule for carrying both loads; `planner` under the lane swap points at a driver charter; `reviewer` gets two lenses in a falsify round; no charter says how a single writer converges formatting. | Charter refinements, one each. | Scaffold session |
| D17 | O-F14 | Charters restate root laws, with drift (the `opus` TODO, `builder` omissions, `verifier` lists). | Root-reference trims. | Scaffold session |
| D18 | S7 | The read-only consultation engine has two entry rules, and no role or engine is assigned for an instruction-audit lane. | Orchestration-contract refinements. | Scaffold session (owner: the user, root contract) |
| D19 | S12 | The user's standing sentence ("Make sure to thoroughly read the AGENTS.md/agents/skills/rules…") has no tracked, bounded form. | Skill refinements, with the user's word: record it in the package's tenets, and have the template's Law row say to read each named file in full. | User |
| D20 | O-F3, S4 | The roster is the campaign's journal, but nothing names it as a record to carry, and § Cleanup's "Quote each deviation and its closing recovery verbatim" was skipped. | Orchestration-contract refinements: name the roster in debrief step 1 and in the `retention.md` `tmp/units/` row. Resident fix now: § Deviations and recoveries, which follows. | Scaffold session; this file |

**Practices to keep or codify, from both lanes:**
- **Sealed readings:** pass, fail, and control are fixed and committed before a brief, answers are committed by digest before unsealing, and amendments come only before a result. S and O both propose one law in `quality.md` § Instruments.
- **Self-enumeration in a re-audit brief** found R2. It's already doctrine in falsify's `references/brief.md`.
- **Withheld known defects as a control.** S proposes one sentence in falsify's `references/brief.md`.
- **Bounds in a fix brief** (what isn't broken, what over-correcting breaks), each closed by a mutation probe.
- **The numbered gap relay to scaffold:** seven gaps closed in 0.0.144.
- **Deviation stops** (U12, the merge builder) and **the dark-bench substitution table.**

## Deviations and recoveries, quoted

From `tmp/units/roster.md`, verbatim, per `.agents/orchestration.md` § Cleanup:
- "**The writer's recorded tool-limit departure.** It ran read-only shell reads of the law files, round one's probes, the seal, and `signal.json`, plus one `node -e` edit to its own `cache.ts` and `model.ts`."
- "**Recorded deviation:** the objective lane ran read-only `wc`, `head`, `grep`, and `sed` beyond its brief's `git show` and `git log` limit, and wrote nothing."
- "**U2's recorded departures:** read-only Bash reads, and `oxfmt --write` on its owned files."
- "**The merge builder returned.** It resolved 17 of 18 files, and stopped on a fourth duplicate."
- "**Verifier request 4:** `test:src` exited 1. Of 21 files, 19 passed and 2 failed; of 281 tests, 276 passed, 4 failed, and 1 was skipped." Recovery: `learn-u2-brief-2.md`.
- "**Verifier request 8:** `test-src` exited 1. Of 25 files, 20 passed and 5 failed; of 350 tests, 343 passed, 6 failed, and 1 was skipped. All failures are in U5 files." Recovery: `learn-u5-brief-2.md`.
- "**The first `swap.ts --pin` exited 1:** learn's dependencies, agent and its own, were "added by the install", because the package was new to train." Recovery: a second pin, exit 0.
- "**Recorded deviation:** U7 ran `oxfmt` in write mode on a scratch copy, and a stray `python3 -` that hung and wrote nothing."
- "**First full chain** exited 1 at `format-check`: the filled digest line needed wrapping. `oxfmt` wrote `tests/setup.ts`; the chain reran solo."
- "**U9 steered:** keep the shard, refusal, and drop mechanisms architecture-neutral; a per-architecture tensor table if cheap; the one-shard index is a real case."
- "**Open deviation:** `createBackbone` threw V8's raw `RangeError` past 65,536 pages. **Fixed by the Orchestrator:** a check after `computeMemoryLayout`, with `ARGUMENT` when the limit causes it and `FORMAT` when the base exceeds it." The audit later ruled L7 at that site, and U16 repaired it (`1191865`).
- "`scaffold repair` exited 1 ("FETCH: The registry named no release for @orkestrel/learn")." Recovery: `--offline`, then scaffold 0.0.144's never-published procedure.
- "**Recorded deviation (Orchestrator):** a stray `python -` typed into a Bash command hung on stdin. It was stopped with TaskStop, and it ran and wrote nothing; the roster append before it landed."
- "**learn-u12 stopped before writing** (deviation contract): the vendored `src:browser` page isn't cross-origin isolated, so `WebThreadHost` can only refuse with `HOST` there." Recovery: the browser ruling, the `tmp/probes/thread-program` probe, and scaffold gap 7, which closed in 0.0.144 and is promoted by U17.
- "**Deviation:** U13 used read-only `cat`, `grep`, `sed`, and `ls`, one heredoc append to `types.ts`, and **one `python3 --version`** early on. Recorded; no Python ran any project work."
- **Re-audit R2:** `FileSource`'s three `buildSourceError` calls passed no signal. Recovery: `d625452` and its mutation probe. The independent closure check (2026-11-20, `reviewer` assigned the objective lane) returned `CLOSURE R2: CLOSED`. It noted the shared probe left the open site's kill unrecorded, so `tmp/units/r2-mutate-open.md` ran that site alone (2026-11-20): it exited 1 with the open-site case red, and exited 0 restored. Its advisory: a failing `handle.close()` in `FileSource.read`'s `finally` would surface a raw host error. Carried to `ROADMAP.md`.
- **Train adoption, 2026-11-20:** the first `swap --pin` after the repair exited 1, with every `@orkestrel` package "changed by the install". Recovery: a second `--pin --no-build`, exit 0, 0 drift (`dd301bd`).

## Verdict

**The carriers, landed:**
- **Scaffold-side rows** (D1, D3, D5–D8, D10, D12, D13, D16, D17, P1–P4, P6, and the withheld-defect control) are committed in `@orkestrel/scaffold` `ecd6412a8`, pushed and unreleased, to ship with the next wave.
- **Root-contract rows** (D2, D4, D5, D9, D11, D15, D18, D19, D20) were worded by a read-only consultation the user directed, then approved by the user and committed in the same change.
- **Scaffold's departures:**
  - P6 lives on the platform pages (`.agents/platforms/posix.md` § Shell) and the Claude Code page.
  - D1's campaign law keeps a probe re-run command in the roster until promotion.
  - D14 (`lane.ts --detach`) waits until the fleet's close round stops using `lane.ts`.
- **Scaffold's review:** an independent review and two closure checks closed every scaffold-side finding.

**Resident fixes, re-proven by the evidence class that found them:**
- **D1:** U17 promoted the settling probes into gated tests (`5814a8b`). The isolation opt-in tripped the vendored `tests/config.test.ts`, which scaffold fixed in `f7dfe17d4`. Learn's gates on that fix: test:src 443, policy 178, config 586, setup 56, guides 30, and service 24, with the admitted-limit case at p50 122.7 ms.
- **D4:** the independent closure check of R2 returned `CLOSURE R2: CLOSED`, and the one-site mutation probe recorded the open site's kill.
- **D20:** the deviations and recoveries are quoted above.

**Canon delta:** in `@orkestrel/scaffold`, `quality.md`, `campaign.md`, `tests.md`, `workspace.md`, `writing.md`, the `orkestrel-parallel`, `orkestrel-falsify`, `orkestrel-harden`, and `orkestrel-debrief` skills, the `verifier`, `opus`, `planner`, `reviewer`, and `builder` charters, the brief template and `brief.ts`, and `AGENTS.md` with `.agents/orchestration.md`. In learn: `ROADMAP.md` items 8–15 and the guide's dated costs. In train: `ROADMAP.md` items 4–5.

**Remains open, carried:**
- D14, in scaffold's plan;
- the first `swap --pin` after a repair exits 1, and `lane.ts` can't start `npm`, both in scaffold's `.orkestrel/plan.md` for the wave debrief;
- study-register corrections, in learn's `ROADMAP.md` items 4 and 6.

DEBRIEF: FOLDED
