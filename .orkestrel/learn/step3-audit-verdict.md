# Step 3 Independent Audit Verdict (C1-C15)

## Scope

Independent `orkestrel-falsify` closure of Step 3 (`.orkestrel/learn/designs/prepare-finetuning.md`) across `@orkestrel/template` (`3bb22d7`), `@orkestrel/learn` (`f85c7438`), and `@orkestrel/train` (`7f0bea4`, local `main`, push held until Step 5).

## Audit Trajectory

### Prior Closed Substrate (C1-C3)

- `@orkestrel/template` (`3bb22d7`, published on npm as `@orkestrel/template@0.0.18`) closed Claims `C1`-`C3` in Pass 3 (`VERDICT: PASS`, `39/39` citations resolved, `gemini-4-carbon-high` after `Claude Opus 5.5 (High)` quota exhaustion).

### Pass 1 (C4-C15)

- **Objective lane (`s2-audit-opus`, `Claude Opus 5.5 (High)`, `62/62` citations resolved):** confirmed `C4`, `C5`, `C6`, `C7`, `C9`, `C10`, `C11`, `C12`, `C14`, and `C15`; flagged `C8`, `C13`, and outside finding `O1` (`VERDICT: FAIL C8, C13; outside the claims: O1`).
- **Architecture and quality lane (`s3-audit-carbon`, `Gemini 4 Carbon (High)`, `180/180` citations resolved):** flagged `C5`, `C7`, `C8`, `C13`, `C15`, and outside findings `F1` and `F2` (`VERDICT: FAIL C5, C7, C8, C13, C15; outside the claims: F1, F2`).

### Repairs Landed

- **`@orkestrel/learn` (`f85c7438`, `s3-fix-learn`):** resolved `C5` with the `rows + 2` `BINDING` control and resolved `C6` with exact `AttentionMixer` / `DeltaMixer` slice parity (`12/12` gates green, `0/89` drift, `0` collisions).
- **`@orkestrel/train` (`32588d3`, `s3-fix-train`):** restored `llama` `interleaveRotary` / `deinterleaveRotary` semantic parity (`C8`), added `checkAdapterArchitecture` `ARGUMENT` refusal (`O1`), enforced `mergeGGUF` verbatim `[24..metadataEnd)` metadata streaming with real per-write `ByteSinkInterface.write` peak RSS delta (`< 150 MiB` / `< 250 MiB`), hardened NFKC/confusable `checkRowProvenance` and `collectConversationRows` `buildChatMessages` delegation, passed all `120` live `IndexedDBCheckpointStore` cells in Chromium with `adapterFormat.md` semantic parity, added `CHECKPOINT_ID_PATTERN` Windows reserved stem refusal (`F1`), and added `traceHead` `checkHeadWeights` finiteness (`F2`).

### Pass 2 (C4-C15 Closure Check)

- **Objective lane (`s2-audit-opus`, switched to `gemini-4-carbon-high` after `claude-opus-5-5-high` hit `429 RESOURCE_EXHAUSTED` resetting in `155h25m50s`, `48/48` citations resolved):** closed `C8`, `C13` obfuscation and `'taxaid-local'` cases, `O1`, and Pass 1 repairs (`VERDICT: PASS`).
- **Architecture and quality lane (`s3-audit-carbon`, `Gemini 4 Carbon (High)`, `76/76` citations resolved):** closed `C5`, `C7`, `C8`, `C15`, `F1`, `F2`, and `collectConversationRows`, and caught a contiguous `'openai'` / `'chatgpt'` / `'gpt-'` substring regression in `C13` (`VERDICT: FAIL C13`).

### Pass 3 (C13 Final Closure)

- **Surgical repair (`@orkestrel/train` `7f0bea4`):** restored contiguous hosted-marker substring detection in `checkRowProvenance` (`../train/src/core/helpers.ts:2276`, `../train/src/core/helpers.ts:2280`, `../train/src/core/helpers.ts:2281`; `../train/tests/src/core/helpers.test.ts:1632-1662`), passing `13/13` gates (`355/355` core tests, `0` collisions).
- **Re-audit (`s3-audit-carbon`, `Gemini 4 Carbon (High)`, `12/12` citations resolved):** verified `140/140` hosted-marker field checks refused, `'taxaid-local'` / `'open-air-corpus'` / `'egyptian-arabic'` admitted, and zero regressions (`VERDICT: PASS`).

## Reconciled Claims and Findings

| Item | Result | Settling Evidence |
| --- | --- | --- |
| `C1`-`C3` | PASS | `@orkestrel/template` `3bb22d7` (`@orkestrel/template@0.0.18`), Pass 3 `gemini-4-carbon-high` (`39/39` citations) |
| `C4` | PASS | Pass 1 `s2-audit-opus` + Step 3 Wave 2A/2B template consumer parity |
| `C5` | PASS | `learn` `f85c7438` (`rows + 2` `BINDING` control); closed by Pass 2 `s3-audit-carbon` |
| `C6` | PASS | `learn` `f85c7438` (`AttentionMixer` / `DeltaMixer` exact slice parity); confirmed across Pass 1 and Pass 2 |
| `C7` | PASS | `../train` `32588d3` (`IndexedDBCheckpointStore` `120` Chromium cells, `adapterFormat.md` parity, `mergeGGUF` RSS bounds); closed by Pass 2 `s3-audit-carbon` |
| `C8` | PASS | `../train` `32588d3` (`llama` `interleaveRotary` / `deinterleaveRotary` semantic parity); closed by Pass 2 `s2-audit-opus` and `s3-audit-carbon` |
| `C9`-`C12` | PASS | Confirmed in Pass 1 `s2-audit-opus`; unaffected by repairs |
| `C13` | PASS | `../train` `7f0bea4` (`../train/src/core/helpers.ts:2276`, `../train/tests/src/core/helpers.test.ts:1632-1662`); `140/140` refused, benign terms admitted; closed in Pass 3 `s3-audit-carbon` |
| `C14` | PASS | Confirmed in Pass 1 `s2-audit-opus`; `studies/records/seal.json` + strict greedy `headroom.json` intact |
| `C15` | PASS | `../train` `32588d3` (`mergeGGUF` verbatim `[24..metadataEnd)` metadata streaming + `collectConversationRows`); closed by Pass 2 `s3-audit-carbon` |
| `O1`, `F1`, `F2` | PASS | `../train` `32588d3` (`checkAdapterArchitecture` `ARGUMENT` refusal, `CHECKPOINT_ID_PATTERN` Windows reserved stem refusal, `traceHead` `checkHeadWeights` finiteness); closed in Pass 2 |

## Final Repository States

- **`@orkestrel/template` (`../template`):** pushed `3bb22d7`, `@orkestrel/template@0.0.18` published on npm.
- **`@orkestrel/learn` (`learn`):** pushed `f85c7438`.
- **`@orkestrel/train` (`../train`):** local `main` at `7f0bea4` (push held per Step 5; `HEAD:package.json` carries `"@orkestrel/learn": "^0.0.1"`; working tree carries the active `swap.ts` tarball pin `cc4e578f6c31`).

VERDICT: PASS
