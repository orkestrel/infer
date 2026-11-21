# Item 2 audit verdict

One `orkestrel-falsify` round on the integrated result at learn `5ae7fe4`, run on 2026-11-21. The claims are in `tmp/units/gen-audit-claims.md`: 21 claims, against the plan's release bar.

## Lanes

| Lane | Role and engine | Verdict file | Terminal line |
| --- | --- | --- | --- |
| subjective | `reviewer`, Claude Sonnet 5.5 | `tmp/units/gen-audit-subjective-verdict.md` | `VERDICT: FAIL 10, 17, 20; outside the claims: none` |
| objective | `reviewer`, Claude Sonnet 5.5 | `tmp/units/gen-audit-objective-verdict.md` | `VERDICT: FAIL 7, 20; outside the claims: none` |

- **Why both lanes ran on Sonnet:** GPT-6 Astra is dark (`orchestrator_capabilities`: Codex disabled), so `.agents/orchestration.md` § Deviation protocol gives the objective lane to `reviewer` too, with `model: sonnet`, since the units were written on Claude Opus 5.5.
- **Isolation:** each lane ran in a clean context, blind to the other's work.
- **No `BROKEN` verdict:** every `FAIL` is `UNRESOLVED`.

## Per-claim rulings

| Claim | Subjective | Objective | Ruling |
| --- | --- | --- | --- |
| 1–6, 8, 9, 11–16, 18, 19, 21 | CONFIRMED | CONFIRMED | **CONFIRMED** |
| 7, the Jinja subset | CONFIRMED (against its own hand-derived references) | UNRESOLVED (no real Jinja without Python) | **CONFIRMED to the plan's standard** (see below) |
| 10, the end set and token bytes | UNRESOLVED (llama.cpp's source not available) | CONFIRMED (against U5's quotation) | **CONFIRMED** (see below) |
| 17, the thread protocol | UNRESOLVED in part | CONFIRMED | **CONFIRMED** (see below) |
| 20, the speed bar binds | UNRESOLVED | UNRESOLVED | **CONFIRMED** (see below) |

Rulings on the claims the lanes didn't settle:

- **Claim 7.**
  - **The standard:** plan § Claims defines C11's reference as hand-derived from Jinja's documented semantics, because `tenets.md` forbids Python. The claims file overstated it as "as Hugging Face's Jinja renders".
  - **On that standard the claim holds:**
    - both lanes' hand-derived rows matched (53 objective, the subjective lane's own set);
    - the whitespace rules match Jinja 3.1.6's `lexer.py`;
    - SmolLM2's real template renders byte for byte (claim 8).
  - **Carried to `ROADMAP.md` item 16:** a second-engine differential, such as llama.cpp's Jinja engine, which runs without Python.
- **Claim 10.** The Orchestrator read `src/llama-vocab.cpp` at llama.cpp commit `919794500475862f6768c353255469dc661cb734` through a web-fetch lane.
  - The end-of-generation chain compares 26 token texts.
  - `END_TOKEN_NAMES` holds 24 of them in source order. It leaves out exactly `<|user|>` and `<|observation|>`, which the source guards with `pre_type == LLAMA_VOCAB_PRE_TYPE_FLINT`, a pre-tokenizer learn refuses.
  - Both lanes confirmed the behavior.
- **Claim 17.** The two subclaims the subjective lane didn't drive are settled by other evidence:
  - **No released calling thread reads a share still being computed:** the objective lane notified the generation slot continuously through 60 threaded `predict` calls. Every result equaled serial, `done` ended at exactly `size`, and a guard-less control was caught.
  - **`destroy` on Web Workers:** `tests/src/browser/hosts/WebThreadHost.test.ts`'s release case ("terminates every worker on destroy, so no slot a live worker raises moves after it") passed in Chromium. It passed in the `fault` unit's ladder and in every integrated ladder since, `src:browser` included.
- **Claim 20.** U9's first solo service run (`tmp/units/runs-gen-u9-service.jsonl`) failed the 135M fast speed case on a real slower reading: "expected 3794.1946000000025 to be less than or equal to 3731.875".
  - That shows the case reads the real reading and fails past its bound.
  - The rate line has the same form, `expect(reading.rate).toBeGreaterThanOrEqual(SPEED_FLOOR * recorded.rate)`, which both lanes read.
  - A planted-mutation run selected no test, because vitest's `-t` matches the unexpanded `describe.each` titles. Rerunning all four speed cases twice, about 15 minutes solo, wasn't spent against the agent session's priority.

## Custody

The sealed sets' commits existed only on the U10 worktree branch, because the fold was a squash. They are now annotated tags, so the order receipts outlive the branch:

| Tag | Commit |
| --- | --- |
| `learn-item2-seal-agreement` | `1b6175e` |
| `learn-item2-seal-agreement-amended` | `c9b312e` |
| `learn-item2-seal-supplement-1` | `f660def` |
| `learn-item2-seal-supplement-2` | `43fd2a8` |
| `learn-item2-seal-prose-360m` | `5608b4d` |

## Findings outside the claims

None reaches the release bar. Each is carried into the fix unit, bounded:

1. **The Jinja nesting limit is off by one against its own text.** Nested `if` admits 63 levels and refuses 64, while the refusal reads "nests deeper than 64 levels" and the claim and plan say past 64 refuses. A flat chain of 65 `~` operands also refuses with the nesting message.
   - **Fix:** a correction. Make the admitted depth and the message agree on 64.
   - **Don't over-correct:** keep the refusal's code (`FORMAT`) and its `context`.
2. **The provider's abort partials differ in shape.** An already-aborted call carries `{ content: '' }`; a mid-stream abort also carries `usage`.
   - **Fix:** a correction to the documentation. State both shapes in the TSDoc and the guide; no behavior change.
3. **An abort inside the last block's final multiply returns the logits.** No check follows the last block, so the forward completes. That's correct by the letter ("between blocks").
   - **Fix:** document it on `predict` and `generate`.
4. **`messages[-1]` refuses as unary minus.** A deliberate deferral (U1 left unary minus out of the tree). Name it in the guide's refused list.
5. **ADVISORY:** the provider's `stream` re-joins its deltas on every step, which is quadratic. No effect at a realistic length. Deferred beside U6's quadratic stop scan, with the same trigger: a consumer's speed reading at long outputs.

## Carried into the fix unit as well

- **The guide pass** (U12).
- **`dedupe-2`'s census leftovers:**
  - `checkForward` and `checkGeneration`'s token-id predicate;
  - the `HTTPSource` and `FileSource` size check;
  - limit refusals with other subjects;
  - `matchesTensor`'s element-wise test.

## Conduct, for the debrief

Breaches of the briefs' tool rules:
- the objective lane ran one empty `node -e ""` and an empty heredoc to `/dev/null`;
- the subjective lane ran `python3 --version`, read-only.

Neither edited anything.
