# learn: text generation on the Llama family (`ROADMAP.md` item 2)

## Goal

`@orkestrel/learn` generates text from a Llama-family GGUF file in `src/core`, on any host:
- streaming, one token at a time, over a key-value cache;
- sampling (greedy, temperature, top-k, and top-p) that repeats exactly under a seed;
- the chat template the GGUF file carries, and stop rules.

It runs at full speed on Node workers and on Web Workers in an isolated page.

## Exit criterion

- **Agreement:** on the same GGUF file, learn's next token agrees with Ollama's on a sealed prompt set, read with the prompt forced, at a bar the design round fixes before any reading. Ollama runs as a dedicated CPU daemon, never port 11434.
- **Node and Chromium:** both write identical tokens under one seed.
- **Speed:** tokens per second are measured on Node and in Chromium, and that reading becomes the item's bar.
- **A real consumer** streams generated text in-process.
- **Scale:** SmolLM2-135M first, then one larger Llama-family base, both meeting the criteria above.

## Repositories

- **`@orkestrel/learn`:** this repository, with no remote.
- **`@orkestrel/train`:** its own repository beside this one, with no remote. It follows learn by tarball pin (its `ROADMAP.md` item 1).
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the candidate in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): learn's working copy pins `ecd6412a8`'s tarball until the next scaffold release serves.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.

## Design

Reconciled from the design round's two blind lanes, which both returned `DONE`: the subjective lane's 11-unit plan and the objective lane's 13-unit plan. Where the lanes agree, the plan adopts the shared choice. Each divergence is ruled with its reason.

**Shared, adopted:**
- A Jinja subset in `src/core`, with no npm package. It moves into an `@orkestrel` package when a second package renders chat templates.
- The key-value cache in the existing cache region.
- The sampler follows llama.cpp's chain cut to top-k, top-p (its softmax over unscaled logits), temperature, and the draw, with ties broken by logit descending and then token id ascending. Seeded parity with Ollama isn't a goal; agreement reads the greedy path.
- `LearnProvider` implements Agent's `ProviderInterface` in `src/core/providers/`.
- Learn renders prompts and sends them to Ollama raw.
- The agreement reading forces Ollama's greedy continuation through learn's `predict`, and runs as an `@orkestrel/study` Study (`ROADMAP.md` item 15's trigger).
- A committed generation digest proves Node and Chromium identity on a tiny base, serial and threaded.
- The base stays the decisions file.

**Rulings on divergences:**
- **Shape.** `BackboneInterface` gains `predict(tokens, signal)`, which returns the next-token logits, and `generate(tokens, options, signal)`, which streams token ids. Ruled for the subjective lane: `Generator` is owned by `interpret` and shadows TypeScript's global `Generator` type, so a separate generator entity has no honest name. The text assembly both lanes specify (the split-UTF-8 holdback and stop strings excluded from the text) lives in core helpers that `LearnProvider` uses, so any consumer can reuse it.
- **Reasons.** `generate` ends with `end`, `limit`, or `context`, and the provider adds `stop`. Ruled for the objective lane: these are four real states, and Agent's `truncated` reads `limit` and `context`.
- **Defaults.** `generate` is greedy by default, with no hidden randomness. `LearnProvider` defaults to Ollama's 0.8, 40, and 0.9, so swapping providers keeps behaviour. This satisfies both lanes' concerns.
- **The random source.** `@orkestrel/contract`'s `seededRandom`. Ruled for the objective lane: it's an existing `@orkestrel` dependency and host-identical. A seed outside 0 to 2³² − 1 refuses with `ARGUMENT`.
- **Types.** U1 is the only writer of `types.ts`. Ruled for the objective lane: it avoids the parallel-writer collision the 2026-11-20 debrief recorded (D9).
- **The output projection.** Tied output only; an untied base refuses with `FORMAT` under `predict` and is deferred. Ruled for the objective lane: both target files are tied.
- **The agreement bar.** At least 99.5% of decisive positions agree, in every stratum, on each model, with planted controls the instrument must fail. A decisive position is one where Ollama's top-1 log-probability beats its top-2 by at least 1.0 nat.
  - **The set:** seven strata (prose, code, digits, non-ASCII, rendered chat, whitespace, and long prompts of 1,024 to 1,980 tokens), each of 16 prompts × 32 forced positions, plus a sealed reserve of 8 prompts. A stratum short of 384 decisive positions draws from its reserve before unsealing.
  - **Ruled for the objective lane:** the subjective lane's 100% at decisive positions fails on one rounding flip (risk R5), and the planted controls prove the instrument can fail. Agreement over all positions is reported without a bar until a spread is read.
- **The consumer read.** 24 sealed conversations of 3 turns, in five strata. The bar: zero first divergences at decisive positions against Ollama's raw greedy turn on the same rendered text, and the provider's invariants (deltas join to `content`, `truncated` matches the reason, usage equals the counts). Ruled for the objective lane: learn's claim is fidelity to the file. Usefulness is reported.
- **Speed.** Strict and fast modes on 15 workers: a 64-token prompt, 256 new greedy tokens, 5 runs, the median, plus prefill at 1,024 tokens and the time to the first token. These readings become the item's bar, and a later run below 0.8× of them on the same host fails. This takes both lanes' shapes and the subjective lane's regression rule.
- **Stops.** One repair round per seam, then a design question. Ruled for the objective lane, per the debrief's lesson to reach a design question sooner.

**Risks, first measured in U0:**
- R1: byte addresses at or above 2³¹ pass through `Int32Array` control slots (`constants.ts:1095`). Only the objective lane raised it.
- Chromium's shared memory at 1.2 to 1.7 GB.
- Cold against cache-extended bits.
- The decode step time.
- Ollama's log-probability fields, its raw tokenization, and custody of learn's GGUF.
- Hugging Face's `trim_blocks`, `lstrip_blocks`, and loop controls.

**Spend:** about 50 lane hours, an estimate, with a ceiling of 65.

## Claims

- **C1:** `predict` over a sequence equals, bit for bit in strict mode, `predict` on a fresh backbone, whatever the cache held.
- **C2:** an aborted `predict` leaves the next one correct.
- **C3:** `embed` between `predict` calls changes no `predict` result.
- **C4:** `predict` refuses an untied base with `FORMAT`, and an over-limit sequence or an out-of-vocabulary id with `ARGUMENT`.
- **C5:** threaded `predict` equals serial bit for bit.
- **C6:** `PARITY_DIGEST` is unedited and green, and the judge's p50 at the 128-token limit stays within 450 ms.
- **C7–C10 (the sampler):** the greedy lowest-id tie rule; the § Design order and tie rule against declared fixtures; out-of-range seeds refuse; one seed, one sequence.
- **C11–C13 (the template):** each admitted feature renders equal to its reference; each refused feature refuses by name; the SmolLM2 template renders its fixtures byte for byte.
- **C14–C15 (import):** the importer writes the template, the BOS and EOS ids, and `add_bos_token` from `tokenizer_config.json`; the end-of-generation set is the union of the EOS, EOT, and EOM ids, llama.cpp's control-token names, and EOS always.
- **C16–C20 (generation):** the deltas join to the text; no held-back stop prefix is ever emitted and taken back; each reason fires at its boundary; an abort rejects with `ABORT` and leaves the backbone usable; two interleaved generations on one backbone each write what they would alone.
- **C21–C23 (the provider):** it streams through a real `createAgent`, its refusals hold (`tools`, `schema`, `images`, `calls`, `think: true`), and its usage, `truncated`, and partial-on-abort are right.
- **C24:** the generation digest is equal in Node, Node threads, and Chromium serial and threaded, on the isolated page.
- **C25:** speed is read at § Design's shape and becomes the bar.
- **C26:** the consumer read meets its bar.
- **C27:** agreement meets its bar, and the planted controls fail it.

**Release bar.** A finding outside the claims blocks only if it shows one of these:
- a wrong token or text in strict mode;
- a bit difference across hosts in strict mode;
- any change to the judge or to `PARITY_DIGEST`;
- a hang, a crash, a leaked worker, or unbounded memory;
- a refused input silently accepted;
- a red gate.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Agreement | One repair round, then a design question on the numeric path, with an attribution probe on an F32 copy of the file | A planted control passes, or a stratum falls short of its decisive floor |
| Cache identity (C1) | One repair round, then a design question | A strict mismatch between cold and cached |
| Hosts (C24) | One repair round, then a design question | A new strict mismatch |
| Template | The admitted list | A file the campaign adopts uses a refused feature |
| Speed | Measure only | A consumer's bar falls under the reading, or item 5 |
| Memory above 2 GiB | U0's probe rules | A model and limit whose memory crosses 2³¹ bytes |
| Provider refusals | As listed | A consumer needs tools or schema (item 7) |

## Deferred

Each item is owned by learn unless named.

| Item | Trigger |
| --- | --- |
| Penalties, min-p, typical-p, DRY, XTC, mirostat, top-n-sigma, logit bias | A consumer sets one, or a consumer read shows repetition loops |
| Ollama seeded-draw parity (owner: the user) | The user asks |
| Schema-constrained decoding | A consumer sends `schema` |
| Tool, thinking, and image formats | `ROADMAP.md` item 7 |
| An untied output projection | An adopted base stores `output.weight` |
| Context shift, chunked prefill, and several cache slots per backbone | Memory at the needed context passes 4 GiB, or item 5's pool |
| Llama 3.2 template features (owner: the user) | Access to the gated original, or a copy from the user |
| Promote the Jinja subset into `@orkestrel/template`, by the user's direction of 2026-11-20 (`ROADMAP.md` item 16) | A second package renders chat templates, likely Qwen3.5 (item 4) or train's fine-tuning (train item 2) |
| A browser gate on a real model | A browser project reads model files (item 5) |
| Fast-mode identity across CPUs | A consumer claims it |
| `ignore_eos`, and keeping control-token text in content from encoding as control tokens | A consumer asks, or feeds untrusted content |
| A direct llama.cpp and Ollama speed benchmark on the same file. The comparison read from U10's recording: Ollama decodes about 100 tokens per second against learn's 36, and prefills about 1,400–1,900 against 280. Not run now, by the user's direction of 2026-11-21. | `ROADMAP.md` items 3 and 5 |
| Keep BF16 weights in memory instead of widening them to F32. Decode is memory-bandwidth bound, so this halves the bytes each token reads. | `ROADMAP.md` item 3 (compressed files) or item 5 (full strength) |

## State

- **2026-11-20.**
  - `ROADMAP.md` item 1 closed (`391f7b3`), and its folder retired (`7aa20b0`).
  - The user approved this sequence as the definition of a finished pair, ruled no publishing until the user's word, and ruled that learn's decisions stay in learn. `tenets.md` holds the standing directives.
  - Item 2 opens here.
- **2026-11-20, the absorb and design rounds.** Absorb: the scout map, and a `researcher` lane, the recorded fallback from `grok`. Design: two blind `planner` lanes, the objective lane taking `analyst`'s arguments while Astra is dark. Their plans are reconciled into § Design above.
- **2026-11-20, the user ruled:** the exit criterion reads SmolLM2-135M-Instruct, and SmolLM2-360M-Instruct as the larger base. These are the same models, chat-tuned, carrying the chat template. The SmolLM2-135M base stays the decisions file.
- **2026-11-20, U0 read the risks** (`tmp/units/gen-u0-report.md`; probes `tmp/probes/gen-*`). Three are refuted:
  - **Addresses at or above 2³¹:** the compiled kernels give identical bits wherever their rows sit, up to byte 4,294,966,527 of one 4 GiB shared memory, serially and on 15 threads, in Node and in an isolated page (headless Edge 157). A planted address fault disagrees.
  - **Chromium's shared memory:** 1.2 GB, 1.75 GB, and 4 GiB are all granted on both hosts.
  - **Cold against cache-extended bits:** a probe-local forward with `past` reads 0 differing logits in every strict arm, on the tiny base and on SmolLM2-135M-Instruct, serial and threaded. A skipped cache row disagrees.
- **What U0 confirmed, with learn's rulings:**
  - **Ollama 0.40.16 accepts learn's GGUF, then crashes loading it:** the CPU path refuses BF16 normalization gains (`binary_op: unsupported types … src1: bf16`).
    - **Ruling:** U5's importer writes one-dimensional tensors as F32, as llama.cpp's converter does. That keeps one same file on both sides, and it meets `tenets.md`'s interop directive. Widening BF16 to F32 is exact, so no weight changes.
    - **Its cost:** bases imported from now on get new bytes and digests. The decisions base file (`390af0d5…`) is kept, so the heads bound to it stay bound.
    - With only the gains widened (`443e9ca6…`), the file loads and runs.
  - **Ollama's `logprobs` entries carry text and bytes, no token ids, and a stop string trims and cuts them.** Ruling: the agreement reading maps entries to learn's ids by their bytes and requests without stop strings. Prompt token counts agree on 13 of 13 prompts; ids stay unproven until a `llama-server /tokenize` reading.
  - **`CUDA_VISIBLE_DEVICES=-1` alone left Ollama on the GPU through Vulkan.** Ruling: the dedicated CPU daemon also sets `GGML_VK_VISIBLE_DEVICES=-1`, checked by `/api/ps` reading `size_vram` 0.
  - **Hugging Face renders templates with `trim_blocks`, `lstrip_blocks`, and `loopcontrols`.** Ruling: the subset applies both trims and supports `break` and `continue`. It refuses by name `generation`, `tojson` (Python's separators differ from JavaScript's), `strftime_now`, `namespace`, and `dict`.
  - **The compiled multiply and attend aren't bit-equal to the TypeScript reference,** at a relative error up to 9.029e-8 at every address. Ruling: a reference check reads relative error; bit identity is read across placements, executors, and hosts.
- **Decode timing** (`gen-u0-c-timing`, solo; SmolLM2-135M-Instruct on 15 Node workers, a 64-token prompt, 64 greedy steps, 3 runs, on an i7-10700): strict, prefill median 126.3 ms and a step median 27.0 ms (p90 30.6 ms), about 37 tokens per second; fast, prefill 88.1 ms and a step median 24.6 ms. The runs' tokens agree. The speed stop's floor, 10 tokens per second, is far below. This is a probe reading: C25's bar comes from U9 at the plan's shape.
- **U1, the generation types, integrated** (report `tmp/units/gen-u1-report.md`). Twelve standalone types in `types.ts`, each with a guide row; the existing interfaces are unchanged. Its rulings, accepted:
  - **`predict` stays on the backbone** beside `HeadInterface.predict`: one concept, and the two signatures can't be confused (token ids to logits, against a feature to probabilities).
  - **Two reason types:** `GenerationReason` holds `generate`'s three states, and `CompletionReason` adds `stop` on the text layer, where stop strings are matched. Agent's `truncated` is `limit` or `context`.
  - **U4's folder is `chats/`**, holding `ChatTemplate.ts`, after learn's plural-family folders.
  - **`addGenerationPrompt` defaults to `false`**, as Hugging Face's `add_generation_prompt` does; the provider passes `true`.
  - **`MemoryLayout` gains `logits` alone in U2.** An `output` member would always hold 0 for a tied base, so it waits for the deferred untied projection.
  - **U5's tokenizer facts:** `template?`, `begin?`, `end?`, `ends`, and `bytes(token)`, with no `prepend` member; the constructor takes the BOS id plus the `add_bos_token` value.
  - **U6's text assembly:** one pure `buildCompletion(bytes, stops, reason?)` returning `CompletionResult`, which U6 may split into leaves.
  - **The syntax tree leaves out** unary minus, list literals, filter and test arguments, tuple loop targets, and `for … else`; U4 refuses each by name, and needing one is a design question.
- **The guide's parity check fails on any export without a row**, and on a method with no example. So each unit returns its guide rows and method tables as a report-only patch, and the Orchestrator applies it with the unit. For U1, the Orchestrator added one-line `@example` blocks to `sample` and `render`, because no factory exists yet for a guide fence to call. Guides 30 of 30; policy and config 764 passed, 2 skipped; the type check, lint, and format are clean.
- **2026-11-20, round 1 dispatched:** U2, U3, U4, and U5 in parallel, each an `opus` writer in its own T3 worktree from `f130b84`, because all four must write the same kind files, shared tests, and the guide at once (`.agents/orchestration.md` § Parallelism). Each runs its own ladder through the host lane and commits in its branch. The Orchestrator folds the four branches into main and runs the integrated gates.
- **Round 1 folds:** U2 (`a4091f9`), U3 (`5692844`), and U5 (`391f09c`), each green on the integrated tree; the last read 1,304 passed and 2 skipped, the service import and tokenizer files 30 of 30, and the guide check 30 of 30. Reports and journals are under `tmp/units/`.
- **2026-11-20, the user ruled on constructors:** they take an options object, following the fleet's conventions (`tenets.md`). This reverses the Orchestrator's ruling at U5's fold, which kept `Tokenizer`'s nine positional parameters. Scope changes went to the running units (`gen-u4-brief-2.md` for `ChatTemplate`, `gen-u6-brief-2.md` for the internal `Backbone`), and a new unit, `ctor` (`gen-ctor-brief.md`), converts `Tokenizer`, `Head`, `WordMerge`, `FileSource`, and `HTTPSource` in its own worktree.
- **U6 dispatched** from `391f09c` while U4 still writes.
- **More round 1 folds:** U4 (`d8cbd04`) and `ctor` (`1234740`). The last integrated run, with the browser project, read 32 files, 1,496 passed and 2 skipped; the service tokenizer and import files 30 of 30; the guide check 30 of 30.
- **Scaffold's rulings on § Options** (`394aa6956` and its follow-up): a factory that reads or derives keeps `create` and takes one primary input then one options object, an `AbortSignal` as its `signal` option. So `createHead(source, { backbone, signal })`, `createBackbone(source, { executor, ... })`, and `createFileSource(path, { signal })`, with train moved in the same change.
- **2026-11-20, the user ruled every implementation class exported and public, fleet-wide** (`tenets.md`). Learn's parity `INTERNAL` list (`Backbone`, `WordMerge`) goes, and scaffold removes the intern clause from `architecture.md` § Barrel exports.
- **U6 folded** (`7eade59`): `generate`, `buildCompletion`, `checkGeneration`, and `computeStopHoldback`; reasons follow llama.cpp's server, and an end token is never yielded.
- **The `export` unit** (`52cb9f0`, `f2fb8fb`): `Backbone` and `WordMerge` exported with options constructors, `INTERNAL` retired, and the reading factories take one input: `createBackbone(source, { executor, … })`, `createHead(source, { backbone, signal })`, `createFileSource(path, { signal })`, and `createHTTPSource(url, input)`. `checkBackboneOptions` guards the public constructor.
- **Train followed** (train `935f0a5`), re-pinned to learn `52cb9f0`; its table stubs gained `ends`, `bytes`, `predict`, and `generate`.
- **2026-11-20, the user ruled no Agent Ledger logic** while the agent session overhauls it; the provider's consumer proof is `createAgent(provider)` with default options (`tenets.md`). The agent session confirmed the overhaul touches no provider type.
- **U8** (`ee19a23`): `GENERATION_DIGEST` `8c25e144…` over 13 strict generations is equal on Node serial, Node threads, Chromium serial, and Chromium threaded in the isolated page. C24 met, and the exit criterion's host-identity part with it.
- **U7** (`b38b0ab`): `LearnProvider` and `createLearnProvider`; C21–C23 met. The last integrated run read 35 files, 1,666 passed and 2 skipped, and the guide check 31 of 31.
- **Carried to cleanup:** the stop-string predicate appears twice (`checkProviderOptions`, `buildCompletion`), and softmax three times (`Head.predict`, `attendRows`, `computeSoftmax`); fold each into one, per the user's no-duplicates principle.
- **U9** (`7e0a9df`), on SmolLM2-135M-Instruct (`6cc428eb…`):
  - **C1 on the real model:** cache identity, serial and on 15 workers.
  - **A greedy chat reply ending on `<|im_end|>`.**
  - **The real consumer:** it streams in-process through `createAgent(createLearnProvider({ backbone }))`, which meets the exit criterion's consumer part.
  - **C25's bar:** the slowest of three solo Node medians, strict 35.7 tokens per second and fast 32.6, with prefill (3,826 and 3,794 ms at 1,024 tokens) and first token (133 and 145 ms) as ceilings, failing below 0.8 of them.
  - **Chromium** read 34–38 strict and 33–36 fast. This meets the exit criterion's speed part.
- **The `fault` unit** (`568fd4e`) found the Chromium worker fault in learn's own thread protocol. A late notify woke a worker with the generation unchanged; it re-served its share and counted itself done twice, releasing the calling thread early.
  - **Repair:** `KERNEL_PROGRAM` waits until the generation moves.
  - **Error channel:** a failing share's error name and message now reach the `THREAD` refusal through `THREAD_FAULT_RECORDER`.
  - **Release:** `destroy` is proven to stop every worker on both hosts.
  - **Readings:** before, 5 of 22 Chromium backbones faulted; after, none of 16 Chromium and 4 Node backbones did.
- **`dedupe`** (`535a077`): `isStop` and `computeMasses` replace duplicated code; the sampler's softmax stays its own. **`dedupe-2`** runs now on the remaining duplicates the first census named.
- **U10** (branch `t3/item2-u10-ollama-agreement-study`, unfolded) ran on the dedicated CPU daemon at 11436, Ollama 0.40.16, learn's own file `6cc428eb…`.
  - **Agreement (C27):** 100% of decisive positions in all seven strata. The bar is met in six (prose 392, code 401, digits 414, rendered chat 396, whitespace 406, long 403). Non-ASCII reads 275 of 275, short of the 384 floor.
  - **Controls:** both fail everywhere.
  - **The consumer read (C26):** 144 of 144 criteria; every first divergence falls at a non-decisive position.
  - **Why non-ASCII is short:** Ollama merges a token that ends inside a UTF-8 character into the next `logprobs` entry, so the instrument compares only before the first merge.
- **2026-11-20, the user ruled:** close non-ASCII with a second sealed supplement, recorded before learn reads it. If it still falls short, it's reported as is.
- **For `@orkestrel/study`'s next visit:** keyed replay re-verifies the whole seal per trial; its loader refuses `worker_threads`; and `@orkestrel/study/server` imports `@orkestrel/agent` statically.
- **The second supplement** (`43fd2a8`) brought 135M non-ASCII to 365 of 365 decisive positions, still 19 short of the floor, so it is reported as is by the user's ruling. The user directed solo notices to the agent session alone (`tenets.md`).
- **2026-11-21, the lane went to the agent session** overnight at the user's direction, from about 01:35 to 07:08. Learn paused its lane use and kept working lane-free.
- **U11a** (folded in `5ae7fe4`), on SmolLM2-360M-Instruct (`79023712…`):
  - **Agreement:** 2,823 of 2,823 decisive positions. The bar is met in six strata, prose with a sealed supplement (`9c5dc0b3…`). Non-ASCII reads 383 of 383, one short of the floor, reported as is.
  - **The consumer read:** 144 of 144.
  - **Exit criterion:** the scale part is met for agreement.
- **`dedupe-2`** (`0f18269`): the remaining duplicate implementations, each folded into one helper.
- **U11b** (`066c417`), on 360M:
  - **Host identity:** equal on Node serially, on Node threads, in Chromium serially, and in Chromium threaded (`7c9ff6ad…`).
  - **Cache identity and the greedy reply:** confirmed.
  - **The speed bar:** 17.3 tokens per second, strict and fast.
- **The audit** (`.orkestrel/learn/gen-audit-verdict.md`, `fe12125`):
  - **Lanes:** two, both `reviewer` on Claude Sonnet 5.5, because Astra is dark.
  - **Rulings:** every claim confirmed or ruled, and no finding reached the release bar.
  - **Custody:** the seal commits are tagged `learn-item2-seal-*`.
- **U12** (`02a6fd9`):
  - **The audit's corrections:** the Jinja nesting limit admits 64 and refuses 65, and the abort shapes and the last-block abort are documented.
  - **The census leftovers:** folded.
  - **The guide:** one generation document, with the agreement readings and § Deferred and limits.
  - **One correction after the closure check:** `ef0d1fc`.
- **The closure check:** `CLOSURE: CLOSED`, all six items (`tmp/units/gen-closure-verdict.md`).
- **The closing `verifier` gate on `02a6fd9`: GREEN** (`tmp/units/gen-verify-report.md`).
  - tsc, lint, and format clean;
  - the ladder 1,754 passed and 2 skipped;
  - studies 51 of 51;
  - guides 32 of 32;
  - service 58 of 58.
- **Item 2's exit criterion is met on both models.** U0's 1.1 GB probe store is swept.
- **2026-11-21, the user ruled:** debrief item 2, then pause learn while the agent session's runs take priority. The user approved removing the nine merged worktrees, but the session's permission rules refused the removal, so the commands were handed to the user.
- **Next action:** train's re-pin to the final learn; then item 2's debrief (`orkestrel-debrief`), which retires this folder and removes item 2 from `ROADMAP.md`; then pause.

## Sequence

1. **U0, viability probes** (`opus` taking the `astra` unit, `tmp/probes/gen-*`): the risks above, each with its negative control.
2. **U1, types** (`opus`, the only writer of `types.ts`).
3. **In parallel, disjoint regions:**
   - **U2:** `predict` and the cache (`Backbone.ts`, the layout helpers, `createBackbone`);
   - **U3:** the sampler (helpers after `exponentiate`);
   - **U4:** the Jinja subset (the new domain folder `chats/`, plus `compilers.ts`);
   - **U5:** generation metadata (the importer, the tokenizer facts, `buildTinyChatBase`).
4. **U6:** `generate` and the text-assembly helpers.
5. **In parallel:** U7, `LearnProvider`; U8, the generation digest on Node and Chromium.
6. **U9:** service readings, speed, and the real consumer run.
7. **U10:** the agreement and consumer Study (`@orkestrel/study` and `@orkestrel/ollama` as development dependencies).
8. **U11:** SmolLM2-360M-Instruct.
9. **U12:** the guide.
10. **Audit and verify:** one falsify round (`reviewer` with `model: sonnet` for work written on Opus), then `verifier` tree-wide.

Shared files (`src/core/index.ts`, `tests/src/core/index.test.ts`, `tests/guides.test.ts`, and `guides/learn.md` outside named regions) are report-only. The Orchestrator applies their patches serially with `patch.ts`.
