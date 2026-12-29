# Tenets

Standing directives for `@orkestrel/infer`, `@orkestrel/train`, `@orkestrel/cortex`, and `hearth`, reconciled on `2026-12-28` from active rulings and blind two-engine review.

## Architecture and Portability

- **Model-offloading north star (`2026-12-28`).** Delegate every exact task (math, units, dates, table profiling, hybrid search, hashing, JSON repair, diffing, TypeScript/JavaScript verification) to deterministic Orkestrel packages. Keep the `1.06B` model focused on fuzzy human input, compact structured contracts, and plain-language answers.
- **Environment law.** Keep host-independent logic in `src/core` up to I/O and compute seams. Keep `src/browser` and `src/server` as thin host adapters, shipping both faces wherever a seam needs a host adapter.
- **Pure TypeScript end to end.** Ship zero Python in any Orkestrel package, build, test, or runtime; build WebAssembly bytes in TypeScript at run time with no external toolchain. Interoperate with external trainers (including approved Colab `flagship` runs) through GGUF and Hugging Face safetensors, proved in TypeScript.
- **Model scope and browser target.** Run the `1.06B` `flagship` trunk (`refine2`) plus uniform `r=8` adapters, followed by a pruned and distilled `compact500m` sibling (`4B` library ceiling). Target Chromium-family browsers only (V8, WebGPU, `SharedArrayBuffer`, IndexedDB); Safari and Firefox are out of scope. Exclude `9B+`, diffusion expansion, legacy `Qwen2.5`/`Qwen3`, and HTTP daemons.
- **BYO native Node Dawn.** Never bundle `.node` addons inside `@orkestrel/*` npm packages; Node WebGPU uses user-supplied Dawn only.

## Browser Memory and Residency Caps

- **Tab and VRAM ceiling.** Keep `tab + VRAM <= 1,316.00 MiB`, `gpuProcessRamDelta <= 256 MiB`, and `0 B` CPU offload in Chromium.
- **Adapter budget and solo rank cap.** Enforce `ADAPTER_BUDGET = 160 MiB` and `ADAPTER_RANK_LIMIT = 16` at `AdapterManager` and `InferProvider` (leaving `KernelForward` uncapped for offline `r=32..64`).
- **Default browser config.** Run `prefixes: 0, slots: 1, bindings: 4` (frees `85.94 MiB` `F32` snapshot on `0.0.26+`), static base-pinned `InferProvider.model`, and adapter-qualified `JudgeInterface.model`.
- **Browser training weights.** Keep `F32` master weights in browser `Finetuner` and `IndexedDBCheckpointStore` (`Gate BF-1`).
- **Single-tab ownership.** `hearth` owns `navigator.locks` and `navigator.storage.persist()`; `cortex` wires `@orkestrel/program` (`apply`) and `@orkestrel/workflow` (`delegate`) while keeping `memory` decoupled from `agent`.

## Merge and Quantization Laws

- **Hard `4`-merge `F32`/`BF16` cap.** Never chain more than `4` cumulative merges into one trunk (`refine0 -> refine1 -> refine2 -> refine3`), and never merge adapters into `Q4_K_M`.
- **No-waiver `Q4_K_M` match bar.** Require `>= 95.00%` match against `F32`/`BF16` before shipping `Q4_K_M`. If a layer falls short, apply the selective `Q6_K` rescue ladder (`S1 blk.0+21 +15.98 MiB`, `S2 attn_output +22.69 MiB`, `S5 +36.61 MiB`) offset 1:1 against the residency budget; full `Q6_K` (`+210.84 MiB`) exceeds `1,316.00 MiB`.
- **Adapter base pin.** Verify `add_bos_token=true`, `bos_token_id=32766`, and exact `orkestrel.base` digest equality on every loaded adapter; keep quantized re-stamped copies derived from the immutable `BF16` master.

## Data, Provenance, and Exposure Caps

- **Objective first.** Train and score checkable facts (verdict, value, contract), not tone or friendliness.
- **Clean provenance.** Zero outputs or labels from hosted proprietary models enter any published fit. Keep `80%+` symbolically generated and deterministically verified; record source, licence, generator, date, and digest for external rows. Open-weight `Apache-2.0` Qwen paraphrasing is allowed for prose verbalization only with deterministic number checks.
- **Air-gapped decontamination.** Run `BAAI/bge-m3` (`MIT`) deduplication and decontamination locally only; never send sealed or holdout vectors to Colab or WebGPU (`vec2text` leak risk).
- **Exposure, replay, and synthetic caps.** Enforce `<= 4.0×` cumulative pretrain exposure (`<= 2.0×` `B1`/`B2`, `<= 2.0×` SFT), `25%` loss-weighted general replay (`18% B1 + 7% B2`) in trunk SFT, `15%` replay in adapters, `<= 20%` total synthetic (`<= 50%` verified `B3`/`B5`/`B6`/`B7`, `0%` unverified `B1`/`B2`/`B8`), `lr <= 5e-5`, `<= 2.0` epochs, and BPB early-stop. Keep `rephrase/v1–v4` (`710` rows) and `cooldown-lake-v1` `B1`/`B2`/`B8` quarantined at `0.0×`.

## Evidence and Evaluation Rules

- **Weights route values and never carry them.** Exact arithmetic, dates, units, and totals run in deterministic software, never model weights.
- **Seven extraction rules.** Every extraction fit enforces single-variable amendment, unlabeled grounding (`abstain: true` forces numeric slots `null`), matched-budget control, split isolation (`0` exact/`8`/`13`-gram overlap), unseen-domain holdout, per-item trace, and local provenance.
- **Four-part conjunctive McNemar gate.** Require `n = 240–300` (floor `200`), exact two-sided `p < 0.05`, `b - c >= max(8, ceil(0.04 * n))`, `c <= floor(0.02 * n)` with `0` guard-suite regressions, and `b + c >= 8`.
- **Sealed-look discipline and dev cap.** Cap `dev-eval-ledger.ndjson` at `20` reads, track three unsafe counters (`emitted`, `constrained`, `committed`) with `credited: 0`, and spend sealed looks strictly on the frozen shipped stack. Report negative flips with Hanley-Lippman-Hand `3/N` bounds at `0` flips.
- **Removable edits and subjective gating.** Ship weight edits only as removable LoRA adapters alongside real replay data; reset to the pinned base on multi-round loops. Gate subjective preferences behind sealed objective reads using both-orders judging, length matching, perturbation checks, and bootstrap CIs (`row.group` keeps pairs in one fold).
- **Performance alarm.** Take `5`-run medians with host keys and `FIRST_BAND [0.8, 1.25]`; alarm at `max(5%, 2 * spread)`, `0`-ULP on `strict: true`, and `>= 99.5%` decisive Ollama agreement on `strict: false`.

## Fleet Conventions and Naming

- **Options and exports.** Use `resolveOptions` and option builders from `@orkestrel/contract`, export implementation classes publicly unless blocked by a cycle, reuse `@orkestrel/*` packages, add zero unrequested npm packages, and keep `scaffold surface` at `0` collisions before any release.
- **`2026-12-27` `-ing` naming ban.** Never end a word of a declared name (exports, types, members, options, parameters, locals, private members, events, classes, files, union string values) in `ing`, except approved nouns (`string`, `thing`, `nothing`, `king`, `ring`, `spring`, `ping`, `sibling`, `heading`, `padding`, `warning`, `binding`, `finding`, `setting`, `spacing`) or cited external mirrors.
- **File naming.** Tracked authored files carry no hyphens (outside external/tool conventions, SCSS partials, and dot-folder harness rules).

## Governance, Compute, and Operations

- **`2026-12-28` Kill-Bar Policy.** Kill a candidate only for **(a) a true fail** (worse than or indistinguishable from baseline/chance, 95% CI crosses `0`, regression, or fail-closed violation) or **(b) strict supersession** by a simpler or shipped primitive. Never kill a net-positive zero-regression near-miss.
- **Compute split.** Runpod and rented third-party GPU VMs stay at `\$0.00` spend, and the archived `3.44M`–`64M` scratch ladder stays local-only ([`kills.md`](kills.md)). Pre-paid Google Colab compute units (`L4`/`A100`) are authorized for `flagship` (`1.06B`/`compact500m`) adapter fits, trunks, and Apache-2.0 teacher runs.
- **Storage safety.** Verify a local SHA-256 copy before uploading to Google Drive, upload multi-GB bundles manually (CLI `12k req/min` cap), pull Colab outputs immediately, disconnect runtimes to `0.00 CU/hr`, and never touch `seals/` or `seals-backups/`.
- **Blind two-engine review.** Major plans, architectures, renames, and seam rulings use two independent blind engines (superseding the `2026-12-21` single-engine note in archived `campaign-plan.md`). Engine names appear only in ledger role cells and verdict headers.
- **Publishing waits for user OTP.** Release strictly layer by layer (`served=true` confirmed before pushing or advancing). `@orkestrel/cortex` and `hearth` remain private and off npm.
- **One narrative home.** Keep `.orkestrel/infer/` short, current, and free of external filesystem paths; keep `OrkestrelData/docs/` (renamed `receipts/` in post-L4 mirror) strictly machine-JSON-only.
