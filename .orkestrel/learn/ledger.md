# Ledger

| Date | Unit | Role | Carrier |
| --- | --- | --- | --- |
| 2026-11-26 | User: stop after item 4's first chunk closes; the second chunk waits | `user` | `plan.md` § State |
| 2026-11-28 | User: delete lane B's page and the four leftover probe folders; clean up, realign the plan, and set the goals to completion | `user` | `2d6921a`; `plan.md` § Sequence |
| 2026-11-28 | `cpl-fable`: the plan to completion, 13 chunks, four decisions for the user | `planner` (Fable 5.2) | `plan.md` § Sequence, § Open decisions |
| 2026-11-28 | User: the estimates are "way off"; plan for works-well-first packages, the whole run in a day or two | `user` | `plan.md` § Sequence, § Practices |
| 2026-11-28 | User: agrees with the recommendations, but publishes nothing without the moved pieces; one larger Qwen3.5 file; one host harness; fine-tuning split into preparation and training; item 7 joined to the Qwen3.5 work | `user` | `plan.md` § Sequence, § Decisions |
| 2026-11-28 | User: proceed as recommended (4B, no SmolLM2-360M, `tev1` after publication); align `.orkestrel`; start work; push `main` to GitHub | `user` | `ROADMAP.md` both; `tenets.md`; `plan.md` § Decisions, § State |
| 2026-11-28 | `s1-carry`: the three carried test units; units 2 and 3 landed, unit 1 stopped and ruled to the closing gate | `opus` (Opus 5.5) | `5b362cc` |
| 2026-11-28 | `s1-seal`: the 4B file's priced trial and sealed set, to `SEALED-READY` | `builder` (Sonnet 5.5) | `91b796f` |
| 2026-11-28 | `s1-record`: Ollama's recording of the sealed 4B set, and its floor: 40 of 40 sealed, 641 decisive positions on the 30 main prompts, no reserve drawn, `size_vram` 0 throughout, 952.8 s of lane time | `builder` (Sonnet 5.5) | results under the ignored `tmp/studies/qwen4b/` |
| 2026-11-28 | `s1-agree4b`: learn's reading of the 4B set; stopped, learn cannot load a file past 2 GiB, the replay landed | `builder` (Sonnet 5.5) | `00a12d2` |
| 2026-11-28 | `s1-daemon`: the daemon's projector, draft, renderer, and parser; the 2 GiB upload; the 0.8B downloads; the absence-wait fix | `builder` (Sonnet 5.5) | `31d596d` |
| 2026-11-28 | `s1-sets`: the sealed renders, replies, PNG images, draft, and penalty sets, to `SEALED-READY`; the daemon's live cases moved to `tests/service/` | `builder` (Sonnet 5.5) | `7c76b65` |
| 2026-11-28 | `s1-sets`, brief 2: Ollama's recording of the five sealed sets, about 73 minutes in 24 tickets | `builder` (Sonnet 5.5) | running |
| 2026-11-28 | `s1-large`: load and digest files past 2 GiB, a host-free SHA-256 by the Orchestrator's ruling, reads in pieces, and `ROADMAP.md` item 8; accepted, the 4B file loads in 22.9 s with its digest equal to the blob's (the SHA-256 19.7 s against `node:crypto`'s 4.5 s) | `opus` (Opus 5.5) | lands with batch A (`plan.md` § State) |
| 2026-11-28 | `s1-backbone`: image rows, three-axis positions, per-row results, and the delta-state rollback; accepted, every sealed digest unmoved on both hosts, `ROUND_DIGEST` read in Node and Chromium; on 0.8B the copy takes 5.1 ms, the restore 2.0 ms, and the replay 4.2 to 4.8 ms; a 3-row round 125.6 ms | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-formats`: the renderer mirror, the parser, the provider's admission, and the presence penalty; accepted, one tool round trip through `createAgent` on both hosts, the template equality control held, Go's library behavior mirrored from its documentation where the fetched source lacked it | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-draft`: the draft block, its accept loop over `verify`, and `generate` over image rows; accepted, greedy tokens equal with and without the draft on tiny fixtures in both hosts and three 0.8B prompts, the draft slower on 0.8B (15.6 against 18.5, 18.5 against 20.3, and 8.4 against 13.0 tokens a second) | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-imagechat`: images through `LearnProvider`, from a chat turn to a reply; accepted, one `createAgent` reply after an image in Node and Chromium alike, a 0.8B reply to one 640 × 480 PNG in 94.1 s once loaded | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-png`: PNG decoding, a host-free inflate, the size rule, the resize, and the normalization; accepted, every `stb_image` variant with Adam7 and CgBI, 147, 81, and 88 cases on `src:core`, `src:server`, and `src:browser`, the size table matched; a 640 × 480 PNG decodes in about 53 ms | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-encoder`: the projector reader and the vision forward in their own memory and executor; accepted, two executors over two memories on both hosts, llama.cpp's `qwen3vl` vision graph bit-equal to the TypeScript reference in the strict mode on tiny projectors, the 0.8B projector encoding 640 × 480 to 300 rows of 1,024 in 91 s fast and 157 s strict | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-28 | `s1-kformats`: tiny files for the K formats the 4B file lacks; bit-equal to the reference on both hosts, the flipped scale caught | `builder` (Sonnet 5.5) | `4530b6d` |
| 2026-11-28 | User: "Download a few public test images, I don't want another npm package for something like that"; no JPEG encoder | `user` | `designs/qwen35-finish.md` § 6 |
| 2026-11-28 | `s1-jpeg`: the JPEG decoder over downloaded public test images; accepted, `stb_image` 2.32's JPEG path transcribed, 28 public fixtures (341 KB) with source, licence, and digest, 193, 29, and 81 cases on `src:core`, `src:browser`, and `src:server` | `opus` (Opus 5.5) | lands with batch A |
| 2026-11-29 | `s1-jpeg`, brief 2: four-component JPEG files (CMYK, YCCK) as `stb_image` converts them, by the Orchestrator's ruling | `opus` (Opus 5.5) | running |
| 2026-11-28 | `s1-absorb`: chat formats, the multi-token-prediction head, and the vision tower from Ollama 0.40.19 and llama.cpp | `researcher` (Sonnet 5.5) | `research/qwen-finish.md` |
| 2026-11-28 | `s1-fable`: review of step 1's design, 18 changes and one decision for the user (the JPEG fixtures' source) | `planner` (Fable 5.2) | `designs/qwen35-finish.md` |
| 2026-11-28 | `s1-types`: step 1's types, seams, and name table; two seams ruled (`generate` takes image rows in `s1-draft`; images through the provider in `s1-imagechat`) | `opus` (Opus 5.5) | `a6843d0` |
| 2026-11-28 | Scaffold session, at the user's direction: coordinate the lane, write tests to the coming title grammar; learn replied with its lane plan, the held rows D1–D97, and seven lessons for scaffold's rules | `scaffold` | `plan.md` § Practices |
| 2026-11-29 | User: make the cross-package name changes in the packages; rename learn itself only right before publication | `user` | `plan.md` § Sequence, step 5 |
| 2026-11-29 | `scaffold surface` over learn and train: one collision, `computeSigmoid`; train's `TrainerInterface` on scaffold's ROADMAP 190, ruling asked | Orchestrator | `plan.md` § Carried, item 5 |
| 2026-11-29 | User: research e-means against k-means, mixture of experts, weight-space editing, tracing an error to its weights, and a model correcting its own weights | `user` | `idea-a`, `idea-b` |
| 2026-11-29 | `idea-a`: e-means and mixture of experts, for learn and train | `researcher` (Sonnet 5.5) | running |
| 2026-11-29 | `idea-b`: weight editing, tracing, and self-correction, for learn and train | `researcher` (Sonnet 5.5) | running |
