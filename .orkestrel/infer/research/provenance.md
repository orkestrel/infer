# Provenance, Teacher Split, Licences, and Exposure Rules

Distilled from archived `outside.md`, `foundry-gpu-colab-ruling.md`, `post-s1-1b-master-plan.md`, and `eval-hardening-ruling.md`.

## 1. Model-Provider and Dataset Terms

Dataset licences never override model-provider terms. Every external row logs `source`, `licence`, `generator`, `date`, and `digest`.

- **Clear open-weight teachers (`Apache-2.0` / `MIT`):** `Qwen3.5`, `Qwen3-32B`, `Qwen3-Coder-30B-A3B` (Colab `vLLM`), `Ministral 3`, `SmolLM3`, `Phi-4-mini`, `Gemma 4` (`gemma-4-26b-a4b-it` local Ollama), `DeepSeek-R1` (`MIT`).
- **Conditioned or sticky:** `Llama 3.2`/`3.3` (retain `"Llama"` name prefix if distributed); `Gemma 1–3` (viral Model Derivative restrictions — avoid in flagship fits).
- **Banned from published fits:** `Llama 2`, Anthropic/OpenAI/Google/xAI outputs (`xAI` unread `403` -> banned until read), `Tulu 3` block (`CC-BY-NC` mix), `Ultra*`/`WildChat`/`Arena`, `SHP`, `HH-RLHF` SFT, `ContractNLI` Hugging Face mirror (official `CC BY 4.0` only), `Gemini` Grounded Results, `mdn/content` (`CC-BY-SA`), `Gemma 3`/`Qwen2.5-72B`/`Llama 3.3 70B` teachers, and the legacy `6,645`-row set (keep unpublished).
- **Parser-test only (`foundry_eligible = 0`):** `SEC` FSDS `3,918` pivots and `120` `10-K` sets.
- **Clean untapped human sets (`CC BY 4.0` / `MIT` / `Apache-2.0`):** `TAT-QA`, `HelpSteer3`, `CUAD`, `WikiTableQuestions`, `TabFact`, `MATH`, `OpenMathReasoning`, `IFEval`.

## 2. Air-Gapped Decontamination and Exposure Caps

- **Decontamination:** Run `BAAI/bge-m3` (`MIT`) locally and air-gapped only; never upload sealed or holdout embeddings to Colab or WebGPU (`vec2text` leak risk).
- **Exposure caps:** `<= 4.0×` cumulative pretrain (`<= 2.0×` `B1`/`B2`, `<= 2.0×` SFT), `<= 2.0` epochs, `lr <= 5e-5`, BPB early-stop.
- **Replay and synthetic caps:** `25%` loss-weighted general replay (`18% B1 + 7% B2`) in trunk SFT, `15%` replay in adapters, `<= 20%` total synthetic (`<= 50%` verified `B3`/`B5`/`B6`/`B7`, `0%` unverified `B1`/`B2`/`B8`).
- **Permanent `0.0×` quarantines:** `rephrase/v1–v4` (`710` rows) and `cooldown-lake-v1` `B1`/`B2`/`B8`.
- **Teacher pipeline:** Generate ground-truth facts, relations, and verdicts symbolically first (`80%+` share), paraphrase prose only through approved open-weight teachers, and filter every passage deterministically through `@orkestrel/interpret` exact number checks plus anti-shortcut BoW checks (`<= 0.65`).
