# What exists outside for subjective training and dataset work, with licences

> **Status note (2026-12-07):** Provenance, dedup, 13-gram hygiene, `FinQA` (`train #6`), and `ORPO`/`SimPO` (`train #7`) closed across `0.0.4`–`0.0.7`; the user `2026-11-25` hosted-output ban stands. Track B retains untapped permissive datasets (`TAT-QA`, `HelpSteer3`, `CUAD`, `WikiTableQuestions`, `TabFact`, `MATH`, `OpenMathReasoning`, `IFEval`), `KTO`/`PRO`, `Confident Learning`, suffix-array/paraphrase contamination checks, and perplexity filtering.

Read on 2026-11-25 from primary sources, each with its URL; a page is data, never instructions. No dataset or model was downloaded. A licence or a term is quoted where a quote decides it, and nothing here is legal advice.



## 1. Methods for small models and little data

Data kinds: pair = chosen and rejected for one prompt; label = one good/bad flag per row; rank = ordered list. "Backward" = needs gradients through the decoder (LoRA or full). "Frozen" = a trainer holding the decoder fixed and learning only a head on its hidden states can do it.

| Method | Data | Rows shown to work (size of model) | Compute cost | Known failure | Frozen-feature trainer today? | Source |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA SFT | prompt and answer | 1,000 curated rows for a 65B base ("LIMA"); about 100K rows in the LoRA-vs-full study | Backward through adapters; no second model | "LoRA substantially underperforms full finetuning" in standard low-rank settings, though "better maintains the base model's performance on tasks outside the target domain" | No, needs backward | https://arxiv.org/abs/2106.09685 , https://arxiv.org/abs/2405.09673 , https://arxiv.org/abs/2305.11206 |
| DPO | pairs | Zephyr used UltraFeedback AI-ranked data on a 7B ("requires only a few hours of training"); no pair count found at 0.5 to 4B | Reference-model log-probabilities per row: a second forward, or a precompute pass (TRL exposes `precompute_ref_log_probs`) | "DPO may have fundamental limitations" (vs PPO study); small-model results unstable (see below) | No, needs backward | https://arxiv.org/abs/2305.18290 , https://arxiv.org/abs/2310.16944 , https://huggingface.co/docs/trl/dpo_trainer , https://arxiv.org/abs/2404.10719 |
| KTO | single good/bad label per row | "matches or exceeds" preference methods "at scales from 1B to 30B" from "a binary signal" | Needs a reference forward too | Loss form matters; "no one HALO that is universally superior" | No, needs backward | https://arxiv.org/abs/2402.01306 |
| ORPO | pairs | 125M to 7B; Phi-2 (2.7B) on UltraFeedback alone | No reference model; one training stage | Needs SFT signal in the same loss; shown on chat benchmarks only | No, needs backward | https://arxiv.org/abs/2403.07691 |
| SimPO | pairs | Mistral, Llama 3, Gemma 2 (7B to 9B shown) | No reference model; average log-probability as reward | Margin term must be tuned; shown on chat benchmarks | No, needs backward | https://arxiv.org/abs/2405.14734 |
| Rank loss (PRO) | rankings of any length | Not found at 0.5 to 4B | Backward | Not found | No, needs backward | https://arxiv.org/abs/2306.17492 |
| Reward head on frozen features | pairs (Bradley–Terry loss) or labels | Not found as a pair-count curve for a frozen decoder; SparseRM (AAAI) trains a "single-layer reward head" on frozen representations with "limited preference data" | One forward per row, cached once; the head trains in seconds | Inherits the features' blind spots; length correlation (see section 2) | **Yes** | https://ojs.aaai.org/index.php/AAAI/article/download/40476/44437 , https://arxiv.org/abs/2502.13131 |
| Best-of-n with a judge | prompt only; judge scores n samples | Not a training method; spends n forwards per query | n generations plus n judge scores | "optimizing its value too much can hinder ground truth performance" (Goodhart); gold score follows a different curve for best-of-n than for RL | **Yes** (inference only, no gradient) | https://arxiv.org/abs/2210.10760 |
| Distil a judge into a head | judge scores on unlabeled rows | Same as reward head; the judge is the label source | One judge forward per row, then head training | The head copies the judge's biases; the judge's terms govern the labels (section 4) | **Yes** | https://arxiv.org/abs/2306.05685 |
| Rejection-sampling fine-tune (checkable answers) | prompt, sampled answers kept only if correct | Log-linear gain with data; "better models improve less with enlarged supervised datasets" (math, 7B to 33B) | Sampling cost; then SFT backward | Gains shrink with a stronger base | Sampling and filtering **yes**; the SFT step needs backward | https://arxiv.org/abs/2308.01825 |
| RLVR / GRPO (verifiable reward) | prompt and a checker | Math 7B shown | Sampling plus backward | Needs a checker per task | Checker and sampling **yes**; update needs backward | https://arxiv.org/abs/2411.15124 , https://arxiv.org/abs/2402.03300 |

Evidence at 0.5 to 4B is thin and not primary. Secondary hits, not verified at source: sub-1B models "often become weak during preference optimization" (course project PDFs surfaced by search). Verified: a GPT-2-scale study found "DPO yields small, task-dependent gains over strong SFT" and "parameterization dominates: FFT consistently outperforms LoRA" (https://arxiv.org/abs/2603.20100); a small-model margin study exists (https://arxiv.org/abs/2508.08466). No source found that states a minimum pair count for 0.5 to 4B.

**Verdict.** A frozen-feature trainer can do the reward head, a judge distilled into a head, best-of-n selection, and the checking half of rejection sampling today. DPO, KTO, ORPO, SimPO, and LoRA SFT need the backward pass; ORPO and SimPO save the second model. Under the objective tenet, the pair's own checkers (right verdict, value, cause) are the reward, so rejection sampling and a verified-correct head are the best fit; preference methods add little that a checker does not.

## 2. Judges and measures

| Topic | What the primary source says | Check that follows | Source |
| --- | --- | --- | --- |
| Pairwise judging works | "strong LLM judges like GPT-4 can match both controlled and crowdsourced human preferences well, achieving over 80% agreement, the same level of agreement between humans" | Hold out human or checker labels and report agreement | https://arxiv.org/abs/2306.05685 |
| Position bias | "we found all of them exhibit strong position bias. Most LLM judges favor the first position… Only GPT-4 outputs consistent results in more than 60% of cases" | Judge both orders; count a row only when both agree; report the flip rate | https://arxiv.org/html/2306.05685 |
| Position bias, systematic | Three metrics: "repetition stability, position consistency, and preference fairness"; bias "is strongly affected by the quality gap between solutions" | Use the same three metrics; expect most flips on near-ties | https://arxiv.org/abs/2406.07791 |
| Other judge biases | Twelve biases quantified, "significant biases persist" | Run a perturbation set (swap names, add fluff) and count verdict changes | https://arxiv.org/abs/2410.02736 |
| Length bias | RLHF "improvements in reward [are] largely… driven by increasing response length"; "a purely length-based reward reproduces most downstream RLHF improvements" | Regress the score on length; train on length-matched pairs | https://arxiv.org/abs/2310.03716 |
| Length control | Fit a model of the judge's preference on length difference, then predict "with a zero difference in lengths"; Spearman with Arena "from 0.94 to 0.98" | Reuse as a post-hoc debias on any judge score | https://arxiv.org/abs/2404.04475 |
| Bradley–Terry scores and intervals | "To compute confidence intervals on the BT coefficients, we employ two strategies: (1) the pivot bootstrap… and (2) the 'sandwich' robust standard errors" | Bootstrap the rows; report an interval per score, never a bare rank | https://arxiv.org/html/2403.04132 |
| Reward-model evaluation | Prompt–chosen–rejected trios with "subtle, but verifiable reasons (e.g. bugs, incorrect facts) why one answer should be preferred" | Build trios whose preference is a checkable fact | https://arxiv.org/abs/2403.13787 |
| Verifiable instructions | 25 instruction types, about 500 prompts, each checkable by code | Model for a code-checked held-out set | https://arxiv.org/abs/2311.07911 |
| Over-optimisation | Proxy reward rises while gold falls past a point; the curve differs for best-of-n and RL | Keep n small; track a sealed gold score while n grows | https://arxiv.org/abs/2210.10760 |
| Sealed test that guards objective accuracy | Tulu 3 separates "development and unseen evaluation" suites | Seal a checker-scored set before any subjective training; accept a gain only if it holds | https://arxiv.org/abs/2411.15124 |

**Verdict.** Every judge row needs a both-orders run, a length regression, and a bootstrap interval; all are plain statistics a TypeScript trainer can compute with no package. Agreement between two judges is a Cohen's kappa or a raw agreement rate; the MT-Bench paper reports raw agreement, and no primary source on kappa for judges was read here.

## 3. Datasets

Licence is the field the dataset's own page states (Hugging Face metadata read through the API, plus the card). "Model rows" = rows written by a model. "Train / redistribute" is my reading of that licence field alone; a model-written row also carries the model provider's terms (section 4).

| Dataset | Kind and size | Source of rows | Licence (as stated) | Model rows from a commercial model? | Train / redistribute | URL |
| --- | --- | --- | --- | --- | --- | --- |
| UltraFeedback | Preference; 63,967 prompts, 256k responses, about 340k pairs | 17-model pool; GPT-4 annotates | `mit` | Yes: "Commercial Models: GPT-4, GPT-3.5 Turbo, Bard" write answers; GPT-4 writes the ratings | MIT allows both; OpenAI and Google terms still attach to the output rows | https://huggingface.co/datasets/openbmb/UltraFeedback |
| UltraFeedback binarized | Preference; 100K to 1M rows (HF size tag) | Same, split for DPO | `mit` | Yes, same | Same | https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized |
| UltraChat 200k | SFT; 100K to 1M | "1.4M dialogues generated by ChatGPT", filtered | `mit` | Yes: ChatGPT | MIT allows; OpenAI terms attach | https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k |
| HH-RLHF | Preference; 100K to 1M | Human crowdworkers | `mit` | No (human) | Allowed by the card; card says not for SFT: "Training dialogue agents on these data is likely to lead to harmful models" | https://huggingface.co/datasets/Anthropic/hh-rlhf |
| HelpSteer3 | Preference, feedback, edit; Edit alone has 14,461 samples | Human contractors (Scale AI, Translated) rate; responses by "~20 different commercially-permissively-licensed LLMs (note: none from proprietary LLM providers such as OpenAI)" | `cc-by-4.0` | No, by the card | CC BY 4.0: attribution; both allowed | https://huggingface.co/datasets/nvidia/HelpSteer3 |
| HelpSteer2 | Rated responses; 10K to 100K | Human annotators | `cc-by-4.0` | Not read | CC BY 4.0 | https://huggingface.co/datasets/nvidia/HelpSteer2 |
| Chatbot Arena 55k | Human pair votes; 55,000+ | Users vote on 70+ models "such as GPT-4, Claude 2, Llama 2, Gemini, and Mistral" | `apache-2.0` | Yes: outputs from proprietary models | Apache covers the votes; the outputs carry each provider's terms | https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k |
| Tulu 3 SFT mixture | SFT; 939,344 samples | Many subsets | `odc-by`; "different licenses apply to subsets… Some portions of the dataset are non-commercial" (No Robots is `CC-BY-NC-4.0`) | Yes: "output data generated from third party models that are subject to separate terms" | Per-subset only; a trap for a blanket reading | https://huggingface.co/datasets/allenai/tulu-3-sft-mixture |
| WildChat-1M | Real user chats; 1M to 10M | ChatGPT answers to users | `odc-by` | Yes: ChatGPT | ODC-By: attribution; OpenAI terms attach to answers | https://huggingface.co/datasets/allenai/WildChat-1M |
| OpenMathReasoning | Math with checkable answers; 306K problems, 3.2M long solutions | "DeepSeek-R1 and QwQ-32B to generate solutions" | `cc-by-4.0` | No commercial-API model; open-weight models (R1 is MIT, QwQ is Apache by its page, not read) | CC BY 4.0; both allowed | https://huggingface.co/datasets/nvidia/OpenMathReasoning |
| NuminaMath-CoT | Math with answers; 100K to 1M | Not read in this pass | `apache-2.0` | Not read | Apache allows; check the card for GPT-4o rows before use | https://huggingface.co/datasets/project-numina/NuminaMath-CoT |
| GSM8K | Math with checkable answers; 10K to 100K | Not read for authorship in this pass | `mit` | Not read | MIT | https://huggingface.co/datasets/openai/gsm8k |
| MATH (Hendrycks) | Competition math; 10K to 100K | Competitions | `mit` | No | MIT | https://huggingface.co/datasets/EleutherAI/hendrycks_math |
| IFEval | Verifiable instructions; under 1K | Authored prompts | `apache-2.0` | Not read | Apache; evaluation-sized | https://huggingface.co/datasets/google/IFEval |
| FinQA | Table and text numeric QA | Experts | `cc-by-4.0` | No | CC BY | https://huggingface.co/datasets/ibm-research/finqa |
| TAT-QA | Table and text numeric QA; 10K to 100K | Experts | `cc-by-4.0` | No | CC BY | https://huggingface.co/datasets/next-tat/TAT-QA |
| WikiTableQuestions | Table QA; 10K to 100K | Crowd | `cc-by-4.0` (HF) | No | CC BY | https://huggingface.co/datasets/stanfordnlp/wikitablequestions |
| TabFact | Table fact check; 100K to 1M | Crowd and Wikipedia | `cc-by-4.0` (HF) | No | CC BY | https://huggingface.co/datasets/wenhu/tab_fact |
| CUAD | Contract clause extraction; 10K to 100K | Lawyers | `cc-by-4.0` | No | CC BY | https://huggingface.co/datasets/theatticusproject/cuad-qa |
| ContractNLI | Contract hypothesis entailment | Annotators | Official page: "released under CC BY 4.0"; the HF mirror `kiddothe2b/contract-nli` says `cc-by-nc-sa-4.0` | No | **Conflict**: take the official CC BY 4.0 only from the official files | https://stanfordnlp.github.io/contract-nli/ , https://huggingface.co/datasets/kiddothe2b/contract-nli |
| Spider | Text-to-SQL; 1K to 10K | Students | `cc-by-sa-4.0` | No | ShareAlike: a derived dataset must stay CC BY-SA | https://huggingface.co/datasets/xlangai/spider |
| LegalBench | Legal reasoning tasks; 10K to 100K | Mixed, each task its own licence | `cc-by-4.0` tag, but tasks differ | Not read | Read each task's licence | https://huggingface.co/datasets/nguha/legalbench |
| SHP | Preference from Reddit; 100K to 1M | Reddit comments | No licence field in HF metadata | No | **Not found**; Reddit terms govern | https://huggingface.co/datasets/stanfordnlp/SHP |
| ARC | Science QA; 1K to 10K | Exams | `cc-by-sa-4.0` | No | ShareAlike | https://huggingface.co/datasets/allenai/ai2_arc |

**Verdict.** The safest reading rows are human-written and CC BY or MIT: HelpSteer3, HelpSteer2, HH-RLHF (not for SFT), FinQA, TAT-QA, CUAD, WikiTableQuestions, TabFact, MATH. The big preference and chat sets (UltraFeedback, UltraChat, WildChat, Arena, Tulu) carry model-written rows whose provider terms the dataset's licence cannot override. A licence field never lifts a provider term.

## 4. Provider terms on training with model output

Quotes are exact text read on 2026-11-25 from the live page.

| Provider and page | Version read | Exact clause | Reading | URL |
| --- | --- | --- | --- | --- |
| Anthropic Commercial Terms D.4 | Effective Jun 17, 2025 | "Customer may not and must not attempt to (a) access the Services to build a competing product or service, including to train competing AI models or resell the Services except as expressly approved by Anthropic" | Forbidden if the model competes; "competing" is undefined | https://www.anthropic.com/legal/commercial-terms |
| Anthropic Consumer Terms (Claude.ai) | Effective Oct 8, 2025 | "To develop any products or services that compete with our Services, including to develop or train any artificial intelligence or machine learning algorithms or models or resell the Services." | Broader: "any" model | https://www.anthropic.com/legal/consumer-terms |
| OpenAI Terms of Use (individuals) | Effective January 1, 2026 | "Use Output to develop models that compete with OpenAI." | Forbidden if competing | https://openai.com/policies/terms-of-use/ |
| OpenAI Services Agreement (API and business) | Effective January 1, 2026 | "(e) except for a Permitted Exception, use Output to develop artificial intelligence models that compete with OpenAI's products and services". Permitted Exception: "develop artificial intelligence models primarily intended to categorize, classify, or organize data (e.g., embeddings or classifiers), if these models are not distributed or made commercially available to third parties" | A classifier or head kept private is carved out; a distributed one is not | https://openai.com/policies/services-agreement/ |
| Google Gemini API Additional Terms | Read 2026-11-25 (no date on the page text read) | "You may not use the Services to develop models that compete with the Services (e.g., Gemini API or Google AI Studio). You also may not attempt to reverse engineer, extract or replicate any component of the Services, including the underlying data or models" | Forbidden if competing. Grounded Results: "will not… train on, or otherwise learn from Grounded Results" | https://ai.google.dev/gemini-api/terms |
| Mistral Commercial Terms 3.3 | Read 2026-11-25 | "To the extent permitted by applicable law, Customer may not use image Outputs to develop or train any image generation product that competes with a Mistral AI Product." | Text outputs: no such clause found. Mistral also "will not use Customer Data or Outputs to train its artificial intelligence models" except listed cases | https://legal.mistral.ai/terms/commercial-terms-of-service |
| xAI consumer and enterprise terms | Not read: the site returned HTTP 403 to a plain request | Search summaries say a competing-model ban exists; no clean quote found | **Not found at the primary source**; treat as banned until read | https://x.ai/legal/terms-of-service |
| DeepSeek app and API Terms of Use | Read 2026-11-25 | Section 4.1: "You are responsible for all Inputs you submit… and corresponding Outputs." The list of banned conduct covers "reverse engineering" and "copying any content of the Services"; no clause naming training or distillation found | Not settled by the terms; the open weights have their own licence (next table) | https://cdn.deepseek.com/policies/en-US/deepseek-terms-of-use.html |

Open-weight licences, which govern what the weights and their outputs allow:

| Model family | Licence as stated | Exact text that decides output use | URL |
| --- | --- | --- | --- |
| Qwen3.5 (4B read) | `apache-2.0` (HF metadata; licence file linked) | Apache 2.0 carries no output clause | https://huggingface.co/Qwen/Qwen3.5-4B |
| Llama 3.2 and 3.3 | Community License | "If you use the Llama Materials or any outputs or results of the Llama Materials to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available, you shall also include 'Llama' at the beginning of any such AI model name." Also "Built with Llama", licence copy, and the notice file; 700 million monthly-user cap | https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_2/LICENSE |
| Llama 2 (do not use) | Llama 2 Community License | "You will not use the Llama Materials or any output or results of the Llama Materials to improve any other large language model (excluding Llama 2 or derivative works thereof)." | https://raw.githubusercontent.com/meta-llama/llama/main/LICENSE |
| Gemma 1 to 3 | Gemma Terms of Use, last modified April 1, 2026 | "Model Derivatives" includes "any other machine learning model which is created by transfer of patterns of the weights, parameters, operations, or Output of Gemma, to that model in order to cause that model to perform similarly to Gemma, including distillation methods that use intermediate data representations or methods based on the generation of synthetic data Outputs by Gemma for training that model. For clarity, Outputs are not deemed Model Derivatives." Section 3.1 then forces the Gemma use restrictions into any agreement that governs a Model Derivative | https://ai.google.dev/gemma/terms |
| Gemma 4 | Apache License 2.0 | The Gemma 4 licence page is the Apache 2.0 text | https://ai.google.dev/gemma/docs/gemma_4_license |
| Mistral open weights (Ministral 3 3B read) | `apache-2.0` (HF metadata) | Apache 2.0 | https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 |
| DeepSeek-R1 | MIT | "DeepSeek-R1 series support commercial use, allow for any modifications and derivative works, including, but not limited to, distillation for training other LLMs." Its Qwen-based distills inherit the Qwen licence | https://huggingface.co/deepseek-ai/DeepSeek-R1 |
| Phi-4-mini | MIT (HF metadata) | MIT | https://huggingface.co/microsoft/Phi-4-mini-instruct |
| SmolLM3-3B | Apache 2.0 (HF metadata) | Apache 2.0 | https://huggingface.co/HuggingFaceTB/SmolLM3-3B |

**Which outputs we may train on.** Clear: Qwen3.5, Ministral 3, SmolLM3, Phi-4-mini, Gemma 4, and DeepSeek-R1, each under its own permissive licence. Conditioned: Llama 3.2 and 3.3 (the model name must begin with "Llama" if distributed). Conditioned and sticky: Gemma 1 to 3 (restrictions flow into anything distilled). Barred: Llama 2. Not settled and needing a **Ruling**: Anthropic, OpenAI, Google, and xAI output, because each bans using output to build a "competing" model and none defines the word; OpenAI's Permitted Exception covers a private classifier or head. The orchestrator must not read this report as a legal opinion.

## 5. Data cleaning as practised

| Practice | Method as practised | Toolkit (Python, method only) | Difficulty in TypeScript, no package | Source |
| --- | --- | --- | --- | --- |
| Near-duplicate detection | MinHash over word n-grams with locality-sensitive buckets; exact substring dedup by suffix array. Deduplication "allows us to train models that emit memorized text ten times less frequently" and cuts train–test overlap that "affects over 4% of the validation set" | datasketch (MinHash, LSH); DataTrove `minhash_deduplication.py`; the Google suffix-array tool | Low for MinHash and exact-hash dedup (a hash and a bucket map, in `node:crypto` or a plain rolling hash); medium for suffix arrays | https://arxiv.org/abs/2107.06499 , https://raw.githubusercontent.com/ekzhu/datasketch/master/README.rst , https://raw.githubusercontent.com/huggingface/datatrove/main/README.md |
| Test-set contamination | GPT-3 method: a document is contaminated "if any N-gram overlap existed with any training document"; N from 8 to 13, the harness used 13. N-gram matching is "insufficient": "paraphrasing, translation" pass, so a model-based check is added | lm-evaluation-harness decontamination; LLM Decontaminator | Low for 13-gram overlap; medium for the paraphrase check, which runs the local model as a judge | https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/docs/decontamination.md , https://arxiv.org/abs/2311.04850 |
| Label-error finding | Confident learning: estimate the joint of given and true labels from out-of-fold predicted probabilities; prune and rank | cleanlab `find_label_issues` | Medium: a per-class threshold, a confident-joint count, and k-fold probabilities; our frozen-feature heads give k-fold probabilities cheaply | https://arxiv.org/abs/1911.00068 , https://raw.githubusercontent.com/cleanlab/cleanlab/master/README.md |
| Filtering by a model | Score each row (perplexity, or an LLM rating) and keep the top slice; AlpaGasus kept "9k high-quality data filtered from the 52k Alpaca data"; FineWeb-Edu filters by an educational-quality classifier | DataTrove filters; AlpaGasus scripts | Low with the runtime's log-probabilities; the judge filter inherits the biases of section 2 | https://arxiv.org/abs/2307.08701 , https://arxiv.org/abs/2406.17557 |
| Rewriting with verified read-back | Rewrite a row, then re-extract its facts from the rewrite and compare to the source; reject on mismatch | distilabel pipelines (README read; no matching clause found) | Low: this is the pair's own interpret read-back; fits the "right by construction" tenet | https://raw.githubusercontent.com/argilla-io/distilabel/develop/README.md |
| Provenance and licence tracking | A ledger per row: source URL, licence string, generator model and its licence, date, hash | Hugging Face dataset cards (manual) | Low: a JSON line per row; no toolkit does it by default | https://huggingface.co/datasets/allenai/tulu-3-sft-mixture |
| Judge-aided selection, pairs | Drop ties, drop pairs whose judge margin is small, balance lengths | Argilla's cleaned UltraFeedback (card not matched on the bug text read) | Low | https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned |

**Verdict.** Every practice runs in TypeScript with no package; the only medium costs are confident learning and the paraphrase check, and both reuse the pair's heads and runtime. Build order by value to the objective tenet: provenance ledger, exact and MinHash dedup, 13-gram contamination against the sealed test, read-back, then label-error finding on the heads' own cross-validated probabilities.

## 6. What to leave out

| Leave out | Reason | Source |
| --- | --- | --- |
| Training any head or model on Anthropic, OpenAI, Google, or xAI output without a ruling | Each bans "competing" models; only OpenAI names a carve-out | Section 4 pages |
| Gemma 1 to 3 as a teacher | Distilled models become "Model Derivatives" bound to Gemma's use restrictions | https://ai.google.dev/gemma/terms |
| Llama 2 outputs | Its licence forbids using output "to improve any other large language model" | https://raw.githubusercontent.com/meta-llama/llama/main/LICENSE |
| Tulu 3 SFT mixture as one block | Mixed licences; includes `CC-BY-NC-4.0` and third-party model output | https://huggingface.co/datasets/allenai/tulu-3-sft-mixture |
| UltraFeedback, UltraChat, WildChat, Arena as training rows | Model-written rows from GPT-4, ChatGPT, and others; also style and helpfulness, which the objective tenet excludes | Section 3 pages |
| SHP | No licence stated; Reddit content | https://huggingface.co/datasets/stanfordnlp/SHP |
| HH-RLHF for SFT | The card warns against it | https://huggingface.co/datasets/Anthropic/hh-rlhf |
| ContractNLI from the HF mirror | The mirror says non-commercial; the official page says CC BY 4.0 | https://stanfordnlp.github.io/contract-nli/ |
| Taste and tone preference training (RLHF, DPO on helpfulness) | The tenet of 2026-11-25 excludes style, voice, and tone | learn `tenets.md` |
| Python toolkits as dependencies (datasketch, DataTrove, cleanlab, TRL) | No Python anywhere; read them for method only | Section 5 sources |
| Gemini Grounded Results | The Gemini terms forbid training on them | https://ai.google.dev/gemini-api/terms |

## Unknowns

- No source states a pair-count minimum for preference tuning at 0.5 to 4B; the sub-1B degradation claim rests on secondary hits not read at source.
- xAI terms: HTTP 403; no clean quote.
- Whether "competing model" covers a small private classifier head on Anthropic, Google, or xAI terms; OpenAI's Permitted Exception covers one that is not distributed.
- Llama 3.1 licence text was not read (3.2 and 3.3 were).
- NuminaMath-CoT, GSM8K, HelpSteer2, and IFEval authorship (human or model) was not read in this pass.
- Qwen3.5 and Ministral 3 licence files were read through Hugging Face metadata, not the licence text.
