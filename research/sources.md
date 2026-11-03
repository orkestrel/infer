# Sources and provenance

The supplied [deep-research-report.md](deep-research-report.md) is preserved unchanged. Original Deep Research citation tokens depend on that session; they are not independently resolvable links in a standalone archive. They were not silently replaced with invented references.

The sources below were checked during this revision through official public material or connected GitHub reads. This is focused application of the supplied report, not another exhaustive review. No source's performance numbers are represented as measurements of this project.

| ID | Source | Support |
| --- | --- | --- |
| S1 | [TypeSafe introduction](https://docs.typesafe.ai/introduction) | State, typed questions and probability-oriented interface; vendor material, not a tiny local architecture disclosure |
| S2 | [Why do tree-based models still outperform deep learning on typical tabular data?](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html) | Strong motivation to include trees; not a universal guarantee |
| S3 | [TabM](https://arxiv.org/abs/2410.24210) | MLP ensemble research; distinct from this project's plain MLP |
| S4 | [A Learned Performance Model for Tensor Processing Units](https://research.google/pubs/a-learned-performance-model-for-tensor-processing-units/) | Evaluate predictions through downstream decisions, not loss alone |
| S5 | [A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511) | Prediction sets/intervals and their assumptions |
| S6 | [Pinned Scaffold AGENTS.md](https://github.com/orkestrel/scaffold/blob/1f73afbf3bdc93a54669af8e976eeb62ba52a11b/AGENTS.md) | Types-first, centralized files, host boundaries and ecosystem reuse |

Architecture, TypeScript, patterns and testing rules were read at the same Scaffold commit. Installed 0.0.122 authority remains decisive; the report's sample APIs are illustrative, not canonical.

## Report-derived proposals not reproduced here

Handwired numerical programs, SetFit-style encoder heads, distillation, selective classification, TinyML, MobileLLM, ONNX Runtime Web, Transformers.js, SafeTensors, GGUF and WebGPU are discussed in the raw report. Their results were not rerun. No implementation or transferred performance claim is added here.

Exact contemporary API versions, browser support and standards status must be rechecked when choosing a backend. The supplied report's status statements should not be promoted into implementation facts without checking the official source then.

## Local evidence

Archived measurements and numerical Study evidence remain in reports/. The new [retrospective replay](../reports/research-replay.json) uses original paired timings and split membership. It is not fresh performance data. [Revision verification](../reports/revision.md) identifies current checks and pending gates.
