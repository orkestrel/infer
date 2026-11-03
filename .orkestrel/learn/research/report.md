# Tiny Decision Models for Orkestrel: Translating Modern ML and LLM Patterns into a Portable TypeScript Runtime

## Executive summary

The strongest direction for `orkestrel-cost-study` is **not a miniature general-purpose LLM**. It is a small, typed **decision-model capability** that learns bounded functions from data and returns distributions, scores, or estimates that ordinary Orkestrel code can inspect and act upon. This maps naturally onto the existing ecosystem: `agent` already distinguishes a `JudgeInterface` from a generative `ProviderInterface`, with typed `choice`, `score`, and `noul` results; `reason` owns deterministic reasoning; `interpret` owns synchronous interpretation stages; `worker` owns queued and pooled execution; `contract` owns runtime-safe shapes; and `study` owns evidence-backed experiments and grading. citeturn825583view0turn825583view1turn123008view4turn123008view5turn123008view6turn825583view3turn825583view5

That division is unusually well suited to a tiny model. TypeSafe’s Jev is useful conceptually because it treats intelligence as **typed probabilistic decisions rather than string generation**, with software retaining control over what those decisions authorize. TypeSafe describes Jev as accepting state and producing structured decisions with calibrated probabilities; its published performance claims are vendor claims rather than evidence that the same architecture can be reproduced locally, but the interface idea is directly relevant. citeturn654577search2turn654577search3

The research supports a deliberately conservative model ladder. For small structured feature sets, **linear/logistic models and compact MLPs should remain the first neural baselines**, while **gradient-boosted or compact tree ensembles deserve equal or greater priority**: modern tabular benchmarks continue to find tree-based models exceptionally competitive, and the 2025 TabM study found that relatively simple MLP-based designs can outperform more elaborate attention- and retrieval-based tabular architectures on the performance/efficiency trade-off. citeturn178844search0turn178844search2 A transformer should therefore enter only when the input actually contains semantics that hand-engineered structured features cannot capture economically. Even research specifically optimizing on-device language models generally operates at hundreds of millions to a billion parameters, which is a radically different runtime class from the tiny models contemplated here. citeturn101820academia24turn101820academia25

The recommended MVP is therefore **one package with one portable learning core and multiple task adapters**, rather than a family of ML packages. The existing cost-study becomes the proving ground, but the reusable package should be task-neutral. I would retain a working name such as `@orkestrel/learn` until a fleet-name review establishes the public name. Scaffold’s current rules make `*/types.ts` authoritative, require `core` to be host independent, require browser/server faces to depend inward rather than on each other, reserve `studies/` for non-shipping consumer study code, and explicitly require checking existing `@orkestrel` capabilities before adding overlapping machinery. citeturn123008view0turn123008view1

The first model should also become more ambitious than merely predicting “inline or worker.” My recommendation is a **general bounded-choice cost model**, with the current execution-placement experiment as its first adapter. It should predict the utility or cost of a supplied set of legal choices rather than encode those choices into its architecture. The first application can rank `inline`, `worker`, and eventually `server`; the second can rank evidence passages, supported recipes, or eligible actions. This gives Orkestrel a reusable primitive: **state + typed candidates → calibrated distribution/score → application-owned selection or abstention**. That shape mirrors the strongest part of Jev while remaining trainable and executable in TypeScript. citeturn825583view1turn654577search3

The MVP should prove six things before the project expands:

| Question | Acceptance direction |
|---|---|
| Does learning improve a real decision? | Lower held-out regret than deterministic and threshold baselines |
| Is prediction cheap enough to matter? | Predictor overhead materially below the savings it enables |
| Is uncertainty actionable? | Error decreases monotonically as the acceptance threshold rises |
| Is the artifact portable? | Same frozen artifact gives equivalent results in Node and browser |
| Is the mechanism genuinely small? | Runtime, artifact, peak memory and cold-load cost measured explicitly |
| Does it fit Orkestrel rather than recreate it? | `contract`, `worker`, `study`, `reason`, `interpret`, and `agent` retain their existing responsibilities |

The key research lesson is that **prediction accuracy alone is not the target metric**. Learned compiler cost models are useful because they improve downstream scheduling or search decisions, not merely because they predict runtimes accurately. Google’s learned TPU performance-model work explicitly evaluated the model through tile selection, fusion, and discovered program quality; more recent cost-model research likewise treats feature-extraction cost and tuning time as part of the system. citeturn101820search1turn101820search4 The Orkestrel study should therefore optimize and report **decision regret and complete elapsed cost**, not merely regression loss.

## Comparative landscape: what kind of model actually belongs here?

The Orkestrel use case is closer to **tabular decision learning, ranking, and systems cost modeling** than to conventional text generation. That distinction should shape both architecture and evaluation. Contemporary work on tabular learning remains a warning against reflexively introducing transformers: Grinsztajn et al. found tree-based systems remained state of the art on many medium-sized tabular tasks, while TabM’s 2025 evaluation concluded that parameter-efficient MLP ensembles produced a better efficiency/performance trade-off than several attention- and retrieval-heavy tabular methods. citeturn178844search0turn178844search2

| Model family | Strengths for Orkestrel | Weaknesses | MVP verdict |
|---|---|---|---|
| **Linear / logistic** | Tiny artifact; transparent coefficients; simple deterministic TS implementation; extremely low inference cost; strong calibration baseline | Cannot naturally express thresholds, interactions, or discontinuous behavior without engineered features | **Mandatory baseline.** Keep it if it wins. |
| **Small MLP** | Still tiny; straightforward typed-array implementation; differentiable; can model smooth feature interactions; training can remain entirely TS | Easier to overfit small datasets; requires normalization and optimizer code; probabilities still require calibration | **Primary neural candidate.** Start around one hidden layer, not a framework. TabM supports taking simple MLP baselines seriously. citeturn178844search2 |
| **Compact tree ensemble** | Excellent inductive bias for heterogeneous tabular features, thresholds and irregular decision surfaces; inference is comparisons and branches; no floating-point training/runtime coupling required | Training implementation is more work than an MLP; ensembles can grow if unconstrained; probability calibration still needed | **Highest-priority addition after the current MLP.** Modern tabular evidence strongly supports this baseline. citeturn178844search0 |
| **Tiny transformer / encoder** | Useful when raw text/order/context matters and hand-built features fail; supports distillation and semantic representation reuse | Tokenization, embeddings and attention dominate artifact/runtime size; much greater implementation surface; GPU becomes more relevant | **Later experiment only.** Even “mobile” generative designs in current literature are commonly hundreds of millions of parameters. citeturn101820academia24 |
| **Retrieval + small scorer** | Keeps learned scorer tiny while retrieving examples/evidence externally; updates knowledge without retraining parameters; naturally supports provenance | Retrieval latency, index memory and embedding generation can dwarf the scorer; nearest examples can cause brittle distribution shift | **Promising second-stage architecture**, especially for evidence ranking or intent classification, but retrieval must be charged to end-to-end cost. |
| **Small pretrained encoder + linear head** | Stronger semantic text representation without full generation; SetFit-style methods show few-shot classification can work without prompting | Pretrained encoder is no longer “tiny” in the same sense as the current package and usually introduces external conversion/runtime concerns | **Bridge to language tasks**, not the first core model. SetFit is evidence that bounded classification can benefit from pretrained representations without requiring a generative decoder. citeturn995686academia36 |
| **Generative SLM/LLM** | Can absorb unstructured instructions and produce explanations or novel structures | Large model/runtime, tokenizer, KV cache, decoding, sampling, hallucination surface; typed safety has to be layered on afterward | **Out of scope until bounded models demonstrably hit a capability ceiling.** MobileLLM and MobileLLM-Pro show progress, but at a scale far above this MVP. citeturn101820academia24turn101820academia25 |

The strongest conceptual distinction is **decision versus generation**. Generation answers “what string should come next?” A decision model answers “given this state and these legal alternatives, how should probability or utility be distributed among them?” The latter lets application code preserve the closed world of allowed actions. This is already reflected in `agent`: `JudgeQuestion` is a discriminated union of choice, score, and yes/no-style questions, and `JudgeResult` returns structured distributions or refusals rather than arbitrary generated action text. citeturn825583view1turn825583view2

For raw language, modern LLM patterns can still inform the tiny model without importing an LLM runtime. **Distillation** is the most useful pattern: use an expensive model or reviewed human process to create candidate labels, then train the cheap closed-set student and independently evaluate those labels. Recent work on performance-guided knowledge distillation for text classification explicitly uses large models to generate or refine supervision for smaller classifiers; SetFit similarly shows that few-shot classification can decouple semantic representation learning from free-form generation. citeturn995686search1turn995686academia36 The important constraint for Orkestrel is that teacher labels must remain **training data, not truth**.

Retrieval should likewise be interpreted as a **feature-producing subsystem**, not automatically as a RAG chatbot. For an evidence-selection model, the application could retrieve 20 passages using deterministic lexical/vector methods and give the tiny model per-candidate features such as lexical rank, source type, age, exact-symbol hits and optional semantic similarity. The tiny model then ranks the known candidates. That preserves the software boundary: retrieval finds possibilities; the model estimates relevance; deterministic code decides what can be used.

Handwired offers a complementary implementation lesson. Its current documentation makes clear that the system is a fixed numerical program written through JavaScript builders, evaluated on CPU by default, with specialized WebGPU used only where the workload benefits. Its pattern guide also reports examples where GPU execution loses badly to native CPU execution for small single instances, while massively repeated workloads become suitable for GPU execution. citeturn335854search1turn335854search2 That supports a design principle for this project: **do not let “GPU capable” become “GPU dependent.”**

## Recommended MVP architecture and package layout

The simplest credible architecture is **one reusable package plus consumer studies**. Do not split training, inference, artifacts, calibration, browser execution, datasets and agent adapters into separate packages yet. Scaffold’s own architecture treats `src/core`, host faces, application faces and `studies/` as deliberate boundaries, and forbids the portable core from importing browser or server code. citeturn123008view0turn123008view1

I would evolve the handed-off project toward this shape:

```text
src/
  core/
    types.ts
    features.ts
    linear.ts
    network.ts
    tree.ts              # add after MLP baseline
    train.ts
    calibrate.ts
    artifact.ts
    predict.ts
    metrics.ts
    index.ts
  browser/
    types.ts
    runner.ts            # optional host helpers only
    index.ts
  server/
    types.ts
    runner.ts
    index.ts

app/
  core/
    types.ts
    workload.ts
    features.ts
    policy.ts
    experiment.ts
  browser/
    index.ts
    study.ts
    charts.ts
    export.ts
    worker.ts
  server/
    index.ts
    measure.ts
    train.ts
    worker.ts

studies/
  placement.study.ts
  placement.json
  ranking.study.ts       # second consumer when ready

tests/
  core/
  browser/
  server/
  setupStudy.ts

guides/
  learn.md
  artifact.md
  study.md
```

The **public core API should expose learned computation, not scheduling policy**. This follows Scaffold’s requirement that reusable/public types live in `*/types.ts`, and its broader design that the source library must not depend on private application code. citeturn123008view1 A compact API could look like this:

```ts
export type ModelKind = 'linear' | 'network' | 'trees'

export interface Feature {
	readonly id: string
	readonly value: number
}

export interface Example {
	readonly features: readonly number[]
	readonly target: readonly number[]
	readonly group: string
}

export interface Prediction {
	readonly values: readonly number[]
	readonly confidence?: number
}

export interface Artifact {
	readonly schema: 'orkestrel.learn'
	readonly version: number
	readonly id: string
	readonly task: TaskSpec
	readonly features: FeatureSpec
	readonly model: ModelSpec
	readonly calibration?: CalibrationSpec
	readonly provenance: Provenance
}
```

The more important abstraction is the **task adapter**. Rather than making a model know that output index `0` means “inline,” the application supplies a typed candidate set:

```ts
export interface DecisionInput<TState, TChoice extends string> {
	readonly state: TState
	readonly choices: readonly TChoice[]
}

export interface Decision<TChoice extends string> {
	readonly choice?: TChoice
	readonly scores: Readonly<Record<TChoice, number>>
	readonly confidence: number
	readonly accepted: boolean
}
```

The model core should know only numerical feature vectors. A consumer translates domain state into features and translates scores back into domain choices. This separation is important because the existing `agent` interface already treats model identity as part of a judgment’s meaning: its comments explicitly say the configured model identity should compose everything that changes an answer under the same state. citeturn825583view1 Changing preprocessing, feature definitions, candidate semantics, calibration or weights should therefore change the artifact/model identity.

The end-to-end design is:

```mermaid
flowchart LR
    S["Typed application state"] --> V["contract validation"]
    V --> F["Task feature adapter"]
    F --> M["Tiny model core"]
    M --> C["Calibration / uncertainty"]
    C --> P["Application policy"]

    P -->|accept| E["Existing Orkestrel capability"]
    P -->|abstain| D["Deterministic fallback / broader judge"]
    P -->|unsupported| D

    E --> O["Observed outcome"]
    O --> R["Study evidence"]
    R --> T["Batch training"]
    T --> A["Frozen artifact"]
    A --> M
```

`contract` should define artifact and message boundaries. Its object shapes support closed objects and can emit `additionalProperties: false`, while its inference machinery maps contract shapes into static TypeScript types; JSON shapes explicitly reject non-JSON values such as functions, cycles, `NaN`, and infinities. citeturn825583view3 That means the project should avoid writing another validation DSL.

`reason` should remain exactly what it is: a deterministic, synchronous, immutable evaluator over declarative definitions. Its guide explicitly describes identical input/definition pairs producing identical results with no clocks, randomness or I/O. citeturn123008view4 A learned component may rank which reason definition to evaluate, estimate its cost, or provide a bounded numerical feature consumed by application logic, but it should not replace exact arithmetic or inference that `reason` already owns.

`interpret` should likewise keep its stage semantics. Its current extractor is a stateless, synchronous intent classifier plus raw numeric-literal miner. citeturn123008view5 If a future learned interpreter can execute synchronously after its artifact is loaded, it can potentially implement an existing interface. If it requires async GPU/network work, it belongs outside that synchronous contract rather than silently widening it.

## Training lifecycle, evaluation protocol, and artifact specification

The training lifecycle should be designed as part of the product, not as a development script that happens to produce weights. TinyML experience is relevant here: TensorFlow Lite Micro and MLPerf Tiny were built around the reality that memory, runtime and deployment constraints are first-class evaluation dimensions rather than afterthoughts. citeturn101820search18turn101820search12 The Orkestrel equivalent should make datasets, splits, calibration and artifact provenance first-class typed data.

**Data collection.** For the execution-placement task, each record should contain the features available *before* dispatch, the eligible choices, and observed complete cost for each choice. Run the same workload through every eligible route in randomized order and repeat observations to estimate timing noise. Do not train on internal information that would only become available after executing the route. Learned cost-model research similarly emphasizes that feature extraction itself can dominate tuning cost; NLTSP’s contribution, for example, includes dramatically reducing feature-extraction overhead rather than merely improving predictive error. citeturn101820search4

For future semantic decision tasks, training records should carry both the state and the closed candidate set. When labels are generated by a teacher LLM, preserve the teacher identity, prompt/question revision and whether a human reviewed the label. Recent distillation research demonstrates the usefulness of LLM-generated supervision, but that supervision remains a learned teacher’s output and requires independent evaluation. citeturn995686search1turn995686search6

**Splitting.** Do not randomly split individual timing rows. Repeated executions of the same workload are correlated. Split by a group meaningful to the consumer: workload definition family, repository, task family, session, time period or host. TabReD’s 2025 analysis is especially relevant because it argues that common tabular benchmarks underrepresent the temporal distribution shifts that appear in real deployments. citeturn178844search40 The MVP should therefore use at least `train`, `calibration`, and untouched `test` groups, and for timing decisions an additional **session-held-out** test is desirable.

**Model selection.** Fit, in order, a deterministic heuristic, linear model, small MLP, and compact tree ensemble. Do not tune on the test set. Hyperparameters should be chosen on development data and then frozen before final evaluation. The tree baseline is not an academic courtesy: strong modern evidence says tree methods can dominate neural networks on ordinary tabular problems. citeturn178844search0

**Calibration and abstention.** Probability calibration should use a dedicated calibration split. For classification, compare raw confidence with temperature/logit scaling or a simple monotone calibrator that can be implemented without adding a large dependency. For regression/cost prediction, calibration should estimate residual uncertainty or prediction intervals. Conformal prediction is attractive because it can wrap an existing predictor and provide finite-sample coverage under its exchangeability assumptions without relying on a particular model family. citeturn203919academia5 Selective prediction research also formalizes the useful trade-off as **coverage versus error** rather than attempting to force every input into an answer. citeturn203919search6

Calibration must nevertheless be measured by task and subgroup. Recent 2026 work on selective prediction reports examples where apparently sensible uncertainty measures produced poor selective behavior because class-dependent miscalibration made some wrong predictions look confident. citeturn203919search3 Orkestrel should therefore never treat a model-emitted “confidence” field as proof of correctness.

**Primary metrics.** The placement experiment should report selection accuracy but optimize **regret**:

\[
\mathrm{regret}(x)=
\mathrm{cost}(\mathrm{selected}(x))-
\min_{c \in \mathrm{eligible}(x)} \mathrm{cost}(c)
\]

Report mean regret, median regret, p95 regret, total regret and the fraction of decisions within an application-defined tolerance of the best route. This better reflects the system objective than mean squared prediction error. Learned compiler cost-model work similarly judges usefulness by the quality of downstream schedules/configurations, not regression error alone. citeturn101820search1turn101820search32

For classification/ranking tasks, report exact selected-choice accuracy, top-k recall where relevant, negative log likelihood or Brier-like probability error, and **risk-versus-coverage curves** for abstaining systems. For all tasks, separately report end-to-end predictor latency, feature-generation latency, artifact parse/validation time, cold and warm model load, peak memory, retained memory, artifact bytes, compressed transfer bytes, and host startup costs.

A practical acceptance policy for the first MVP would be:

| Gate | Proposed criterion |
|---|---|
| Correctness | No result differences between execution paths for the deterministic workload |
| Decision usefulness | Learned policy has lower held-out total regret than always-inline, always-worker, best fixed threshold and fitted analytic cost model |
| Statistical robustness | Advantage persists across separately collected sessions, not merely repeated rows from one session |
| Predictor overhead | Feature extraction + inference + selection is below the median improvement it creates |
| Selective reliability | Higher confidence thresholds reduce accepted-error rate; low-confidence examples are allowed to abstain |
| Portability | Frozen artifact reproduces scores within a declared tolerance in Node and browser |
| Size | Artifact/runtime footprint is reported and remains materially below any language-model alternative under consideration |
| Simplicity | If the threshold/formula baseline matches learned policy within noise, the baseline wins |

The artifact should be **JSON first**, because the early models are tiny and inspectability is more valuable than introducing a binary ecosystem. GGUF is designed for storing models used by GGML-family executors; SafeTensors is designed to store tensor data safely and efficiently without executable deserialization. Both are useful precedents, but neither directly supplies Orkestrel’s task/schema/calibration/provenance contract. citeturn178844search38turn178844search4

A proposed `v1` artifact:

```ts
export interface LearnArtifact {
	readonly schema: 'orkestrel.learn'
	readonly version: 1

	readonly identity: {
		readonly id: string
		readonly revision: string
		readonly created: string
	}

	readonly task: {
		readonly kind: 'regression' | 'choice' | 'ranking'
		readonly id: string
		readonly revision: string
		readonly outputs: readonly string[]
	}

	readonly features: {
		readonly revision: string
		readonly names: readonly string[]
		readonly normalization: readonly FeatureNormalization[]
	}

	readonly model:
		| LinearArtifact
		| NetworkArtifact
		| TreeArtifact

	readonly calibration?: {
		readonly kind: 'temperature' | 'residual' | 'conformal'
		readonly revision: string
		readonly parameters: readonly number[]
	}

	readonly provenance: {
		readonly trainer: string
		readonly source: string
		readonly data: string
		readonly seed: number
		readonly split: string
		readonly metrics: Readonly<Record<string, number>>
	}

	readonly limits: {
		readonly features: number
		readonly outputs: number
		readonly bytes: number
	}
}
```

Validation rules should reject unknown top-level keys; unknown schema/version; non-finite model numbers; mismatched matrix/vector lengths; duplicate feature or output identifiers; normalization vectors of the wrong dimension; invalid probabilities or thresholds; artifacts exceeding declared limits; task revisions unsupported by the adapter; and model/task combinations the runtime cannot execute. `@orkestrel/contract` already has the closed-object and JSON-validation semantics needed to express these constraints. citeturn825583view3

A later binary format can separate a small validated JSON header from tensor bytes, borrowing SafeTensors’ principle that serialized model files should contain data rather than executable code. citeturn178844search4turn178844search6 Do not use GGUF simply because the previous inference work used it; adopt GGUF compatibility only if a future transformer/ggml consumer makes interoperability valuable.

## Host boundaries, deployment strategies, and performance checklist

The portable rule should be: **one artifact, one numerical meaning, host-specific execution outside core**. This is exactly aligned with Scaffold’s environment boundaries: core cannot import browser/server, browser and server cannot import one another, and applications reach another host through shared contracts/transports. citeturn123008view0

For tiny linear, tree, and MLP predictors, **plain JavaScript typed arrays should be the reference and probably the production path**. GPU launch, upload and synchronization overhead can dominate such small workloads. Handwired’s own measurements demonstrate this pattern clearly: a small single program can be far faster on CPU, while highly repeated search workloads that keep data resident on the GPU can benefit dramatically. citeturn335854search2

The browser execution hierarchy should therefore be:

```mermaid
flowchart TD
    A["Validated artifact"] --> B{"Work size"}
    B -->|"single / tiny batch"| C["Main-thread JS<br/>if sub-frame budget"]
    B -->|"CPU-heavy batch"| D["Dedicated WebWorker"]
    B -->|"large uniform batch"| E{"Measured GPU benefit?"}
    E -->|"no"| D
    E -->|"yes"| F["WebGPU backend"]

    C --> G["Typed decision"]
    D --> G
    F --> G
```

A **WebWorker is primarily a responsiveness boundary**, not automatically a speedup. The HTML standard defines workers as background scripts independent of UI scripts and explicitly notes that workers have meaningful startup and per-instance memory costs. citeturn203919search2 Therefore the browser adapter should keep a reusable worker alive for substantial training/evaluation rather than spawning one for every prediction.

In Node, use existing Orkestrel worker machinery when actual CPU parallelism is required. `createNodeWorker` composes worker threads with the package’s queue/pool behavior and narrows structured-clone inputs/results through guards; the worker guide explicitly distinguishes this from the core `createWorker`, whose handler runs on the same event loop. citeturn123008view6 This makes the placement study particularly clean: the learner does not invent a thread pool; it predicts whether existing Orkestrel execution capabilities are worth invoking.

WebGPU should be **optional and evidence driven**. The W3C WebGPU draft exposes general-purpose computation on GPUs, but remains on the Candidate Recommendation track as of September 2026. citeturn203919search0turn203919search1 Mature JavaScript ML systems already demonstrate viable WebGPU integration: ONNX Runtime Web offers WebGPU execution in its JavaScript/TypeScript browser runtime, and Transformers.js supports WebGPU and quantized models. citeturn178844search7turn178844search9 These make good interoperability references, but bringing either runtime into the MVP would greatly exceed the complexity needed for a 1-layer MLP or compact tree ensemble.

The performance study should record the following for every host and backend:

| Dimension | Measurement method |
|---|---|
| Cold artifact load | Navigation/process start → validated, usable predictor |
| Warm prediction | Feature vector already available → output returned |
| Full prediction | Raw application state → feature extraction → decision |
| Worker cold start | Worker creation → first completed job |
| Worker warm dispatch | `enqueue/postMessage` → completed result |
| Clone/transfer cost | Same payload sizes with structured clone vs transferable buffers where applicable |
| WebGPU setup | Adapter/device acquisition + pipeline creation |
| WebGPU warm execution | Dispatch to readback, after pipeline/data warm-up |
| Training latency | Data ready → frozen artifact |
| Peak memory | Before load, after load, during maximum batch, after disposal |
| Retained memory | Settled post-run memory |
| Artifact footprint | Raw JSON, gzip/Brotli transfer size, parsed in-memory size |
| Decision quality | Regret/accuracy using actual measured eligible alternatives |
| Responsiveness | Browser long tasks / frame disruption during training and prediction |

The study must distinguish **cold**, **warm**, and **steady-state after idle** behavior. Handwired reports that GPU timings can change materially after idle periods, which is exactly the sort of system effect a headline warm benchmark can hide. citeturn335854search2

If the project eventually needs a pretrained transformer, do not write an entire transformer runtime first. Compare ONNX Runtime Web and Transformers.js as host adapters. ONNX Runtime Web explicitly supports CPU/Wasm and GPU-class browser execution providers; Transformers.js is designed to run pretrained transformer models from JavaScript and supports low-bit model variants. citeturn178844search13turn178844search30turn178844search9 A custom runtime becomes justified only if measured bundle/runtime overhead from those systems materially violates the project’s goals.

## Orkestrel integration, safety, and developer ergonomics

The model should integrate into the ecosystem **at the seam whose semantics already match it**, rather than creating one universal “AI” interface.

For `agent`, a bounded classifier naturally fits `JudgeInterface` when it can honor the existing question semantics. The current contract accepts one state plus keyed typed questions; answers are closed-form probability distributions, and unsupported candidates can be represented as refusals rather than fabricated probabilities. citeturn825583view1turn825583view2 A local adapter could therefore be:

```ts
import type {
	JudgeInterface,
	JudgeRequest,
	JudgeResult,
} from '@orkestrel/agent'

export interface LocalJudgeOptions {
	readonly id: string
	readonly artifact: LearnArtifact
	readonly task: JudgeTaskInterface
}

export class LocalJudge implements JudgeInterface {
	readonly id: string
	readonly name = 'Local'
	readonly model: string

	async ask(
		request: JudgeRequest,
		signal: AbortSignal,
	): Promise<JudgeResult> {
		signal.throwIfAborted()

		// 1. task checks whether this artifact supports each question
		// 2. feature adapter converts the state + supplied choices
		// 3. predictor returns probabilities
		// 4. calibration and refusal policy are applied
		// 5. ordinary JudgeResult is returned
	}
}
```

The adapter must **refuse unsupported semantic questions**. A model trained to select execution routes cannot answer an arbitrary `choice` question merely because both have the same structural form. The `task.id`, `task.revision` and artifact identity prevent structural type compatibility from being mistaken for semantic compatibility.

For an agent tool whose actual operation is deterministic—“evaluate these 200 subjects with this `reason` definition”—the cost model belongs inside the tool handler, not necessarily behind `JudgeInterface`. The application asks the local predictor for route costs and then executes the chosen legal implementation. `reason` retains exact computation, while `worker` retains parallel execution. citeturn123008view4turn123008view6

For `interpret`, experiment with learned models only at existing semantics. The current extractor classifies an intent and extracts numeric literals synchronously. citeturn123008view5 A small local intent classifier could eventually replace or augment the deterministic classification portion if it materially improves held-out language coverage while preserving synchronous latency. A pretrained semantic encoder that requires async initialization should instead be composed before the synchronous stage or behind a new explicitly asynchronous consumer.

For `contract`, use one shape as the source of truth for artifacts, worker messages, imported study data and browser exports. Contract’s shape system already supports arrays, literals, unions, optional/nullable values, closed object behavior and JSON-compatible validation. citeturn825583view3 This is more valuable than adding Zod, JSON Schema generators, or another validator simply because most ML examples do so.

For `study`, every promoted model should be evaluated as an **arm**, not simply unit-tested. Study’s types preserve grading separately from execution and explicitly allow `achieved`, `unsuccessful`, and `unknown` judgments, with missing evidence remaining unknown. citeturn825583view5 That is exactly the epistemic behavior needed here. An arm can be:

```text
baseline:inline
baseline:worker
baseline:threshold
baseline:formula
model:linear-v3
model:mlp-v5
model:trees-v1
```

The study should retain the actual artifact hash/identity in every trial. A result produced by `mlp-v5` must remain attributable to that artifact even if `mlp-v6` exists later.

Safety should be defined as **bounded authority**, not merely prediction quality. The hierarchy should be:

```mermaid
flowchart LR
    I["Untrusted / runtime state"] --> C["Contract"]
    C --> E["Eligibility rules"]
    E --> M["Model"]
    M --> K["Calibration gate"]

    K -->|"high-enough evidence"| A["Recommended choice"]
    K -->|"uncertain"| F["Abstain / fallback"]

    A --> P["Deterministic application policy"]
    F --> P
    P --> X["Authorized execution"]
```

The model never creates the candidate set and never grants authority. Deterministic code first establishes the **eligible** candidates. The model ranks only those candidates. Low confidence, unsupported task identity, malformed features, out-of-range values, host mismatch or calibration failure should lead to abstention. This resembles TypeSafe’s general recommendation that software use probability thresholds to decide when to act versus defer, while Orkestrel’s own judge contract already has an explicit refusal path. citeturn654577search3turn825583view1

Developer ergonomics should remain intentionally small. A useful consumer API might be:

```ts
const artifact = loadArtifact(bytes, artifactShape)

const predictor = createPredictor(artifact)

const result = predictor.predict(features)
// { values: [...], confidence: 0.91 }

const decision = select({
	prediction: result,
	choices: ['inline', 'worker'],
	minimum: 0.85,
})
```

Training should feel similarly direct:

```ts
const result = train({
	kind: 'network',
	examples: training,
	validation,
	options: {
		hidden: 8,
		epochs: 800,
		rate: 0.01,
		seed: 42,
	},
	signal,
})

const artifact = calibrate(result.artifact, calibration)
```

Avoid a TensorFlow-like graph API unless multiple real models require arbitrary graphs. Avoid introducing a generalized optimizer registry until more than one optimizer is justified. Avoid a tensor object if arrays and typed-array slices express every operation. These recommendations follow Scaffold’s general preference for adding capabilities with real consumers, checking existing fleet ownership, and avoiding wrappers that merely rename another package’s semantics. citeturn123008view1

## Visualization and study UX

The browser study should become a **decision-model observatory**, not merely a training-loss demo. The primary user question is not “is the loss decreasing?” but “when does this learned mechanism actually improve a real Orkestrel decision?”

The top-level view should present the complete experiment:

```text
┌────────────────────────────────────────────────────────────┐
│ Orkestrel Learn Study             artifact: mlp-2026-11… │
│ Node / Browser · CPU / Worker · session 8                │
├───────────────────────┬────────────────────────────────────┤
│ Decision quality      │ Runtime                            │
│ Regret      1.8 ms    │ Prediction p50       0.041 ms    │
│ Accuracy       93%    │ Prediction p95       0.073 ms    │
│ Coverage       78%    │ Artifact              3.2 KiB    │
│ Calibration ECE ...   │ Peak retained ...                │
├───────────────────────┴────────────────────────────────────┤
│ [Policy regret by workload]                               │
│                                                          │
│ inline ───────────────                                    │
│ worker         ─────────────                              │
│ model    ──●──●────●──●────────                           │
├────────────────────────────────────────────────────────────┤
│ Confidence → coverage → error                             │
├────────────────────────────────────────────────────────────┤
│ Workload inspector                                       │
│ actual inline  12.4 ms | actual worker 8.1 ms            │
│ predicted      11.8 ms | predicted      8.6 ms            │
│ decision: worker | regret: 0 | accepted: yes              │
└────────────────────────────────────────────────────────────┘
```

The most important chart is **regret, not training loss**. Plot each workload on the x-axis and the extra elapsed cost paid by each policy on the y-axis. This makes “the model predicted both costs slightly wrong but still selected the correct route” visibly different from “the regression looks good but selected the slower route.” Learned cost-model research evaluates cost models through their ability to improve downstream choices, so this chart aligns the visualization with the research objective. citeturn101820search1turn101820search4

The second chart should be **risk versus coverage**. Sort evaluation cases by confidence, sweep the acceptance threshold, and plot accepted fraction against error/regret among accepted cases. That makes abstention behavior understandable and maps directly onto selective-classification research. citeturn203919search6turn203919search3

The third chart should be a **prediction-versus-observation scatterplot** for cost models, with an `actual = predicted` diagonal. Encode the selected path separately in the tooltip rather than by relying exclusively on color. The important outliers are cases where the ordering of alternatives reverses, not simply cases with large absolute prediction error.

The fourth should be a **crossover surface**. For execution placement, x-axis can be batch size, y-axis can be static workload complexity, and each sampled point can indicate which route was actually fastest. Overlay the model’s inferred decision boundary. If a simple threshold cleanly divides the space, the visualization makes the neural model’s lack of value obvious.

The fifth should be a **host waterfall**:

```mermaid
gantt
    title Complete decision latency
    dateFormat x
    axisFormat %L ms

    section Model
    Feature extraction :0, 1
    Prediction         :1, 2
    Policy             :2, 3

    section Execution
    Queue / dispatch   :3, 6
    Compute            :6, 18
    Return / validate  :18, 20
```

The implementation should render real measured data rather than static diagrams; the Mermaid above is the conceptual layout. Browser workers have explicit startup and communication costs, so separating feature time, prediction time, dispatch time and execution time is necessary to determine where an apparent win originates. citeturn203919search2

The study should also expose **artifact provenance** in the UI: task revision, feature revision, model family, parameter count, artifact bytes, training split identity, calibration split identity, seed and source commit. That turns the visual application into an experimental record rather than a dashboard detached from reproducibility.

For handoff and reports, every chart should support **Export SVG** for inspectable vector output and **Export PNG** for quick sharing. Suggested export names are `regret-by-policy.svg`, `risk-coverage.svg`, `prediction-observation.svg`, `decision-surface.svg`, `latency-waterfall.svg`, and PNG equivalents. SVG should be generated from the same underlying study data and labels as the live view; PNG should be a rasterization of that representation, not a separately maintained chart.

The complete UX flow should be:

```mermaid
flowchart LR
    A["Collect"] --> B["Inspect observations"]
    B --> C["Train"]
    C --> D["Calibrate"]
    D --> E["Evaluate"]
    E --> F["Compare policies"]
    F --> G["Inspect failures"]
    G --> H["Export artifact"]
    G --> A
```

This keeps the project faithful to the underlying scientific workflow. Training is only one step; evaluation and failure inspection are where the model earns promotion.

## Experimental roadmap and prioritized research sources

The experiments should proceed in increasing order of semantic complexity. Each stage should have a **stop condition**: if an ordinary deterministic method reaches the target at lower total cost, do not make the model more sophisticated merely to preserve an ML narrative.

**Immediate experiment — establish a real placement crossover.** Extend the current cost study until the legal execution routes genuinely trade places on held-out inputs. Use actual `reason` workloads, vary batch size and structural complexity, reuse `@orkestrel/worker/server` for CPU-parallel Node work, and record paired route costs. `reason` gives a deterministic correctness oracle and the Worker package gives a real pool/thread implementation, so the experiment can isolate decision quality from result correctness. citeturn123008view4turn123008view6 Compare always-inline, always-worker, a single crossover threshold, a hand/fitted analytical formula, linear regression, the existing MLP, and then a compact tree ensemble. Do **not** add WebGPU yet.

**Next experiment — compact tree ensemble.** The literature creates a strong prior that a bounded systems-cost problem may be particularly tree-friendly because features are heterogeneous and decision surfaces can have abrupt thresholds. citeturn178844search0 Implement a deliberately constrained tree model—bounded depth, bounded tree count, no external runtime—and compare artifact bytes, training time, prediction time and regret with the MLP. If trees win, let them become the default; the goal is a good decision capability, not specifically a neural network.

**Next experiment — generic closed-set ranking.** Refactor the proven predictor into state/candidate feature scoring, then build a second consumer that ranks already-retrieved repository evidence. This tests whether the core is genuinely reusable outside scheduling. Keep retrieval deterministic initially; train only the candidate scorer. Evaluate held-out repositories or task families, not random snippets from the same repository.

**Next experiment — language without generation.** Use `interpret` as the natural bounded-language consumer. First test engineered lexical/structural features with linear/tree/MLP models. If they plateau, introduce a frozen small semantic encoder and linear head. SetFit demonstrates that promptless few-shot classification using pretrained sentence representations can be effective, while modern distillation work shows a route for transferring supervision from expensive language models into cheap classifiers. citeturn995686academia36turn995686search1 At this stage, however, bundle size and encoder latency must be included in the score.

**Next experiment — retrieval-augmented decisions.** Give the decision model a small retrieved neighborhood of prior reviewed examples and compare it with the non-retrieval model. Retrieval wins only if its complete index, embedding, lookup and scoring cost improves held-out decision quality enough to justify itself. The 2025 TabM results are a useful warning that retrieval/attention complexity does not automatically improve structured prediction efficiency. citeturn178844search2

**Only then test a tiny transformer.** The research case for tiny transformers is strongest when raw sequence structure itself is the missing information. MobileLLM shows that deep/thin architecture, embedding sharing and grouped-query attention can improve sub-billion-parameter on-device language models, but its 125M/350M scale is still many orders of magnitude beyond an 8-hidden-unit decision MLP. citeturn101820academia24 Treat transformer support as a new runtime class rather than a small extension of the MVP.

**Generative expansion gate.** Add generation only after a Study demonstrates a recurring task where closed-set decisions plus ordinary Orkestrel code cannot express the required output. Generation should remain an `agent` provider responsibility, while the small decision model can continue routing, filtering, ranking, judging, or determining when generation is needed. `agent`’s current types already explicitly characterize the judge as the sibling of, rather than a replacement for, `ProviderInterface`. citeturn825583view0turn825583view1

The research sources I would keep closest to the project are the following:

- **Orkestrel Scaffold `AGENTS.md`** — the authoritative architectural and development constraints, especially types-first APIs and core/browser/server boundaries. [Source](https://github.com/orkestrel/scaffold/blob/main/AGENTS.md) citeturn123008view0turn123008view1
- **Orkestrel Agent `types.ts`** — the strongest existing seam for Jev-like typed probabilistic decisions. [Source](https://github.com/orkestrel/agent/blob/main/src/core/types.ts) citeturn825583view1
- **Orkestrel Reason, Interpret, Worker and Study guides** — these define which responsibilities the new capability should not absorb. [Reason](https://github.com/orkestrel/scaffold/blob/main/guides/reason.md), [Interpret](https://github.com/orkestrel/scaffold/blob/main/guides/interpret.md), [Worker](https://github.com/orkestrel/scaffold/blob/main/guides/worker.md), [Study](https://github.com/orkestrel/scaffold/blob/main/guides/study.md). citeturn123008view4turn123008view5turn123008view6turn825583view5
- **TypeSafe / Jev introduction** — useful for the “typed decisions, probabilities, software-owned action” product model, while treating its published performance figures as vendor evidence. [Source](https://typesafe.ai/blog/introducing-system-one-models-and-jev) citeturn654577search2turn654577search3
- **Why do tree-based models still outperform deep learning on typical tabular data?** — the most important counterweight to defaulting to neural models. [NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html) citeturn178844search0
- **TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling** — evidence that simple MLP-based approaches deserve priority over attention-heavy tabular architectures. [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) citeturn178844search2
- **A Learned Performance Model for Tensor Processing Units** — strong precedent for learned cost models being judged through downstream decisions rather than prediction error alone. [Google Research / MLSys](https://research.google/pubs/a-learned-performance-model-for-tensor-processing-units/) citeturn101820search1
- **NLTSP** and **WACO** — useful recent cost-model work emphasizing cheap feature extraction and workload-aware prediction. citeturn101820search4turn101820search0
- **A Gentle Introduction to Conformal Prediction** — a practical theoretical basis for uncertainty sets and calibrated abstention around arbitrary predictors. [arXiv](https://arxiv.org/abs/2107.07511) citeturn203919academia5
- **Selective Classification via One-Sided Prediction** — useful framing for measuring the accuracy/coverage trade-off of abstention. citeturn203919search6
- **SetFit** and **Performance-Guided LLM Knowledge Distillation** — practical references if the project moves from structured features into bounded text classification without immediately adopting generation. citeturn995686academia36turn995686search1
- **MobileLLM** — a useful upper-bound reference for what a genuinely language-capable on-device model looks like, and therefore evidence that a transformer belongs much later in this roadmap. [Paper](https://arxiv.org/abs/2402.14905) citeturn101820academia24
- **ONNX Runtime Web**, **Transformers.js**, **SafeTensors**, **GGUF**, and the **WebGPU specification** — interoperability and serialization references to study before writing a larger custom runtime. citeturn178844search13turn178844search30turn178844search4turn178844search38turn203919search0
- **Handwired** — useful as a systems-design inspiration for fixed numerical programs and for its empirical reminder that accelerator value depends heavily on workload scale and data residency. [Docs](https://github.com/chenglou/handwired/blob/main/docs/README.md) citeturn335854search1turn335854search2

The central architectural recommendation is therefore quite narrow: **turn the current study into a general Orkestrel decision-learning primitive, add compact trees before adding transformers, make calibration and abstention first-class, and prove value through Study using decision regret and full system cost.** A tiny model earns expansion only when it demonstrably improves an existing Orkestrel capability after its own feature extraction, loading, memory, dispatch and prediction costs are charged to the result.