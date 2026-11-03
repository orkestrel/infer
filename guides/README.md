# Guides

The learner guide documents the package's public TypeScript surface. The application guide documents the private browser and Node cost experiment. The learning comparison guide documents its separate on-demand numerical Study proof. See the [handoff](../HANDOFF.md) and [research decisions](../RESEARCH.md) for the user intent, evidence, and continuation sequence.

## Research handoff

Read [MODEL.md](../MODEL.md) for the implemented equations, [PLAN.md](../PLAN.md) for acceptance gates, [sources](../research/sources.md) for provenance, and [revision verification](../reports/revision.md) for the current check boundary.

## By concept

The public surface has one owner:

| Concept    | Spec                | Source                  | Tests                               |
| ---------- | ------------------- | ----------------------- | ----------------------------------- |
| Regression | [Learner](learn.md) | [src/core](../src/core) | [tests/src/core](../tests/src/core) |

The [study guide](../APPLICATION.md) explains measurement, training, replay, cancellation, and the visual controls. The application has no published browser or server import. The [handoff](../HANDOFF.md) records the delivered state and the next experiment.

The [learning comparison guide](../STUDY.md) covers the declared curve comparison, negative controls, and native result retention. Its source is [the Study harness](../tests/setupStudy.ts), with [grader controls](../tests/setupStudy.test.ts) and [the execution proof](../tests/studies/regression.test.ts).

## By directory

Each directory has a distinct responsibility:

| Directory                         | Responsibility                                               | Guide                                         | Tests                                              |
| --------------------------------- | ------------------------------------------------------------ | --------------------------------------------- | -------------------------------------------------- |
| [src/core](../src/core)           | Portable fitting, prediction, validation, and serialization  | [Learner](learn.md)                           | [Core tests](../tests/src/core)                    |
| [app/core](../app/core)           | Reason workloads, measurement protocol, features, and replay | [Study](../APPLICATION.md)                    | [Study tests](../tests/app/core)                   |
| [app/browser](../app/browser)     | Browser workers, controls, SVG charts, and JSON export       | [Study](../APPLICATION.md)                    | [Browser tests](../tests/app/browser)              |
| [app/server](../app/server)       | Node worker pool and command                                 | [Study](../APPLICATION.md)                    | [Node tests](../tests/app/server)                  |
| [src/styles](../src/styles)       | Sass tokens and study presentation                           | [Design](../DESIGN.md)                        | [Style tests](../tests/src/styles)                 |
| [configs](../configs)             | Scaffold build and verification configuration                | [Study](../APPLICATION.md#verify-the-project) | [Configuration tests](../tests/config.test.ts)     |
| [reference](../reference)         | Preserved feasibility evidence                               | [Reference](../reference/README.md)           | Historical record                                  |
| [tests/studies](../tests/studies) | On-demand learner comparison through Study                   | [Learning comparison](../STUDY.md)            | [Study proof](../tests/studies/regression.test.ts) |

## Convention authority

See [AGENTS.md](../AGENTS.md) for the Scaffold authority pointer. The installed `@orkestrel/scaffold` package also carries the ecosystem guides under its `dist/host/guides` directory. Dependency guides describe the owning package; this project does not redefine their APIs.
