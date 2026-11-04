# Guides

The learner guide documents the package's public TypeScript surface. See the [campaign record](../.orkestrel/learn/README.md) for the private cost experiment, the on-demand Study proof, the research, and the next step.

## By concept

The public surface has one owner:

| Concept                  | Spec                | Source                  | Tests                           |
| ------------------------ | ------------------- | ----------------------- | ------------------------------- |
| Decisions and regression | [Learner](learn.md) | [src/core](../src/core) | [Core tests](../tests/src/core) |

The application has no published server import.

## By directory

Each directory has a distinct responsibility:

| Directory                         | Responsibility                                                  | Guide                                                       | Tests                                              |
| --------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------- | -------------------------------------------------- |
| [src/core](../src/core)           | Decisions, questions, regression, validation, and serialization | [Learner](learn.md)                                         | [Core tests](../tests/src/core)                    |
| [app/core](../app/core)           | Reason workloads, measurement protocol, features, and replay    | [Application](../.orkestrel/learn/designs/application.md)   | [Application tests](../tests/app/core)             |
| [app/server](../app/server)       | Node worker pool and command                                    | [Application](../.orkestrel/learn/designs/application.md)   | [Node tests](../tests/app/server)                  |
| [configs](../configs)             | Scaffold build and verification configuration                   | [Scaffold](scaffold.md)                                     | [Configuration tests](../tests/config.test.ts)     |
| [tests/studies](../tests/studies) | On-demand learner comparison through Study                      | [Learning comparison](../.orkestrel/learn/designs/study.md) | [Study proof](../tests/studies/regression.test.ts) |

## Convention authority

See [AGENTS.md](../AGENTS.md) for the Scaffold authority pointer. The installed `@orkestrel/scaffold` package also carries the ecosystem guides under its `dist/host/guides` directory. Dependency guides describe the owning package; this project does not redefine their APIs.

## Dependency reference

The family guides are byte-identical mirrors of their owning packages:

- [Interpretation](interpret.md): message reading, entities, provenance, and questions.
- [Programs](program.md): qualification, rating, and authority execution.
- [Qualification](qualifier.md): eligibility rules and rulings.
- [Rating](rater.md): quantitative lines and amounts.
- [Reasoning](reason.md): logical and quantitative definitions.
- [Contracts](contract.md): shapes, guards, faults, and JSON boundaries.
- [Emitters](emitter.md): operation observers and lifecycle.
