# Guides

The learner guide documents the package's public TypeScript surface. See the [campaign record](../.orkestrel/learn/README.md) for historical cost research and future model study work.

## By concept

The public surface has one owner:

| Concept   | Spec                  | Source                  | Tests                           |
| --------- | --------------------- | ----------------------- | ------------------------------- |
| Decisions | [Decisions](learn.md) | [src/core](../src/core) | [Core tests](../tests/src/core) |

## By directory

Each directory has a distinct responsibility:

| Directory               | Responsibility                                | Guide                   | Tests                                          |
| ----------------------- | --------------------------------------------- | ----------------------- | ---------------------------------------------- |
| [src/core](../src/core) | Decisions, questions, and result contracts    | [Decisions](learn.md)   | [Core tests](../tests/src/core)                |
| [configs](../configs)   | Scaffold build and verification configuration | [Scaffold](scaffold.md) | [Configuration tests](../tests/config.test.ts) |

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
