# Guides

The learner guide documents the package's public TypeScript surface. See the [campaign record](../.orkestrel/learn/README.md) for the private cost experiment, the on-demand Study proof, the research, and the next step.

## By concept

The public surface has one owner:

| Concept    | Spec                | Source                  | Tests                               |
| ---------- | ------------------- | ----------------------- | ----------------------------------- |
| Regression | [Learner](learn.md) | [src/core](../src/core) | [tests/src/core](../tests/src/core) |

The application has no published browser or server import.

## By directory

Each directory has a distinct responsibility:

| Directory                         | Responsibility                                               | Guide                                                       | Tests                                              |
| --------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------- | -------------------------------------------------- |
| [src/core](../src/core)           | Portable fitting, prediction, validation, and serialization  | [Learner](learn.md)                                         | [Core tests](../tests/src/core)                    |
| [app/core](../app/core)           | Reason workloads, measurement protocol, features, and replay | [Application](../.orkestrel/learn/designs/application.md)   | [Application tests](../tests/app/core)             |
| [app/browser](../app/browser)     | Browser workers, controls, SVG charts, and JSON export       | [Application](../.orkestrel/learn/designs/application.md)   | [Browser tests](../tests/app/browser)              |
| [app/server](../app/server)       | Node worker pool and command                                 | [Application](../.orkestrel/learn/designs/application.md)   | [Node tests](../tests/app/server)                  |
| [src/styles](../src/styles)       | Sass tokens and study presentation                           | [Interface](../.orkestrel/learn/designs/interface.md)       | [Style tests](../tests/src/styles)                 |
| [configs](../configs)             | Scaffold build and verification configuration                | [Scaffold](scaffold.md)                                     | [Configuration tests](../tests/config.test.ts)     |
| [tests/studies](../tests/studies) | On-demand learner comparison through Study                   | [Learning comparison](../.orkestrel/learn/designs/study.md) | [Study proof](../tests/studies/regression.test.ts) |

## Convention authority

See [AGENTS.md](../AGENTS.md) for the Scaffold authority pointer. The installed `@orkestrel/scaffold` package also carries the ecosystem guides under its `dist/host/guides` directory. Dependency guides describe the owning package; this project does not redefine their APIs.
