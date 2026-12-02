# Guides

A dual-axis index into this repository's guides, by concept and by directory.

## By concept

| Concept | Spec                   | Source                                                                                        | Tests                                                                                                                     |
| ------- | ---------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Infer   | [`infer.md`](infer.md) | [`src/core`](../src/core)<br>[`src/server`](../src/server)<br>[`src/browser`](../src/browser) | [`tests/src`](../tests/src)<br>[`tests/services/ollama`](../tests/services/ollama)<br>[`tests/studies`](../tests/studies) |

## By directory

| Directory     | Guide                  |
| ------------- | ---------------------- |
| `src/core`    | [`infer.md`](infer.md) |
| `src/server`  | [`infer.md`](infer.md) |
| `src/browser` | [`infer.md`](infer.md) |

## Mirrored dependency guides

[`infer.md`](infer.md) is the only guide sourced here. Every other file in this directory is a
byte-identical mirror of a dependency's own guide, documenting that package's surface rather than
anything sourced in this repository, and kept here so a reader can follow a boundary this package
crosses without leaving the guide set.

The runtime dependencies are `@orkestrel/agent` ([`agent.md`](agent.md)), whose `JudgeInterface`
the infer judge implements and whose `ProviderInterface` the infer provider implements;
`@orkestrel/contract` ([`contract.md`](contract.md)), whose contracts
admit the head record and whose guards narrow every foreign value; `@orkestrel/codec`
([`codec.md`](codec.md)), whose codings decode GGUF strings and encode digests; and
`@orkestrel/timeout` ([`timeout.md`](timeout.md)), whose deadline bounds each thread host's start.

The development dependencies carry mirrors for the same reason: [`guide.md`](guide.md) for
`@orkestrel/guide`, which powers this repository's guides-parity suite (`tests/guides.test.ts`);
[`scaffold.md`](scaffold.md) for `@orkestrel/scaffold`, which supplies the shared file set,
configuration, and audit verbs; and [`browser.md`](browser.md), [`probe.md`](probe.md), and
[`test.md`](test.md) for the packages this repository's test infrastructure drives.

Refresh a mirror from its own repository rather than editing it here: a rewritten copy is a
translation, and no comparison against the fetched bytes can check it.
