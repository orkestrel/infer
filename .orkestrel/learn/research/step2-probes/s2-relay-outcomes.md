# s2-relay: outcomes, fixed before any run

Question: does the fleet's relay (`@orkestrel/agent`: `createRelay` on the server end,
`createRelayProvider` on the page end) carry learn's provider unchanged on the tiny chat base, and
are its refusals the ones it declares? The two ends meet through the `fetch` option, in one Node
process, with no socket. Design: `.orkestrel/learn/designs/both-hosts.md` claim 14 and § 8 F5.

Words used here. The **hop** is one call from the page end through the relay handler to learn's
provider and back. A **direct** call is the same call on learn's provider without the relay. A
**seeded** provider draws the same tokens on each call. A **control** is a case that must fail, which
shows the probe can fail.

## Setup

- Base: `buildTinyChatBase()` (`tests/setup.ts`), the tiny decoder with a chat template. `buildTinyBase()`
  carries no template, so learn's provider refuses it.
- Backbone: strict, `SerialExecutor`. Provider: sampler seed 7, learn's default temperature 0.8, at
  most 12 generated tokens.
- The upstream the relay holds is wrapped in a recorder that counts the calls reaching learn's
  provider and delegates each one unchanged.
- Readings go to `readings.jsonl` in this folder, one line each, written as read, before the row asserts.

## Rows and outcomes

An empty reply (no content, or no generated token) makes an equality row **unread**, never equal.

| Row | Reading | Outcome and what it means for the design |
| --- | --- | --- |
| `equal` | Seeded relayed deltas and result against direct ones, for a one-turn conversation and for a user, assistant, user conversation with no thinking | **equal**: both match strictly; claim 14's hand-off holds in Node, and the harness builds on the relay. **different**: a finding for the relay's owner or learn's provider, naming the differing member; the hand-off claim fails as stated and nothing works around it. |
| `compare` (control) | The comparison applied to pairs that must differ: the relayed reply of one prompt against the direct reply of another; a direct seed-8 reply against the seed-7 one | **different**: the comparison can fail. **equal** for either pair: the instrument is too weak on this base, and the `equal` row proves nothing until the pair is told apart. |
| `system` (the brief's control, must fail the hop) | A page `system` message, relay with no `system.accept` | **as declared**: the page gets `ProviderError`, code `HTTP`, status `422`, the message names `messages[0]`, and the upstream is not called; the direct call with the same messages answers. The harness sends no page system message, or the server admits one. **not as declared**: finding for the relay's owner. |
| `admitted` | The same messages, relay with `system.accept: true` | **equal** to direct: the `422` came from the policy alone. **different** or refused: finding; the option does not open the hop. |
| `tools` | One page tool definition, relay with no `tools` option | **as declared**: status `422`, code `HTTP`, the message names `tools[0]` and the tool's name, upstream not called. **not as declared**: finding. |
| `cap-page` | Through the page end, a request whose sent body is exactly 1,048,576 bytes, default limit | **as declared**: status `413`, code `HTTP`, upstream not called. **not as declared** (any other status or a reply): finding. A sent length other than 1,048,576 makes the row unread. |
| `cap-edge` | Direct handler calls: a short valid request padded with trailing spaces to 1,048,575 bytes, and to 1,048,576 bytes | **as declared**: the shorter answers `200` with a result frame equal to the direct result; the longer answers `413` with an empty body. The pair is the control for `cap-page`: one byte changes the answer. **not as declared**: finding. |
| `upstream` | A request with `options.schema`, which learn refuses with a `LearnError` | **as declared**: the direct call throws a `LearnError` (`ARGUMENT`); the page gets `ProviderError`, code `PROVIDER`, message `relay provider failed`; the response text is one `error` frame holding only that message. The harness cannot read learn's refusal code across the hop and must check what it can before sending, or show the fixed text. **not as declared** (learn's text reaches the page): finding. |
| `unseeded` (observation) | One relayed reply and one direct reply with no seed | **different**: shows why the hand-off comparison needs a seed. **equal**: a chance agreement on this tiny base; reported, not repeated, and it changes no criterion. This row fails only on an empty reply. |

## Probe failure

A refused provider construction, a harness error, or no collected test reads as **unread**, never as
a relay result. A fix to the probe itself is allowed inside this folder; a change to an outcome or a
control after a result exists is reported as a post-result change with its date and reason.

## Not covered

No browser, no socket, no HTTP server adapter, no `authorize` refusal, no cancel, no page tool that is
admitted, no earlier thinking, and no model larger than the tiny base.
