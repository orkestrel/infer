# InferProvider

How does `InferProvider` admit requests, key conversation slots, stream deltas, enforce deadlines and truncation, and settle cancellations across template, chat-format, and vision configurations?

## Reading

Every following row matches a live `(mode, request)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`result`, `slot`, `deltas`), and overlapping active rows must agree on every outcome key.

## Axes

| column  | part      | from                                                                                                                                |
| ------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| mode    | condition | Provider configuration (`template`, `format`, `vision`)                                                                             |
| request | condition | Request shape (`plain`, `schema`, `tools`, `think`, `spanned`, `images`, `stream`, `truncate`, `timeout`, `aborted`, `interrupted`) |
| result  | outcome   | Settled call outcome (`ok`, `argument`, `empty`, `partial`)                                                                         |
| slot    | outcome   | Cache slot key passed to the backbone (`keyed`, `unkeyed`)                                                                          |
| deltas  | outcome   | Stream delta emission before settlement (`streamed`, `silent`)                                                                      |

## Admission

| id          | mode               | request     | result   | slot    | deltas   | why                                                                                                                        | state | today |
| ----------- | ------------------ | ----------- | -------- | ------- | -------- | -------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| provider-1  |                    | plain       | ok       | keyed   | streamed | Every provider configuration admits a plain text turn and keys the backbone slot by messages[0].id                         | holds |       |
| provider-2  |                    | schema      | ok       | keyed   | streamed | Structured output schema requests are admitted in every provider configuration and enforce the compiled schema mask        | holds |       |
| provider-3  | template           | tools       | argument | unkeyed | silent   | Tool definitions reject with ARGUMENT when the provider has no chat format                                                 | holds |       |
| provider-4  | format \| vision   | tools       | ok       | keyed   | streamed | Tool definitions are admitted and forwarded to the format when the provider holds a chat format                            | holds |       |
| provider-5  | template           | think       | ok       | keyed   | streamed | Reasoning requests with think set to true render through the template and split think tags in template mode                | holds |       |
| provider-6  | format \| vision   | think       | ok       | keyed   | streamed | Reasoning requests with think set to true are admitted when the provider holds a chat format                               | holds |       |
| provider-7  | format             | spanned     | ok       | keyed   | streamed | Reasoning beside a structured output schema runs through a span mask on the base whose closing think tag is one special id | holds |       |
| provider-15 | template \| vision | spanned     | argument | unkeyed | silent   | Reasoning beside a structured output schema rejects with ARGUMENT on the bases whose closing think tag is no special id    | holds |       |
| provider-8  | template \| format | images      | argument | unkeyed | silent   | Image attachments reject with ARGUMENT when the provider has no image encoder                                              | holds |       |
| provider-9  | vision             | images      | ok       | keyed   | streamed | Image attachments are encoded and admitted when the provider holds both a chat format and an image encoder                 | holds |       |
| provider-10 |                    | stream      | ok       | keyed   | streamed | Streaming emits settled deltas matching the assembled result and keys the backbone slot by messages[0].id                  | holds |       |
| provider-11 |                    | truncate    | ok       | keyed   | streamed | Over-window prompts with truncation enabled trim leading rows to fit the backbone window and stream cleanly                | holds |       |
| provider-12 |                    | timeout     | partial  | keyed   | streamed | Per-call timeout expiring mid-stream throws ProviderAbortError carrying streamed partial text and usage                    | holds |       |
| provider-13 |                    | aborted     | empty    | unkeyed | silent   | A signal aborted before the call throws ProviderAbortError with empty content and runs no backbone forward                 | holds |       |
| provider-14 |                    | interrupted | partial  | keyed   | streamed | A signal aborted during generation throws ProviderAbortError carrying streamed partial text and usage                      | holds |       |
