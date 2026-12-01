# LearnProvider

How does `LearnProvider` admit requests, key conversation slots, stream deltas, and settle cancellations across template, chat-format, and vision configurations?

## Reading

Every row matches a live `(mode, request)` observation when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`result`, `slot`, `deltas`), and overlapping active rows must agree on every outcome key.

## Axes

| column  | part      | from                                                                                                    |
| ------- | --------- | ------------------------------------------------------------------------------------------------------- |
| mode    | condition | Provider configuration (`template`, `format`, `vision`)                                                 |
| request | condition | Request shape (`plain`, `schema`, `tools`, `think`, `images`, `stream`, `abort-before`, `abort-during`) |
| result  | outcome   | Settled call outcome (`ok`, `argument`, `abort-empty`, `abort-partial`)                                 |
| slot    | outcome   | Cache slot key passed to the backbone (`first-id`, `unkeyed`)                                           |
| deltas  | outcome   | Stream delta emission before settlement (`streamed`, `silent`)                                          |

## Admission

| id          | mode               | request      | result        | slot     | deltas   | why                                                                                                                 | state | today |
| ----------- | ------------------ | ------------ | ------------- | -------- | -------- | ------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| provider-1  |                    | plain        | ok            | first-id | streamed | Every provider configuration admits a plain text turn and keys the backbone slot by messages[0].id                  | holds |       |
| provider-2  |                    | schema       | ok            | first-id | streamed | Structured output schema requests are admitted in every provider configuration and enforce the compiled schema mask | holds |       |
| provider-3  | template           | tools        | argument      | unkeyed  | silent   | Tool definitions reject with ARGUMENT when the provider has no chat format                                          | holds |       |
| provider-4  | format \| vision   | tools        | ok            | first-id | streamed | Tool definitions are admitted and forwarded to the format when the provider holds a chat format                     | holds |       |
| provider-5  | template           | think        | argument      | unkeyed  | silent   | Reasoning requests with think set to true reject with ARGUMENT when the provider has no chat format                 | holds |       |
| provider-6  | format \| vision   | think        | ok            | first-id | streamed | Reasoning requests with think set to true are admitted when the provider holds a chat format                        | holds |       |
| provider-7  | template \| format | images       | argument      | unkeyed  | silent   | Image attachments reject with ARGUMENT when the provider has no image encoder                                       | holds |       |
| provider-8  | vision             | images       | ok            | first-id | streamed | Image attachments are encoded and admitted when the provider holds both a chat format and an image encoder          | holds |       |
| provider-9  |                    | stream       | ok            | first-id | streamed | Streaming emits settled deltas matching the assembled result and keys the backbone slot by messages[0].id           | holds |       |
| provider-10 |                    | abort-before | abort-empty   | unkeyed  | silent   | A signal aborted before the call throws ProviderAbortError with empty content and runs no backbone forward          | holds |       |
| provider-11 |                    | abort-during | abort-partial | first-id | streamed | A signal aborted during generation throws ProviderAbortError carrying streamed partial text and usage               | holds |       |
