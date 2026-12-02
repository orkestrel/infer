# Qwen35Parser

How does `Qwen35Parser` transition across `thinking`, `eating`, `content`, `collecting`, and `stopped` when streaming `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, plain text, split tags, malformed tool XML, and `stop()`?

## Reading

Every following row matches a live `(from, event)` transition when every populated condition cell matches the subject. Blank cells impose no check. Every active row (`state` is `holds`) concludes its outcome columns (`to`, `channel`, `calls`, `result`), and overlapping active rows must agree on every outcome key.

## Axes

| column  | part      | from                                                                                         |
| ------- | --------- | -------------------------------------------------------------------------------------------- |
| from    | condition | Parser state before the operation (`thinking`, `eating`, `content`, `collecting`, `stopped`) |
| event   | condition | Streaming chunk or lifecycle call issued to `Qwen35Parser`                                   |
| to      | outcome   | Parser state after the operation settles                                                     |
| channel | outcome   | Delta channel(s) emitted by the operation (`thinking`, `content`, `both`, `silent`)          |
| calls   | outcome   | Tool call extraction outcome (`parsed`, `empty`)                                             |
| result  | outcome   | Operation result (`ok`, `format`, `argument`)                                                |

## Transitions

| id              | from                                        | event                                                   | to         | channel  | calls  | result   | why                                                                                                        | state | today |
| --------------- | ------------------------------------------- | ------------------------------------------------------- | ---------- | -------- | ------ | -------- | ---------------------------------------------------------------------------------------------------------- | ----- | ----- |
| qwen35Parser-1  | thinking                                    | open \| plain \| end                                    | thinking   | thinking | empty  | ok       | Leading `<think>` is dropped and non-closing text in thinking settles on the thinking channel              | holds |       |
| qwen35Parser-2  | thinking                                    | whitespace                                              | thinking   | silent   | empty  | ok       | Leading white space in thinking is held while it can still precede `<think>`                               | holds |       |
| qwen35Parser-3  | thinking                                    | close                                                   | eating     | silent   | empty  | ok       | Closing `</think>` with only trailing white space enters the eating state to skip separating space         | holds |       |
| qwen35Parser-4  | thinking                                    | answer                                                  | content    | content  | empty  | ok       | Closing `</think>` followed by text transitions to content and emits the settled content delta             | holds |       |
| qwen35Parser-5  | thinking                                    | split                                                   | content    | both     | empty  | ok       | A `</think>` tag split across two chunks holds the prefix and settles thinking then content                | holds |       |
| qwen35Parser-6  | thinking                                    | begin                                                   | collecting | silent   | empty  | ok       | Opening `<tool_call>` before `</think>` closes thinking and enters tool-call collection                    | holds |       |
| qwen35Parser-7  | thinking                                    | call                                                    | content    | silent   | parsed | ok       | A complete `<tool_call>` block in thinking closes thinking, parses the call, and settles in content        | holds |       |
| qwen35Parser-8  | thinking                                    | malformed                                               | collecting | silent   | empty  | format   | A malformed `<tool_call>` XML body in thinking rejects with FORMAT                                         | holds |       |
| qwen35Parser-9  | eating                                      | open \| plain \| close \| answer \| end                 | content    | content  | empty  | ok       | First non-space text in eating exits eating into content and emits a content delta                         | holds |       |
| qwen35Parser-10 | eating                                      | whitespace                                              | eating     | silent   | empty  | ok       | White space in eating is discarded while keeping the parser in eating                                      | holds |       |
| qwen35Parser-11 | eating                                      | split                                                   | content    | content  | parsed | ok       | A `<tool_call>` split across chunks from eating trims prior space, emits content, and parses the call      | holds |       |
| qwen35Parser-12 | eating                                      | begin                                                   | collecting | silent   | empty  | ok       | Opening `<tool_call>` from eating enters tool-call collection without emitting content                     | holds |       |
| qwen35Parser-13 | eating                                      | call                                                    | content    | silent   | parsed | ok       | A complete `<tool_call>` block from eating parses the call and settles in content                          | holds |       |
| qwen35Parser-14 | eating                                      | malformed                                               | collecting | silent   | empty  | format   | A malformed `<tool_call>` XML body from eating rejects with FORMAT                                         | holds |       |
| qwen35Parser-15 | content                                     | open \| plain \| close \| answer \| end                 | content    | content  | empty  | ok       | Ordinary text in content stays in content and settles on the content channel                               | holds |       |
| qwen35Parser-16 | content                                     | whitespace                                              | content    | silent   | empty  | ok       | Trailing white space in content is held back in case `<tool_call>` follows it                              | holds |       |
| qwen35Parser-17 | content                                     | split                                                   | content    | content  | parsed | ok       | A `<tool_call>` split across chunks in content holds the partial tag, settles content, and parses the call | holds |       |
| qwen35Parser-18 | content                                     | begin                                                   | collecting | silent   | empty  | ok       | Opening `<tool_call>` in content enters tool-call collection                                               | holds |       |
| qwen35Parser-19 | content                                     | call                                                    | content    | silent   | parsed | ok       | A complete `<tool_call>` block in content extracts the typed tool call and remains in content              | holds |       |
| qwen35Parser-20 | content                                     | malformed                                               | collecting | silent   | empty  | format   | A malformed `<tool_call>` XML body in content rejects with FORMAT                                          | holds |       |
| qwen35Parser-21 | collecting                                  | open \| plain \| whitespace \| close \| answer \| begin | collecting | silent   | empty  | ok       | Chunks without `</tool_call>` stay buffered while collecting a tool call                                   | holds |       |
| qwen35Parser-22 | collecting                                  | split \| end                                            | content    | silent   | parsed | ok       | Completing `</tool_call>`, whole or split across chunks, parses the call and returns to content            | holds |       |
| qwen35Parser-23 | collecting                                  | call \| malformed                                       | collecting | silent   | empty  | format   | Closing `</tool_call>` with invalid or unclosed XML while collecting rejects with FORMAT                   | holds |       |
| qwen35Parser-24 | thinking \| eating \| content \| collecting | stop                                                    | stopped    | silent   | empty  | ok       | Stopping an active parser transitions to stopped and omits any incomplete held tag or unclosed call        | holds |       |
| qwen35Parser-25 | stopped                                     |                                                         | stopped    | silent   | empty  | argument | Any `read` or `stop` call after the parser has stopped rejects with ARGUMENT                               | holds |       |
