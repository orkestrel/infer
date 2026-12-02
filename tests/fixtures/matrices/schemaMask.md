# SchemaMask

Answers what `compileSchemaGrammar` and `SchemaMask` admit, mask, or refuse across every supported JSON Schema construct, token split boundary, and decoding step.

## Reading

Every following row matches when all non-blank condition cells hold for the subject. Blank cells impose no check. Every matching active row fires, and overlapping active rows must agree on every outcome column. Rows marked `holds` describe active behavior verified against real `compileSchemaGrammar` and `SchemaMask` runs; rows marked `owed` name pending units; rows marked `out` record retired behavior.

## Axes

| column    | part      | from                                                                                   |
| --------- | --------- | -------------------------------------------------------------------------------------- |
| construct | condition | JSON Schema family compiled by `compileSchemaGrammar`                                  |
| split     | condition | Token byte boundary alignment in `SchemaMask`                                          |
| step      | condition | Decoding position along a root JSON trajectory                                         |
| outcome   | outcome   | Compile refusal or end-of-sequence masking decision observed from `SchemaMask`         |
| validity  | outcome   | Whether the accumulated prefix parses as complete contract-valid JSON at this position |

## Compilation refusals

| id           | construct     | split | step | outcome | validity | why                                                                                          | state | today |
| ------------ | ------------- | ----- | ---- | ------- | -------- | -------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-1 | unsatisfiable |       |      | refused | absent   | Unsatisfiable schemas throw InferError with code ARGUMENT at compile time before generation. | holds |       |

## Non-accepting grammar steps

| id           | construct                                            | split | step                | outcome | validity   | why                                                                                                    | state | today |
| ------------ | ---------------------------------------------------- | ----- | ------------------- | ------- | ---------- | ------------------------------------------------------------------------------------------------------ | ----- | ----- |
| schemaMask-2 | object \| enum \| array \| number \| string \| union |       | opening \| interior | masked  | incomplete | Before root completion, non-accepting grammar states mask all tokenizer.ends token ids to `-Infinity`. | holds |       |

## Root completion steps

| id           | construct                                            | split                     | step    | outcome  | validity | why                                                                                                                             | state | today |
| ------------ | ---------------------------------------------------- | ------------------------- | ------- | -------- | -------- | ------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-3 | object \| enum \| array \| number \| string \| union | whole \| mid \| multibyte | closing | admitted | valid    | At root completion across whole, mid-literal, and split multi-byte UTF-8 tokens, tokenizer.ends is admitted and JSON validates. | holds |       |
