# SchemaMask

Answers what `compileSchemaGrammar` and `SchemaMask` admit, mask, or refuse across every supported JSON Schema construct, BPE token split boundary, and decoding step.

## Reading

Every row matches when all non-blank condition cells hold for the subject. Blank cells impose no check. Every matching active row fires, and overlapping active rows must agree on every outcome column. Rows marked `holds` describe active behavior verified against real `compileSchemaGrammar` and `SchemaMask` runs; rows marked `owed` name pending units; rows marked `out` record retired behavior.

## Axes

| column     | part      | from                                                                                   |
| ---------- | --------- | -------------------------------------------------------------------------------------- |
| construct  | condition | JSON Schema family compiled by `compileSchemaGrammar`                                  |
| tokenSplit | condition | BPE token byte boundary alignment in `SchemaMask`                                      |
| step       | condition | Decoding position along a root JSON trajectory                                         |
| outcome    | outcome   | Compile refusal or EOS masking decision observed from `SchemaMask`                     |
| validJSON  | outcome   | Whether the accumulated prefix parses as complete contract-valid JSON at this position |

## Compilation refusals

| id           | construct     | tokenSplit | step | outcome         | validJSON | why                                                                                          | state | today |
| ------------ | ------------- | ---------- | ---- | --------------- | --------- | -------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-1 | unsatisfiable |            |      | refusedArgument | absent    | Unsatisfiable schemas throw LearnError with code ARGUMENT at compile time before generation. | holds |       |

## Non-accepting grammar steps

| id           | construct                                                                      | tokenSplit | step                | outcome  | validJSON  | why                                                                                                    | state | today |
| ------------ | ------------------------------------------------------------------------------ | ---------- | ------------------- | -------- | ---------- | ------------------------------------------------------------------------------------------------------ | ----- | ----- |
| schemaMask-2 | objectRequired \| enum \| arrayItems \| numberBounds \| escapedString \| anyOf |            | opening \| interior | masksEOS | incomplete | Before root completion, non-accepting grammar states mask all tokenizer.ends token ids to `-Infinity`. | holds |       |

## Root completion steps

| id           | construct                                                                      | tokenSplit                                     | step              | outcome   | validJSON | why                                                                                                                             | state | today |
| ------------ | ------------------------------------------------------------------------------ | ---------------------------------------------- | ----------------- | --------- | --------- | ------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-3 | objectRequired \| enum \| arrayItems \| numberBounds \| escapedString \| anyOf | wholeToken \| midLiteral \| splitMultiByteUTF8 | closingAcceptsEOS | admitsEOS | valid     | At root completion across whole, mid-literal, and split multi-byte UTF-8 tokens, tokenizer.ends is admitted and JSON validates. | holds |       |
