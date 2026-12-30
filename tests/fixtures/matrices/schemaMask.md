# SchemaMask

Answers what `compileSchemaGrammar` and `SchemaMask` admit, mask, refuse, space-limit, force, and cache-slot across every supported JSON Schema construct, token split boundary, decoding step, `compact` mode, and `forced` mode.

## Reading

Every following row matches when all non-blank condition cells hold for the subject. Blank cells impose no check. Every matching active row fires, and overlapping active rows must agree on every outcome column. Rows marked `holds` describe active behavior verified against real `compileSchemaGrammar` and `SchemaMask` runs; rows marked `owed` name pending units; rows marked `out` record retired behavior. Fine-grained bounded string interior/closing routing lives in `schemaMaskString.md`.

## Axes

| column    | part      | from                                                                                                                 |
| --------- | --------- | -------------------------------------------------------------------------------------------------------------------- |
| construct | condition | JSON Schema family compiled by `compileSchemaGrammar`                                                                |
| split     | condition | Token byte boundary alignment in `SchemaMask`                                                                        |
| step      | condition | Decoding position along a root JSON trajectory                                                                       |
| compact   | condition | `SchemaMaskOptions.compact` (`false` = allow whitespace up to `SCHEMA_SPACE_LIMIT`, `true` = forbid outside strings) |
| forced    | condition | `SchemaMaskOptions.forced` (`false` = `force()` disabled, `true` = BPE-safe forcing enabled)                         |
| outcome   | outcome   | Compile refusal or end-of-sequence masking decision observed from `SchemaMask`                                       |
| validity  | outcome   | Whether the accumulated prefix parses as complete contract-valid JSON at this position                               |
| space     | outcome   | Structural whitespace limit (`absent`, `bounded` = `SCHEMA_SPACE_LIMIT`, `zero` = `0`)                               |
| forcing   | outcome   | Whether `force()` is enabled (`absent`, `disabled`, `enabled`)                                                       |
| cacheSlot | outcome   | Shared cache slot suffix `${vocabulary}:${compact ? '1' : '0'}` (`absent`, `zero`, `one`)                            |

## Compilation refusals

| id           | construct     | split | step | compact | forced | outcome | validity | space  | forcing | cacheSlot | why                                                                                                 | state | today |
| ------------ | ------------- | ----- | ---- | ------- | ------ | ------- | -------- | ------ | ------- | --------- | --------------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-1 | unsatisfiable |       |      |         |        | refused | absent   | absent | absent  | absent    | Unsatisfiable schemas throw `InferError` with code `ARGUMENT` at compile time before mask creation. | holds |       |

## Non-accepting grammar steps

| id           | construct                                            | split | step                | compact | forced | outcome | validity   | space   | forcing  | cacheSlot | why                                                                                                                              | state | today |
| ------------ | ---------------------------------------------------- | ----- | ------------------- | ------- | ------ | ------- | ---------- | ------- | -------- | --------- | -------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-2 | object \| enum \| array \| number \| string \| union |       | opening \| interior | false   | false  | masked  | incomplete | bounded | disabled | zero      | Non-accepting steps mask `tokenizer.ends` to `-Infinity`, allow bounded whitespace, disable `force()`, and bind cache slot `:0`. | holds |       |
| schemaMask-4 | object \| enum \| array \| number \| string \| union |       | opening \| interior | true    | false  | masked  | incomplete | zero    | disabled | one       | Compact non-accepting steps mask `tokenizer.ends`, set `#spaceLimit = 0`, disable `force()`, and isolate caches in slot `:1`.    | holds |       |
| schemaMask-6 | object \| enum \| array \| number \| string \| union |       | opening \| interior | false   | true   | masked  | incomplete | bounded | enabled  | zero      | Non-compact forced steps mask `tokenizer.ends`, allow bounded whitespace, enable `force()`, and bind cache slot `:0`.            | holds |       |
| schemaMask-8 | object \| enum \| array \| number \| string \| union |       | opening \| interior | true    | true   | masked  | incomplete | zero    | enabled  | one       | Compact forced steps mask `tokenizer.ends`, forbid structural whitespace, enable `force()`, and isolate caches in slot `:1`.     | holds |       |

## Root completion steps

| id           | construct                                            | split                     | step    | compact | forced | outcome  | validity | space   | forcing  | cacheSlot | why                                                                                                                                   | state | today |
| ------------ | ---------------------------------------------------- | ------------------------- | ------- | ------- | ------ | -------- | -------- | ------- | -------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| schemaMask-3 | object \| enum \| array \| number \| string \| union | whole \| mid \| multibyte | closing | false   | false  | admitted | valid    | bounded | disabled | zero      | Root completion across whole/mid/multibyte tokens admits `tokenizer.ends` with bounded whitespace, disabled `force()`, and slot `:0`. | holds |       |
| schemaMask-5 | object \| enum \| array \| number \| string \| union | whole \| mid \| multibyte | closing | true    | false  | admitted | valid    | zero    | disabled | one       | Compact root completion admits `tokenizer.ends` with `#spaceLimit = 0`, disabled `force()`, and isolated cache slot `:1`.             | holds |       |
| schemaMask-7 | object \| enum \| array \| number \| string \| union | whole \| mid \| multibyte | closing | false   | true   | admitted | valid    | bounded | enabled  | zero      | Non-compact forced root completion admits `tokenizer.ends` with bounded whitespace, enabled `force()`, and cache slot `:0`.           | holds |       |
| schemaMask-9 | object \| enum \| array \| number \| string \| union | whole \| mid \| multibyte | closing | true    | true   | admitted | valid    | zero    | enabled  | one       | Compact forced root completion admits `tokenizer.ends` with `#spaceLimit = 0`, enabled `force()`, and isolated cache slot `:1`.       | holds |       |
