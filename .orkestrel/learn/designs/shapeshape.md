# A nested `shape` in `@orkestrel/contract`

The ruling on the `analyst` pass of 2026-11-04, on `contract` `4dff475`, under `plan.md` O26. Five packages declare a definition's `shape` as `jsonShape()`, so a published contract and its guard disagree in both directions. This file holds the design that closes that gap.

## The gap, measured

- `is` admits `42`, `null`, `{}`, and `{type:'nonsense'}`, and `validateShape` refuses all four.
- `is` refuses a legal shape holding a `RegExp` `pattern`, and `validateShape` accepts it.
- `generate` produced a nested `shape` on 30 of 40 seeds, and `validateShape` accepted none of the 30.

## Routes

| Route | Ruling | Why |
| --- | --- | --- |
| A depth-bounded expansion of `ContractShape` | refused | Depth 3 emits 380,995 schema bytes, depth 4 passes `COMPILE_NODE_LIMIT`, and `contract` supports declaration depth 512, so it adds a second acceptance depth. |
| A category of its own | taken | The compiler already separates its schema, guard, parser, auditor, reporter, and generator families. |
| A refinement of `jsonShape` | refused | An intersection with JSON cannot accept a legal `RegExp` shape. |
| A refinement of `rawShape` | refused | Specifying its guard, parser, diagnostics, generator, and schema together is a category by another name. |
| Each package composing its guard over its contract | refused | It repairs one entry point and leaves the generator, parser, diagnostics, and schema disconnected. |
| A general lazy or recursive DSL | refused | `validateShape` already owns cycle, depth, and expansion checks. |

## Build

Add `shapeShape(options?)`, `ShapeShape`, and `ShapeShapeOptions`, and put `ShapeShape` in `ContractShape`, inferring `ContractShape`. Widen `validateShape` and the `ShapeValidator` constructor to take `unknown`.

| Stage | Behaviour |
| --- | --- |
| Declaration | A leaf with an optional `description` and no child edge. |
| `is` | A fresh contained validator pass, expansion refusal included, with every refusal reading `false`. It never compiles the supplied shape and caches nothing by identity. |
| `parse` | The same value by identity when `is` accepts, otherwise `undefined`. It does not coerce, fill defaults, strip members, or compile. |
| `audit`, `explain` | Empty when `is` accepts, otherwise a `type` fault at the containing field. |
| `generate` | A fresh valid declaration. An empty closed object shape is enough. |
| `schema` | The shallow inline form: `{ type: 'object', description, properties: { category: { enum: [...] } }, required: ['category'], additionalProperties: true }`. It states `additionalProperties`, because the strict `schemaToShape` door closes an object that does not state it, and would then refuse a legal shape. |

Validation and compilation stay apart: `validateShape` accepts an optional whose default its inner shape refuses, compilation refuses it, and `is` follows `validateShape`. A legal `RegExp` shape passes `is`, and `scanShape` in `reason` still refuses it at authoring, because a pattern does not survive JSON.

## The schema's limit

The design session ruled the schema shallow on 2026-11-04. It names the discriminant and no more, its `description` says it over-approximates the declaration language as JSON carries it, and `is` decides. A declaration holding `category` as a non-enumerable member passes `is`, and the schema refuses it, because JSON cannot see that member. No builder produces that value, and requiring an enumerable `category` would move `validateShape`'s acceptance for the fleet, so the sentence carves it out. No tool or provider publishes a definition's `shape` schema on that date. `is` refuses `shape: 42` through `validateShape`, which closes the gap whatever the schema says. Exact equivalence with `validateShape` is not claimed, and a language model cannot author a whole nested `shape` from this schema, so no TSDoc or guide may imply it can.

If a consumer needs a language model to author a nested `shape`, the path is a `$ref` to one shared recursive declaration grammar, hoisted to the emitted document's root `$defs`. A sketch of it measured 2,651 bytes, taking a logical definition's schema from 11,887 to 14,536 bytes. It would add `$ref` and `$defs` to `JSONSchema`, `rawShape` and the strict `schemaToShape` door would refuse what `contract` itself emits, and provider acceptance of recursion is unread.

## Cycle before depth

A guard must answer in bounded time, and `is` was exponential on plain cyclic data, because depth outranked cycle in the reported code, so a cyclic capture took an unmemoized ordered walk. The design session ruled on 2026-11-04 to reverse the precedence and add no budget. One linear walk with a visited set and an on-stack set decides whether a graph is cyclic. `cycle` outranks `depth`, and `structure` is checked in the same walk, so a graph holding structure damage and a cycle reports the structure. Both refuse, so the label on a doubly damaged graph does not matter. What matters is the bound: each node is visited once, with no second pass that can go super-linear. Only an acyclic graph has its depth measured, memoized. A cyclic graph that is also too deep says `cycle`, not `depth`, as a deliberate change.

## Sizes

A twelve-field `validateShape` read costs about 60 µs. A logical definition's `is` read about 340 µs, and about 420 µs with that validation beside it. The writer measures the built category on the same fixtures, because no ceiling stands until then.

## Take-up

Replace `jsonShape()` with `shapeShape()` on the `shape` key in `reason`, `qualifier`, `rater`, `interpret`, and `program`, keeping each key's optionality. `reason` drops its own `FAULT_KINDS` and `FAULT_CONSTRAINTS` for `contract`'s, because its copy holds no `shape`, so a result carrying a `shape` fault would pass `isLogicalResult` and fail `logicalResultContract.is`. Any package switching exhaustively on `category` takes the new case: a new category is a breaking addition for it, so `contract`'s release carries a migration note. In `reason`, `findFieldShape` and `admitsLiteral`, and in `program`, `findAggregateGap` and `matchesNumberField`, each switch on `category` and hold a `default`, so a type check passes them whatever they do and cannot settle them. Read on 2026-11-04, each refuses the new category with no case added: a read inside the field is undeclared, a literal is not admitted, and an aggregate over the field is unsummed, because it reports no gap and is not a number. A test pins each once the category is installed. Remove `shape` stripping from the lockstep proofs. Turn each test named "names the gap" into the refusal it pinned, and replace the sentences that say `is` reads a nested `shape` as any JSON value. Correct `createQualificationDefinitionContract`'s TSDoc and its guide row, so its `schema` reads as guidance for a language model, a tool, or MCP and never as enough to author a whole nested `shape`. `brief` takes the dependency chain and a proof that a recipe keeps its shape through interpretation and briefing.
