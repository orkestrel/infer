# `@orkestrel/template` enriched, surveyed for `ROADMAP.md` item 16

> **Status note (2026-12-07):** Item `16` (`ChatTemplate` on `@orkestrel/template`) closed; `@orkestrel/template@0.0.21` is live, while `isTemplateExpression` still uses `isFiniteNumber` (`infer #28` stays gated on `@orkestrel/template > 0.0.21`). Option C tree-valued HTML/Markdown fill remains a cross-fleet follow-up. (`@orkestrel/interpret` items excluded.)

Surveyed on 2026-11-20 by the `orkestrel` role, read-only, from the fleet guides in `@orkestrel/scaffold`'s `guides/` and the sibling checkouts' sources. It answers the user's direction of 2026-11-20: grow `template` into a template language in the shape of `html` and `markdown`, compatible with their trees, so that a section of a chat response can be placed into a tree and rendered later.

## The fleet around it

- **Edges:**
  - `template` 0.0.17 depends on `contract` and `emitter`, and `interpret` and `scaffold` depend on it.
  - `html` 0.0.19 depends on `contract`; `markdown` and `browser` depend on it.
  - `markdown` 0.0.24 depends on `contract` and `html`; `browser`, `guide`, `scaffold`, and `taverna` depend on it.
- **Today's `template`** fills `{{name}}` tokens in one pass under a missing policy (`'error'`, `'empty'`, `'literal'`), escapes with `\{{`, refuses `__proto__`, `constructor`, and `prototype` path segments, and keeps an id-keyed `TemplateManager` that emits `register`, `remove`, and `clear` (template guide § Surface, Types, Methods). `validate` predicts `fill`'s `'error'` outcome exactly.
- **What must not break:**
  - `interpret`'s `Narrator.line` fills with `missing: 'empty'` and imports `UNSAFE_FIELD_SEGMENTS`.
  - `scaffold` makes about 35 `fillTemplate` calls over TypeScript, JSON, and Vue source full of braces. A token's ban on `{` and `}` is load-bearing there, and no scaffold content holds `{%` or `{#`, so new block delimiters don't collide.
  - `formatValue` groups digits (`5010` renders `5,010`), so a chat-template mode needs its own stringify.

## The `html` and `markdown` shape to copy

- **Structure:**
  - One parse into a typed tree of plain readonly nodes, keyed by a named axis (`html` uses `category`, `markdown` uses `element`, so `template` needs its own).
  - A handle with `walk`, `find`, `filter`, copy-on-write `map`, `reduce`, `fold` through a total handler table, and a shallow `stream`.
  - Standalone renderers, and `{noun}To{Noun}` projections between trees (`markdownToHTML`, `htmlToMarkdown`).
- **Supporting rules:**
  - Spans beside the tree.
  - Roundtrip laws.
  - Hand-written depth-capped guards, because contract shapes have no recursive node.
  - `MAX_DEPTH` 64, imported from `html`, not redeclared.
  - Each conversion lives in the package that knows its target format.
- **One deliberate difference:** `html` and `markdown` parse totally, with no error path. A Jinja grammar refuses unadmitted features by name, as `.claude/rules/patterns.md` asks a parser to declare its admitted language. Document the difference.

## What "compatible" can mean

1. **Tree-valued fill (the user's idea):** a value that's a `MarkdownNode` or `HTMLNode` is inserted as a subtree, not stringified. This avoids today's escaping hazard (`escapeMarkdownText`, `encodeText`).
2. **An embedded leaf:** a template node holds a parsed `markdown` or `html` subtree, and rendering writes it through their renderers.
3. **Projection:** `templateToMarkdown(tree, values)` and an `html` twin evaluate to a tree, not a string.
4. **The baseline, which works today:** `parseMarkdown(fill(…))`. Items 1 to 3 add structural safety, not reachability.

## Neighbours

- **`mcp`:** its guide says a dialogue-shaped template "has its structure flattened" into a string, while `prompts/get` needs messages. That motivates a message-shaped output.
- **`agent`:** it holds "no … prompt-template DSL" (agent guide, opening). `template` stays a mechanism agent never has to adopt.
- **`qualifier`:** it overlaps, with its own `{{dotted.path}}` interpolation (`interpolateMessage`, `MESSAGE_TOKEN`) whose semantics differ: no escape, and a missing value becomes empty. It's a candidate for consolidation after an equivalence test.
- **`reason`:** it owns `Expression` and Kleene three-valued logic. Jinja's truthiness differs, so don't reuse its evaluator, and don't export a bare `Expression`.
- **`browser`:** it produces markdown sections (`renderMarkdown(htmlToMarkdown(...))`), so it's a natural source of sections to insert.
- **`brief`:** a possible later consumer (`briefToMarkdown`).
- **`guide`:** the parity gate for any new surface.

## Recommendations, in order

1. **The dependency decision, for the user when item 16 opens:**
   - **A:** `template` depends on `markdown` and `html`. This gives typed embedding, with no cycle, but moves `template`, `interpret`, `scaffold`, and `brief` up one layer each, costing four republishes.
   - **B:** a self-contained tree, with a bridge in a new package above both. That needs the user's word on a new package.
   - **C:** a tree generic over the embedded node, with the caller supplying the renderer. No new edge.

   The survey leans to C, or to the baseline, first.
2. **One tree, one grammar:** plain `{{name}}` is a subset of the new grammar. Prove it with a differential against 0.0.17 on `scaffold`'s and `interpret`'s real templates. Keep the missing policies, `\{{`, and the unsafe-segment refusal. `validate`'s exact prediction needs redefining per branch once conditionals exist.
3. **Copy the tree-package shape:**
   - a refusing parse with a coded `TemplateError` and a span;
   - spans beside the tree;
   - hand-written guards;
   - `walk`, `map`, and `fold`;
   - depth 64.

   The template's content stays the source of truth, and the tree is derived.
4. **Vocabulary:** `fill` keeps meaning evaluate. `render*` means tree to canonical template source, with a roundtrip law. The axis name is open. `raise_exception` needs a `TemplateErrorCode`.
5. **Tree-valued fill and the embedded-subtree leaf:** a hand-built `html` tree passes the sanitize floor or `isHTMLDocument` first.
6. **Message-shaped output** for `mcp` and applications.
7. **Later:** `qualifier` consolidation and `brief` views.

**Names already owned elsewhere** (`.claude/rules/names.md` § Fleet name ownership):
- `html`: `TextNode`, `CommentNode`, `walkNodes`, `foldNode`, `renderText`, `encodeText`, and `MAX_DEPTH`;
- `markdown`: `TextRun`, `walkMarkdownNodes`, `foldMarkdownTree`, and `renderMarkdown`;
- `reason`: `Expression`;
- `qualifier`: `interpolateMessage` and `MESSAGE_TOKEN`.

Use `Template`-prefixed names, and run `scaffold surface` before adding any.

**Left open:** `npm ls @orkestrel/template` (nesting and range truth), `taverna`'s source, the `Template` class's behaviour in source, and the type of Agent's `Message.content`.
