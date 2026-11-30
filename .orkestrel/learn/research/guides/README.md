# Committed guides: the script that draws them

`draw.ts` writes `tests/services/ollama/fixtures/guides.json.gz`. The fixture holds every Markdown
file of the `guides/` folder at the `@orkestrel/scaffold` 0.0.145 release commit `4fc341671`, as
`{ name, text }` rows sorted by name, in gzipped JSON. The script reads the files from the
`@orkestrel/scaffold` checkout beside learn through `git ls-tree` and `git show`, and prints the
fixture's SHA-256, the row count, and the byte totals. Run it from learn's root:

```sh
node .orkestrel/learn/research/guides/draw.ts
```

Item 2's sealed agreement set was drawn over the installed scaffold guides, and its redraw proof in
`tests/services/ollama/recording.test.ts` read whatever guides the installed release shipped. The
proof reads this fixture instead, so a scaffold release that changes a guide leaves the redraw as it
was sealed. `tests/setupStudy.ts` holds the fixture's SHA-256 and refuses a fixture that differs;
a redrawn fixture changes that constant.
