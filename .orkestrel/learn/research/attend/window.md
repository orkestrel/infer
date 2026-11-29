# s1-attend mutation: the vision window short by one row

Run from the worktree's root, through the execution lane:

```
node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits tmp/probes/s1-attend/window.md -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project src:core tests/src/core/encoders/Encoder.test.ts -t "reference forward's bits|through the compiled kernel"
```

Expected: the mutated run fails at two lines of `tests/src/core/encoders/Encoder.test.ts`, and the
restored run passes every selected case.

- The exact case, for the narrow and the wide projector, at
  `expect(readings).toStrictEqual(grids.map(() => [true, true]))`, each grid's first reading
  `false`.
- The compiled case, at `.toBeLessThan(9e-4)`.

### src/core/helpers.ts

reason: attend every patch but the last, a window one row short

old:

```ts
		patches - 1,
```

new:

```ts
		patches - 2,
```
