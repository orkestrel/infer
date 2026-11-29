# s1-attend mutation: the thread executor's refusals disabled

Run from the worktree's root, through the execution lane:

```
node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits tmp/probes/s1-attend/refusal.md -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project src:server tests/src/server/kernels/integration.test.ts -t "refuses a decoder's commands on a vision context"
```

Expected: the mutated run fails at `expect(refusals.map(...)).toStrictEqual([...])` in
`tests/src/server/kernels/integration.test.ts`, with the first entry (the vision context's decoder
`attend`) and the last entry (the decoder context's vision pass) no longer `ARGUMENT` and the other
entries `ARGUMENT`; the restored run passes.

### src/core/executors/ThreadExecutor.ts

reason: run a decoder's attend on a vision context without its refusal

old:

```ts
		checkVisionCommand(context, 'attend')
```

new:

```ts
		// mutation: no refusal
```

### src/core/helpers.ts

reason: build a vision pass's arguments on a decoder context without its refusal

old:

```ts
	if (!('projector' in context)) {
		throw new LearnError(
			"A vision attention pass reads a vision context's fused rows; a decoder context holds none.",
```

new:

```ts
	if (context === undefined) {
		throw new LearnError(
			"A vision attention pass reads a vision context's fused rows; a decoder context holds none.",
```
