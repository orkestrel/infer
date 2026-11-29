# s1-attend review fix, mutation 1: the thread executor's reference vision pass over one head a patch

Run from learn's root, through the execution lane:

```
node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits tmp/probes/s1-review-fix/heads.md -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project src:core tests/src/core/executors/ThreadExecutor.test.ts -t "vision attention pass over every patch"
```

Expected: the mutated run fails at the new case's `matchesBits` assertion, and the restored run
passes it.

### src/core/executors/ThreadExecutor.ts

reason: attend only the first `patches` items, half the patches' heads, with no compiled module

old:

```ts
			if (context.module === undefined) kernel.attend(command, 0, command.patches * heads)
```

new:

```ts
			if (context.module === undefined) kernel.attend(command, 0, command.patches)
```
