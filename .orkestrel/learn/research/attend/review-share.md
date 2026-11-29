# s1-attend review fix, mutation 2: a kernel vision share that starts each patch at its first head

Run from learn's root, through the execution lane:

```
node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-falsify/scripts/mutate.ts --edits tmp/probes/s1-review-fix/share.md -- node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project src:core tests/src/core/kernels/Kernel.test.ts -t "vision pass share over its own patch heads alone"
```

Expected: the mutated run fails at the new case's `matchesBits` assertion, since the share
`[3, 18]` then also writes item 2, and the restored run passes it.

### src/core/kernels/Kernel.ts

reason: start every patch's heads at its first, so a share writes items before its own start

old:

```ts
					Math.max(start - patch * heads, 0),
```

new:

```ts
					0,
```
