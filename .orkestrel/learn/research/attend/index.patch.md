# s1-attend patch: the barrel's export list

`tests/src/core/index.test.ts` is off-limits to s1-attend's brief, and `.claude/rules/tests.md`
requires the change that adds a barrel export to update it. Apply from the worktree's root with
`node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-dispatch/scripts/patch.ts tmp/probes/s1-attend/index.patch.md --apply`.

### tests/src/core/index.test.ts

reason: list the export `buildVisionAttendArguments`, which the routing adds to the core barrel

old:

```ts
				'checkVisionContext',
```

new:

```ts
				'checkVisionContext',
				'buildVisionAttendArguments',
```
