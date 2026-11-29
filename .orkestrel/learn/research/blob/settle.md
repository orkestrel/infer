### studies/generation/daemons/StudyGenerationDaemon.ts
reason: make the upload wait for the whole body to be sent beside the reply, which the early-reply case must refuse
old:
```ts
			const reply = await replied
```
new:
```ts
			const [reply] = await Promise.all([replied, sent])
```
