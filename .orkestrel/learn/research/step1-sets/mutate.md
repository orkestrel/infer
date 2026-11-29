### studies/qwen35/sessions/StudyQwen35Session.ts
reason: admit a daemon that lists another digest, which the custody case must refuse
old:
```ts
		if (digest !== provider.digest.model)
```
new:
```ts
		if (digest === '')
```

### studies/qwen35/scenarios/renders-001.json
reason: change one byte of a sealed render row, which the renders digest case must refuse
old:
```json
What is 7 times 8?
```
new:
```json
What is 7 times 6?
```
