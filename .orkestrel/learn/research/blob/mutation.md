### studies/generation/daemons/StudyGenerationDaemon.ts
reason: import the file-backed Blob the old upload used
old:
```ts
import { createReadStream, existsSync, mkdirSync, readFileSync, realpathSync } from 'node:fs'
```
new:
```ts
import { createReadStream, existsSync, mkdirSync, openAsBlob, readFileSync, realpathSync } from 'node:fs'
```

### studies/generation/daemons/StudyGenerationDaemon.ts
reason: restore the old call, which uploads the file through openAsBlob
old:
```ts
		await this.#send(`/api/blobs/sha256:${digest}`, { file: path })
```
new:
```ts
		await this.#send(`/api/blobs/sha256:${digest}`, await openAsBlob(path))
```

### studies/generation/daemons/StudyGenerationDaemon.ts
reason: send that Blob through fetch, as the old request did
old:
```ts
			typeof body === 'object'
```
new:
```ts
			typeof body === 'object' && 'file' in body
```
