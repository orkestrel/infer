import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { loadStudyAdapter } from '../setupStudy.js'

// Study's artifact loader loads once per process, so this control sits in its own file, which the
// project's default pool runs in a process of its own, apart from the bundle's load in
// declarations.test.ts.
describe('Study’s artifact loader', () => {
	it('refuses adapter code that reaches node:child_process, as it would refuse the daemon class', async () => {
		const scratch = createScratch({ prefix: 'learn-study-loader-' })
		try {
			writeFileSync(
				join(scratch.path, 'index.ts'),
				"import { spawnSync } from 'node:child_process'\nexport const spawned = typeof spawnSync\n",
			)
			await expect(loadStudyAdapter(scratch.path)).rejects.toThrow(
				'Artifact alternate loader is unsupported: node:child_process',
			)
		} finally {
			await destroyScratch(scratch)
		}
	}, 120_000)
})
