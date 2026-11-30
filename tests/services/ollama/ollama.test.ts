import { parseJSON } from '@orkestrel/contract'
import { isRunning } from '@orkestrel/test/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { describe, expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.js'
import {
	STUDY_GENERATION_OPTIONS,
	buildStudyGenerationRequest,
	readStudyAgreementContinuation,
	extractStudyGenerationPlacement,
	readStudyGenerationSettings,
} from '../../../studies/generation/index.js'
import { WORKSPACE_ROOT } from '../../setupServer.js'
import {
	STUDY_IMPORT_PATH,
	importStudyInstruct,
	readStudyOllamaExecutable,
	readStudyPort,
	readStudyProfile,
} from '../../setupStudy.js'

// The agreement instrument's live preparation on SmolLM2-135M-Instruct: a dedicated store the
// preparation creates, a dedicated port other than 11434, the CPU-only environment, `/api/ps`
// reading `size_vram` 0, one raw greedy reply, and both daemons stopped by their process trees.
// It contacts only the daemons it starts, on the port the 135M profile names.
describe('a dedicated CPU-only Ollama store, prepared and served', () => {
	it('creates the profile’s model from learn’s import, serves it on the CPU alone for one reply, and stops', async () => {
		const profile = await readStudyProfile('smollm2-135m')
		const settings = readStudyGenerationSettings(profile)
		const provider = profile.provider
		if (provider === undefined) throw new Error('The 135M profile declares no provider')
		const port = Number(new URL(provider.url).port)
		expect(port).not.toBe(11434)
		expect(await readStudyPort(port)).toBe(true)
		const bytes = await importStudyInstruct()
		mkdirSync(dirname(STUDY_IMPORT_PATH), { recursive: true })
		writeFileSync(STUDY_IMPORT_PATH, bytes)
		const daemon = new StudyGenerationDaemon({
			executable: readStudyOllamaExecutable(),
			url: provider.url,
			store: settings.store,
			workspace: WORKSPACE_ROOT,
		})
		const models = await daemon.prepare([{ name: provider.model, file: STUDY_IMPORT_PATH }])
		console.info(`prepared ${JSON.stringify(models)}`)
		expect(models).toEqual([
			{ name: provider.model, digest: provider.digest.model, blob: settings.digest },
		])
		expect(await readStudyPort(port)).toBe(true)
		const served: { pid?: number; stopped?: boolean } = {}
		try {
			const identity = await daemon.start(models.map(({ name, digest }) => ({ name, digest })))
			served.pid = identity.pid
			const reply = await fetch(new URL('/api/generate', provider.url), {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: buildStudyGenerationRequest(provider.model, 'The capital of France is', {
					...STUDY_GENERATION_OPTIONS,
					num_predict: 8,
					num_ctx: profile.room.context,
				}),
			})
			const continuation = readStudyAgreementContinuation(parseJSON(await reply.text()))
			const ps = await fetch(new URL('/api/ps', provider.url))
			const placements = extractStudyGenerationPlacement(parseJSON(await ps.text()))
			console.info(
				`served pid ${identity.pid} version ${identity.version} at ${identity.url}; placements ${JSON.stringify(placements)}; reply ${JSON.stringify(Buffer.from(continuation.entries.flatMap((entry) => entry.bytes)).toString('utf8'))} (${continuation.entries.length} entries, ${continuation.reason})`,
			)
			expect(placements).toEqual([{ name: provider.model, vram: 0 }])
			expect(continuation.prompt).toBeGreaterThan(0)
			expect(continuation.entries.length).toBeGreaterThan(0)
		} finally {
			served.stopped = await daemon.stop()
		}
		expect(served.stopped).toBe(true)
		expect(served.pid).toBeDefined()
		expect(isRunning(served.pid ?? 0)).toBe(false)
		expect(await readStudyPort(port)).toBe(true)
	}, 1_200_000)
})
