// Plants a fault in each gate control of tests/service/images.test.ts and counts the rows the
// control's own filter then holds, any of which fails its assertion. It reads each row's identity and
// gap alone, and no margin.
import {
	STUDY_QWEN35_ALTERNATIVES_REPLAY,
	STUDY_QWEN35_IMAGE_BOUND,
	buildStudyQwen35ImageCrossed,
	buildStudyQwen35ImageDrift,
	collectStudyQwen35ImageRepeats,
	readStudyQwen35Alternatives,
} from '../../../tests/setupStudy.js'
import { describe, expect, it } from 'vitest'

describe('collectStudyQwen35ImageRepeats', () => {
	it('holds no row in the identity control over crossed rows, and every row without the crossing', async () => {
		const { rows, chat, sealed } = await readStudyQwen35Alternatives(
			STUDY_QWEN35_ALTERNATIVES_REPLAY,
		)
		const held = [buildStudyQwen35ImageCrossed(chat, sealed), sealed].map(
			(source) =>
				collectStudyQwen35ImageRepeats(chat, rows, source, STUDY_QWEN35_IMAGE_BOUND).filter(
					(reading) => reading.identity || reading.repeats,
				).length,
		)
		console.info(`Identity control, rows its filter holds, crossed then uncrossed: ${held}`)
		expect(held).toEqual([0, 16])
	})

	it('holds no copy in the bound control at the fixed bound, and holds copies at four times it and at a quarter of it', async () => {
		const { rows, chat, sealed } = await readStudyQwen35Alternatives(
			STUDY_QWEN35_ALTERNATIVES_REPLAY,
		)
		const held = [1, 4, 0.25].map((scale) => {
			const [beyond, within] = [2 * STUDY_QWEN35_IMAGE_BOUND, STUDY_QWEN35_IMAGE_BOUND / 2].map(
				(offset) =>
					[false, true].flatMap((leading) =>
						collectStudyQwen35ImageRepeats(
							chat,
							rows.map((row) => buildStudyQwen35ImageDrift(row, offset, leading)),
							sealed,
							STUDY_QWEN35_IMAGE_BOUND * scale,
						),
					),
			)
			return {
				scale,
				beyond: beyond?.filter((reading) => reading.repeats).length,
				within: within?.filter((reading) => !reading.repeats).length,
			}
		})
		console.info(`Bound control, copies its filters hold at each scale: ${JSON.stringify(held)}`)
		expect(held).toEqual([
			{ scale: 1, beyond: 0, within: 0 },
			{ scale: 4, beyond: 32, within: 0 },
			{ scale: 0.25, beyond: 0, within: 32 },
		])
	})
})
