import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exports the file source, the worker_threads host, the thread backward and its worker, the range handler, their factories, guards, and helper, and the worker sources', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'BACKWARD_BOOTSTRAP',
				'BackwardWorker',
				'FORWARD_BOOTSTRAP',
				'FileSource',
				'NODE_THREAD_BOOTSTRAP',
				'NodeThreadHost',
				'RANGE_PIECE',
				'ThreadBackward',
				'collectBackwardBuffers',
				'createBackwardWorker',
				'createFileSource',
				'createNodeThreadHost',
				'createRangeHandler',
				'createThreadBackward',
				'createThreadForward',
				'isBackwardReply',
				'isBackwardRequest',
				'isBackwardSetup',
				'readNodeHost',
				'serveRange',
			].toSorted(),
		)
	})
})
