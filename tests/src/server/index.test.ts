import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exports the file source, the worker_threads host, the thread forward and its worker, the range handler, their factories, guards, and helper, and the worker sources', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual(
			[
				'BACKWARD_BOOTSTRAP',
				'BackwardWorker',
				'FORWARD_BOOTSTRAP',
				'FileSource',
				'ForwardWorker',
				'NODE_THREAD_BOOTSTRAP',
				'NodeThreadHost',
				'ThreadBackward',
				'ThreadForward',
				'adapterToOptions',
				'collectBackwardBuffers',
				'collectForwardBuffers',
				'createBackwardWorker',
				'createFileSource',
				'createForwardWorker',
				'createNodeThreadHost',
				'createRangeHandler',
				'createThreadBackward',
				'createThreadForward',
				'isBackwardReply',
				'isBackwardRequest',
				'isBackwardSetup',
				'isExecutorContext',
				'isForwardReply',
				'isForwardRequest',
				'isForwardSequence',
				'isForwardSetup',
				'isMatrixLayout',
				'isWeightLayout',
				'sectionToOptions',
				'serveRange',
			].toSorted(),
		)
	})
})
