import { mkdir, writeFile } from 'node:fs/promises'
import { arch, availableParallelism, loadavg, platform } from 'node:os'
import { dirname, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { COST_EPOCHS, CostError, CostStudy } from '@app/core'
import { COST_USAGE } from './constants.js'
import { CostNodeExecutor } from './executors/CostNodeExecutor.js'
import { parseCostCommand } from './parsers.js'

/** Runs a bounded Node study and optionally writes its complete result. */
export class CostCommand {
	readonly #controller = new AbortController()
	#started = false

	async execute(): Promise<void> {
		if (this.#started)
			throw new CostError('Create another command before executing another study.', 'STATE')
		this.#started = true
		const options = parseCostCommand(process.argv.slice(2))
		if (options === undefined) throw new CostError(COST_USAGE, 'INPUT')
		if (options.help) {
			process.stdout.write(COST_USAGE)
			return
		}
		const entry = process.argv[1]
		if (entry === undefined) throw new CostError('The command entry path is unavailable.', 'STATE')
		const executor = new CostNodeExecutor({
			script: pathToFileURL(resolve(dirname(entry), 'worker.cjs')),
		})
		const study = new CostStudy({
			executor,
			profile: `Node ${process.version} · ${platform()} ${arch()} · parallelism ${availableParallelism()} · start load ${loadavg().join(', ')}`,
		})
		const interrupt = this.#interrupt.bind(this)
		process.on('SIGINT', interrupt)
		process.on('SIGTERM', interrupt)
		try {
			for await (const event of study.execute(this.#controller.signal)) {
				if (event.phase === 'measure')
					process.stdout.write(
						`${JSON.stringify({ phase: event.phase, completed: event.completed, total: event.total, row: event.row })}\n`,
					)
				else if (event.phase === 'train' && (event.epoch === 0 || event.epoch === COST_EPOCHS))
					process.stdout.write(
						`${JSON.stringify({ phase: event.phase, model: event.model, epoch: event.epoch, loss: event.loss })}\n`,
					)
				else if (event.phase === 'complete') {
					if (options.output !== undefined) {
						const output = resolve(options.output)
						await mkdir(dirname(output), { recursive: true })
						await writeFile(output, `${JSON.stringify(event.result, undefined, 2)}\n`)
					}
					process.stdout.write(
						`${JSON.stringify({ phase: event.phase, method: event.result.method, profile: event.result.profile, duration: event.result.duration, parity: event.result.parity, metrics: event.result.metrics, disputed: event.result.disputed, output: options.output }, undefined, 2)}\n`,
					)
				}
			}
		} finally {
			process.off('SIGINT', interrupt)
			process.off('SIGTERM', interrupt)
		}
	}

	#interrupt(): void {
		this.#controller.abort()
	}
}
