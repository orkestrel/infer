import type { CostCommandOptions } from './types.js'

/** Parses the command's optional output destination or help request. */
export function parseCostCommand(arguments_: readonly string[]): CostCommandOptions | undefined {
	if (arguments_.length === 0) return { help: false }
	if (arguments_.length === 1 && arguments_[0] === '--help') return { help: true }
	const output = arguments_[1]
	return arguments_.length === 2 &&
		arguments_[0] === '--output' &&
		output !== undefined &&
		output.trim() !== ''
		? { help: false, output }
		: undefined
}
