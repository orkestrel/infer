/** Reports a command failure with a nonzero process exit status. */
export function reportCostFailure(error: unknown): void {
	process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`)
	process.exitCode = error instanceof Error && error.name === 'AbortError' ? 130 : 1
}
