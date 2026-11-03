/** Configures a Node executor with the separately built worker entry. */
export interface CostNodeExecutorOptions {
	readonly script: string | URL
}

/** Carries validated command options before execution begins. */
export interface CostCommandOptions {
	readonly help: boolean
	readonly output?: string
}
