import type { JourneyVariant } from '@orkestrel/test'
import { CostApplication } from '@app/browser'
import markup from '../app/browser/index.html?raw'
import '../src/styles/index.scss'

/** Carries the shipped page and its real browser application for a proof.
 * @example
 * const fixture = createCostFixture()
 * fixture.application.destroy()
 * fixture.host.remove()
 */
export interface CostFixture {
	readonly host: HTMLElement
	readonly application: CostApplication
}

/** Mounts the shipped HTML and its real application without substituting execution behavior.
 * @example
 * const fixture = createCostFixture()
 * await fixture.application.start()
 */
export function createCostFixture(): CostFixture {
	const parsed = new DOMParser().parseFromString(markup, 'text/html')
	const host = document.createElement('div')
	host.append(...Array.from(parsed.body.children).filter((element) => element.tagName !== 'SCRIPT'))
	document.body.append(host)
	const application = new CostApplication(host)
	application.mount()
	return { host, application }
}

declare module 'vitest' {
	export interface ProvidedContext {
		readonly variant: string
		readonly variants: readonly JourneyVariant[]
		readonly capture: boolean
	}
}
