import type { StudyAdapterInterface } from '@orkestrel/study/server'
import { StudyQwen35Adapter } from './adapters/StudyQwen35Adapter.js'

/** Creates the adapter the Study command loads for the Qwen3.5 declarations.
 * @example createStudyAdapter().validate(declaration)
 */
export function createStudyAdapter(): StudyAdapterInterface {
	return new StudyQwen35Adapter()
}
