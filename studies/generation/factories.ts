import type { StudyAdapterInterface } from '@orkestrel/study/server'
import { StudyGenerationAdapter } from './adapters/StudyGenerationAdapter.js'

/** Creates the adapter the Study command loads for the agreement and consumer declarations.
 * @example createStudyAdapter().validate(declaration)
 */
export function createStudyAdapter(): StudyAdapterInterface {
	return new StudyGenerationAdapter()
}
