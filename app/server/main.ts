import { CostCommand } from './CostCommand.js'
import { reportCostFailure } from './handlers.js'

new CostCommand().execute().catch(reportCostFailure)
