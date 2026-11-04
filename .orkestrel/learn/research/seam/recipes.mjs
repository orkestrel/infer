// R1's recipes, frozen before any writer ran. Six unrelated domains, authored as a recipe author would
// from the package's public shape. The author has read interpret's code, which is a stated bias; nothing
// here was edited after a writer's text existed. `describe` is what a writer sees; aliases never reach one.
import { createFactorGroup, createFieldFactor, createQuantitativeDefinition } from '@orkestrel/reason'

function grid(low, high, step) {
	return { low, high, step }
}

export const SPECS = [
	{
		id: 'loan',
		name: 'Loan payment',
		domain: 'lending',
		keywords: ['loan', 'mortgage', 'borrow', 'borrowing', 'lender', 'refinance', 'financing'],
		task: 'wants a monthly payment worked out for a loan',
		fields: [
			{ entity: 'amount', aliases: ['principal', 'loan amount', 'borrow', 'borrowing'], required: true, describe: 'how much is being borrowed, in dollars', values: grid(5000, 750000, 2500) },
			{ entity: 'rate', aliases: ['interest', 'apr', 'interest rate'], required: true, describe: 'the yearly interest rate, in percent', values: grid(2.5, 12.5, 0.25) },
			{ entity: 'term', aliases: ['years', 'length', 'duration'], required: true, describe: 'how long the loan runs, in years', values: grid(5, 30, 5) },
			{ entity: 'income', aliases: ['salary', 'earnings', 'annual income'], default: 0, describe: 'the borrower\'s yearly income, in dollars', values: grid(30000, 250000, 1000) },
			{ entity: 'fee', aliases: ['origination', 'closing', 'closing costs'], default: 0, describe: 'the upfront fee, in dollars', values: grid(100, 9000, 100) },
		],
	},
	{
		id: 'shipping',
		name: 'Freight quote',
		domain: 'shipping',
		keywords: ['shipping', 'ship', 'freight', 'parcel', 'package', 'courier', 'delivery'],
		task: 'wants a shipping cost worked out',
		fields: [
			{ entity: 'weight', aliases: ['kg', 'kilograms', 'heavy', 'mass'], required: true, describe: 'the total weight, in kilograms', values: grid(1, 2000, 1) },
			{ entity: 'distance', aliases: ['km', 'kilometers', 'miles', 'far'], required: true, describe: 'how far it travels, in kilometers', values: grid(5, 4000, 5) },
			{ entity: 'parcels', aliases: ['packages', 'boxes', 'pieces', 'cartons'], default: 1, describe: 'how many separate parcels there are', values: grid(2, 40, 1) },
			{ entity: 'insured', aliases: ['declared', 'declared value', 'insurance', 'value'], default: 0, describe: 'the value to insure, in dollars', values: grid(50, 20000, 50) },
		],
	},
	{
		id: 'payroll',
		name: 'Gross pay',
		domain: 'payroll',
		keywords: ['payroll', 'wages', 'wage', 'paycheck', 'pay', 'salary', 'timesheet'],
		task: 'wants this pay period\'s pay worked out',
		fields: [
			{ entity: 'hours', aliases: ['worked', 'regular hours', 'hrs'], required: true, describe: 'the regular hours worked this period', values: grid(8, 80, 1) },
			{ entity: 'wage', aliases: ['hourly', 'hourly rate', 'rate', 'per hour'], required: true, describe: 'the hourly pay, in dollars', values: grid(12, 95, 0.5) },
			{ entity: 'overtime', aliases: ['ot', 'extra hours', 'overtime hours'], default: 0, describe: 'the overtime hours this period', values: grid(1, 30, 1) },
			{ entity: 'bonus', aliases: ['commission', 'incentive'], default: 0, describe: 'a one-off bonus, in dollars', values: grid(50, 5000, 50) },
			{ entity: 'deductions', aliases: ['deducted', 'withheld', 'withholding'], default: 0, describe: 'the amount taken out, in dollars', values: grid(10, 900, 10) },
		],
	},
	{
		id: 'irrigation',
		name: 'Irrigation water use',
		domain: 'irrigation',
		keywords: ['irrigation', 'sprinkler', 'sprinklers', 'watering', 'garden', 'lawn', 'drip'],
		task: 'wants a garden\'s weekly water use worked out',
		fields: [
			{ entity: 'area', aliases: ['square feet', 'sqft', 'lawn size', 'size'], required: true, describe: 'the size of the area, in square feet', values: grid(100, 20000, 50) },
			{ entity: 'flow', aliases: ['gallons', 'gpm', 'flow rate', 'per minute'], required: true, describe: 'the water flow, in gallons per minute', values: grid(1, 40, 1) },
			{ entity: 'minutes', aliases: ['runtime', 'minutes per day', 'run time'], required: true, describe: 'how long it runs each day, in minutes', values: grid(5, 90, 5) },
			{ entity: 'zones', aliases: ['stations', 'sections'], default: 1, describe: 'how many separate zones there are', values: grid(2, 16, 1) },
			{ entity: 'days', aliases: ['days per week', 'times a week'], default: 7, describe: 'how many days a week it runs', values: grid(1, 6, 1) },
		],
	},
	{
		id: 'catering',
		name: 'Catering bill',
		domain: 'catering',
		keywords: ['catering', 'caterer', 'banquet', 'reception', 'wedding', 'event', 'party'],
		task: 'wants the bill for a catered event worked out',
		fields: [
			{ entity: 'guests', aliases: ['people', 'attendees', 'headcount', 'covers'], required: true, describe: 'how many guests are coming', values: grid(10, 400, 5) },
			{ entity: 'price', aliases: ['per head', 'per person', 'plate', 'cost per person'], required: true, describe: 'the price for each guest, in dollars', values: grid(15, 180, 5) },
			{ entity: 'hours', aliases: ['duration', 'long', 'hour'], default: 4, describe: 'how many hours the event lasts', values: grid(2, 12, 1) },
			{ entity: 'staff', aliases: ['servers', 'waiters', 'crew'], default: 2, describe: 'how many staff are needed', values: grid(3, 25, 1) },
			{ entity: 'deposit', aliases: ['down payment', 'upfront', 'retainer'], default: 0, describe: 'the deposit already paid, in dollars', values: grid(100, 5000, 100) },
		],
	},
	{
		id: 'rental',
		name: 'Rental cost',
		domain: 'rental',
		keywords: ['rent', 'rental', 'apartment', 'lease', 'tenant', 'landlord', 'flat', 'housing'],
		task: 'wants the total cost of a rental worked out',
		fields: [
			{ entity: 'rent', aliases: ['monthly', 'per month', 'monthly rent'], required: true, describe: 'the rent each month, in dollars', values: grid(500, 6000, 25) },
			{ entity: 'months', aliases: ['term', 'lease length', 'lease term'], required: true, describe: 'how many months the lease runs', values: grid(3, 36, 1) },
			{ entity: 'deposit', aliases: ['security deposit', 'security', 'held'], default: 0, describe: 'the security deposit, in dollars', values: grid(200, 8000, 100) },
			{ entity: 'bedrooms', aliases: ['beds', 'bedroom', 'br'], default: 1, describe: 'how many bedrooms it has', values: grid(2, 6, 1) },
			{ entity: 'area', aliases: ['square feet', 'sqft', 'size'], default: 0, describe: 'the size of the place, in square feet', values: grid(300, 4000, 10) },
		],
	},
]

export const ACTIONS = {
	calculate: 'calculate',
	compute: 'calculate',
	estimate: 'calculate',
	work: 'calculate',
	figure: 'calculate',
	quote: 'calculate',
	price: 'calculate',
	total: 'calculate',
}

export const DOMAINS = Object.fromEntries(SPECS.map((spec) => [spec.domain, spec.keywords]))

export const RECIPES = SPECS.map((spec) => ({
	id: spec.id,
	name: spec.name,
	domain: spec.domain,
	intents: ['calculate'],
	mappings: spec.fields.map((field) => ({
		entity: field.entity,
		aliases: field.aliases,
		field: field.entity,
		...(field.required === true ? { required: true } : {}),
	})),
	defaults: spec.fields.flatMap((field) =>
		field.default === undefined ? [] : [{ field: field.entity, value: field.default }],
	),
	computations: [],
	definition: createQuantitativeDefinition(spec.id, spec.name, [
		createFactorGroup(
			'total',
			'sum',
			spec.fields.map((field) => createFieldFactor(field.entity, field.entity)),
		),
	]),
}))
