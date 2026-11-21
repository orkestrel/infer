import { captureError, requireValue } from '@orkestrel/test'
import {
	buildAttendArguments,
	buildGateArguments,
	buildKernel,
	buildMultiplyArguments,
	compileChatTemplate,
	compileJinjaArguments,
	compileJinjaBlock,
	compileJinjaChain,
	compileJinjaComparison,
	compileJinjaExpression,
	compileJinjaFor,
	compileJinjaIf,
	compileJinjaNegation,
	compileJinjaPrimary,
	compileJinjaStatements,
	compileJinjaSum,
	compileJinjaUnary,
	compileKernel,
	computeActivationOffset,
	computeProjection,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	isLearnError,
	JINJA_DEPTH_LIMIT,
	Kernel,
	readExport,
	scanJinjaTokens,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	CHAT_TEMPLATE_MALFORMED,
	CHAT_TEMPLATE_REFUSALS,
	SMOLLM2_CHAT_TEMPLATE,
	computeGateReference,
	computeRelativeError,
	createContext,
	GATE_COMMANDS,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	TEST_ARCHITECTURE,
} from '../../setup.js'

const ACTIVATIONS = computeActivationOffset(TEST_ARCHITECTURE, 48)
const ATTENTION = ACTIVATIONS + 48 * computeProjection(TEST_ARCHITECTURE)
const OUTPUT = 4096

describe('compileKernel', () => {
	it('compiles each mode and sharing with its imports and four exports', () => {
		for (const strict of [true, false]) {
			for (const shared of [true, false]) {
				const module = requireValue(compileKernel(strict, shared))
				const exports = WebAssembly.Module.exports(module).map((entry) => entry.name)
				const imports = WebAssembly.Module.imports(module).map(
					(entry) => `${entry.module}.${entry.name}:${entry.kind}`,
				)
				expect(exports.toSorted()).toStrictEqual(['attend', 'exponentiate', 'gate', 'multiply'])
				expect(imports).toStrictEqual(
					strict ? ['env.memory:memory'] : ['env.memory:memory', 'env.exp:function'],
				)
			}
		}
	})

	it('builds bytes the host validates, and a truncated copy it refuses', () => {
		const bytes = buildKernel(true, true)
		expect(WebAssembly.validate(bytes)).toBe(true)
		expect(WebAssembly.validate(bytes.slice(0, -1))).toBe(false)
	})

	it('links a shared module only to a shared memory, and an unshared one only to an unshared', () => {
		const shared = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true })
		const unshared = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const forShared = requireValue(compileKernel(true, true))
		const forUnshared = requireValue(compileKernel(true, false))
		expect(() => new WebAssembly.Instance(forShared, { env: { memory: shared } })).not.toThrow()
		expect(() => new WebAssembly.Instance(forUnshared, { env: { memory: unshared } })).not.toThrow()
		expect(() => new WebAssembly.Instance(forShared, { env: { memory: unshared } })).toThrow(
			WebAssembly.LinkError,
		)
		expect(() => new WebAssembly.Instance(forUnshared, { env: { memory: shared } })).toThrow(
			WebAssembly.LinkError,
		)
	})
})

describe('the exported exponential', () => {
	const inputs = [
		...Array.from({ length: 2001 }, (_, index) => -745 + (index * 1454) / 2000),
		0,
		-0,
		1,
		-1e-300,
		1e-300,
		EXPONENTIAL_OVERFLOW,
		EXPONENTIAL_UNDERFLOW,
		EXPONENTIAL_OVERFLOW + 1,
		EXPONENTIAL_UNDERFLOW - 1,
		Number.POSITIVE_INFINITY,
		Number.NEGATIVE_INFINITY,
	]

	it('matches exponentiate bit for bit in the strict build', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(requireValue(compileKernel(true, false)), {
			env: { memory },
		})
		const run = readExport(instance, 'exponentiate')
		const kernel = Float64Array.from(inputs, (value) => Number(run(value)))
		const reference = Float64Array.from(inputs, (value) => exponentiate(value))
		expect(new BigUint64Array(kernel.buffer)).toStrictEqual(new BigUint64Array(reference.buffer))
		expect(Number(run(Number.NaN))).toBeNaN()
	})

	it('reports a difference of one unit in the last place', () => {
		const reference = Float64Array.from(inputs, (value) => exponentiate(value))
		const shifted = new BigUint64Array(reference.slice().buffer)
		shifted[1] = (shifted[1] ?? 0n) + 1n
		expect(shifted).not.toStrictEqual(new BigUint64Array(reference.buffer))
	})

	it('re-exports the imported Math.exp in the fast build', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(requireValue(compileKernel(false, false)), {
			env: { memory, exp: Math.exp },
		})
		expect(readExport(instance, 'exponentiate')(1.5)).toBe(Math.exp(1.5))
	})
})

describe('the WebAssembly multiply against the TypeScript reference', () => {
	for (const strict of [true, false]) {
		for (const shape of MULTIPLY_SHAPES) {
			it(`sits within 1e-4 on ${shape.rows} by ${shape.columns} over ${shape.count} rows, strict ${strict}`, () => {
				const reference = createContext({ strict, compiled: false })
				const compiled = createContext({ strict })
				const command = { weight: 0, ...shape, input: 0, output: OUTPUT }
				new Kernel(reference).multiply(command, 0, shape.rows)
				new Kernel(compiled).multiply(command, 0, shape.rows)
				const length = shape.count * shape.rows
				const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, length)
				const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, length)
				expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
			})
		}
	}

	it('fails the bound when the reduction skips its last four columns', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		const command = { weight: 0, rows: 37, columns: 64, input: 0, output: OUTPUT, count: 37 }
		new Kernel(reference).multiply(command, 0, 37)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildMultiplyArguments(compiled, command).with(6, command.columns - 4)
		readExport(instance, 'multiply')(...values, 0, 37)
		const expected = readRegion(reference.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		const actual = readRegion(compiled.memory, ACTIVATIONS + OUTPUT, 37 * 37)
		expect(computeRelativeError(expected, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the rows', () => {
		const whole = createContext()
		const split = createContext()
		const command = { weight: 0, rows: 37, columns: 64, input: 0, output: OUTPUT, count: 37 }
		new Kernel(whole).multiply(command, 0, 37)
		const kernel = new Kernel(split)
		kernel.multiply(command, 0, 13)
		kernel.multiply(command, 13, 37)
		expect(
			matchesBits(
				readRegion(whole.memory, ACTIVATIONS + OUTPUT, 37 * 37),
				readRegion(split.memory, ACTIVATIONS + OUTPUT, 37 * 37),
			),
		).toBe(true)
	})

	it('writes the same bits on two strict runs', () => {
		const first = createContext()
		const second = createContext()
		const command = { weight: 0, rows: 160, columns: 64, input: 0, output: OUTPUT, count: 48 }
		new Kernel(first).multiply(command, 0, 160)
		new Kernel(second).multiply(command, 0, 160)
		expect(
			matchesBits(
				readRegion(first.memory, ACTIVATIONS + OUTPUT, 48 * 160),
				readRegion(second.memory, ACTIVATIONS + OUTPUT, 48 * 160),
			),
		).toBe(true)
	})
})

describe('the WebAssembly attention against the TypeScript reference', () => {
	const command = { layer: 1, count: 5, past: 7 }
	const total = command.count * TEST_ARCHITECTURE.queries
	const length = command.count * TEST_ARCHITECTURE.dimension

	for (const strict of [true, false]) {
		it(`sits within 1e-4 on 5 tokens after 7 cached, strict ${strict}`, () => {
			const reference = createContext({ strict, compiled: false })
			const compiled = createContext({ strict })
			new Kernel(reference).attend(command, 0, total)
			new Kernel(compiled).attend(command, 0, total)
			const expected = readRegion(reference.memory, ATTENTION, length)
			const actual = readRegion(compiled.memory, ATTENTION, length)
			expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
		})
	}

	it('sits within 1e-4 on a first token, which attends only itself', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		const first = { layer: 0, count: 1, past: 0 }
		new Kernel(reference).attend(first, 0, TEST_ARCHITECTURE.queries)
		new Kernel(compiled).attend(first, 0, TEST_ARCHITECTURE.queries)
		const expected = readRegion(reference.memory, ATTENTION, TEST_ARCHITECTURE.dimension)
		const actual = readRegion(compiled.memory, ATTENTION, TEST_ARCHITECTURE.dimension)
		expect(computeRelativeError(expected, actual)).toBeLessThan(1e-4)
	})

	it('fails the bound when each head drops its last four lanes', () => {
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		new Kernel(reference).attend(command, 0, total)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildAttendArguments(compiled, command)
		readExport(instance, 'attend')(...values.with(7, (values[7] ?? 0) - 4), 0, total)
		const expected = readRegion(reference.memory, ATTENTION, length)
		const actual = readRegion(compiled.memory, ATTENTION, length)
		expect(computeRelativeError(expected, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the items', () => {
		const whole = createContext()
		const split = createContext()
		new Kernel(whole).attend(command, 0, total)
		const kernel = new Kernel(split)
		kernel.attend(command, 0, 7)
		kernel.attend(command, 7, total)
		expect(
			matchesBits(
				readRegion(whole.memory, ATTENTION, length),
				readRegion(split.memory, ATTENTION, length),
			),
		).toBe(true)
	})
})

describe('the WebAssembly gate against the TypeScript reference', () => {
	for (const strict of [true, false]) {
		for (const gate of GATE_COMMANDS) {
			it(`writes the reference bits, within 1e-4 of the oracle, on ${gate.count} rows of ${gate.width}, strict ${strict}`, () => {
				const reference = createContext({ strict, compiled: false })
				const compiled = createContext({ strict })
				const total = gate.count * gate.width
				new Kernel(reference).gate(gate, 0, total)
				new Kernel(compiled).gate(gate, 0, total)
				const expected = readRegion(reference.memory, ACTIVATIONS + gate.output, total)
				const actual = readRegion(compiled.memory, ACTIVATIONS + gate.output, total)
				expect(matchesBits(expected, actual)).toBe(true)
				const oracle = computeGateReference(compiled.memory, ACTIVATIONS, gate)
				expect(computeRelativeError(oracle, actual)).toBeLessThan(1e-4)
			})
		}
	}

	it('fails the bound and the bits when the gate reads its rows one element late', () => {
		const gate = requireValue(GATE_COMMANDS[0])
		const total = gate.count * gate.width
		const reference = createContext({ compiled: false })
		const compiled = createContext()
		new Kernel(reference).gate(gate, 0, total)
		const instance = new WebAssembly.Instance(requireValue(compiled.module), {
			env: { memory: compiled.memory, exp: Math.exp },
		})
		const values = buildGateArguments(compiled, gate)
		readExport(instance, 'gate')(...values.with(0, (values[0] ?? 0) + 4), 0, total)
		const expected = readRegion(reference.memory, ACTIVATIONS + gate.output, total)
		const actual = readRegion(compiled.memory, ACTIVATIONS + gate.output, total)
		expect(matchesBits(expected, actual)).toBe(false)
		const oracle = computeGateReference(compiled.memory, ACTIVATIONS, gate)
		expect(computeRelativeError(oracle, actual)).toBeGreaterThan(1e-4)
	})

	it('writes the same bits whether one call or two shares run the items', () => {
		for (const strict of [true, false]) {
			const gate = requireValue(GATE_COMMANDS[0])
			const total = gate.count * gate.width
			const whole = createContext({ strict })
			const split = createContext({ strict })
			new Kernel(whole).gate(gate, 0, total)
			const kernel = new Kernel(split)
			kernel.gate(gate, 0, 2_501)
			kernel.gate(gate, 2_501, total)
			expect(
				matchesBits(
					readRegion(whole.memory, ACTIVATIONS + gate.output, total),
					readRegion(split.memory, ACTIVATIONS + gate.output, total),
				),
			).toBe(true)
		}
	})

	it('leaves every product outside its share as it was', () => {
		const gate = requireValue(GATE_COMMANDS[0])
		const context = createContext()
		const before = readRegion(context.memory, ACTIVATIONS + gate.output, 400)
		new Kernel(context).gate(gate, 100, 300)
		const after = readRegion(context.memory, ACTIVATIONS + gate.output, 400)
		expect(matchesBits(after.subarray(0, 100), before.subarray(0, 100))).toBe(true)
		expect(matchesBits(after.subarray(300), before.subarray(300))).toBe(true)
		expect(matchesBits(after.subarray(100, 300), before.subarray(100, 300))).toBe(false)
	})
})

describe('compileChatTemplate', () => {
	it('compiles the SmolLM2 template into its statements', () => {
		const [loop, prompt] = compileChatTemplate(SMOLLM2_CHAT_TEMPLATE)
		expect(loop).toMatchObject({
			statement: 'for',
			target: 'message',
			sequence: { expression: 'name', name: 'messages' },
		})
		expect(prompt).toStrictEqual({
			statement: 'if',
			condition: { expression: 'name', name: 'add_generation_prompt' },
			body: [
				{
					statement: 'output',
					value: { expression: 'literal', value: '<|im_start|>assistant\n' },
				},
			],
		})
	})

	it('refuses each feature outside the subset by name, with FORMAT (C12)', () => {
		for (const [feature, source] of CHAT_TEMPLATE_REFUSALS) {
			const error = captureError(() => compileChatTemplate(source))
			expect(isLearnError(error) && [error.code, error.context?.feature]).toStrictEqual([
				'FORMAT',
				feature,
			])
		}
	})

	it('refuses a malformed source with FORMAT at its line and column', () => {
		for (const [defect, source, line, column] of CHAT_TEMPLATE_MALFORMED) {
			const error = captureError(() => compileChatTemplate(source))
			expect(
				isLearnError(error) && [
					defect,
					error.code,
					error.context?.line,
					error.context?.column,
					error.context?.feature,
				],
			).toStrictEqual([defect, 'FORMAT', line, column, undefined])
		}
	})

	it('refuses a source that is not a string with ARGUMENT', () => {
		const error = captureError(() => Reflect.apply(compileChatTemplate, undefined, [7]))
		expect(isLearnError(error) && error.code).toBe('ARGUMENT')
	})

	it('compiles a tree JINJA_DEPTH_LIMIT high and refuses one level more', () => {
		const open = '{% if true %}'
		const close = '{% endif %}'
		expect(JINJA_DEPTH_LIMIT).toBe(64)
		expect(
			compileChatTemplate(`${open.repeat(JINJA_DEPTH_LIMIT)}x${close.repeat(JINJA_DEPTH_LIMIT)}`),
		).toHaveLength(1)
		const error = captureError(() =>
			compileChatTemplate(
				`${open.repeat(JINJA_DEPTH_LIMIT + 1)}x${close.repeat(JINJA_DEPTH_LIMIT + 1)}`,
			),
		)
		expect(isLearnError(error) && [error.code, error.message, error.context]).toStrictEqual([
			'FORMAT',
			`At line 1, column ${13 * JINJA_DEPTH_LIMIT + 7}, the chat template nests deeper than 64 levels.`,
			{ limit: 64, line: 1, column: 13 * JINJA_DEPTH_LIMIT + 7 },
		])
	})

	it('counts a left-to-right chain toward the height', () => {
		for (const operator of ['+', '~']) {
			const admitted = `{{ 1${` ${operator} 1`.repeat(JINJA_DEPTH_LIMIT - 1)} }}`
			const refused = `{{ 1${` ${operator} 1`.repeat(JINJA_DEPTH_LIMIT)} }}`
			expect(compileChatTemplate(admitted)).toHaveLength(1)
			const error = captureError(() => compileChatTemplate(refused))
			expect(isLearnError(error) && [error.code, error.message, error.context]).toStrictEqual([
				'FORMAT',
				'At line 1, column 1, the chat template nests deeper than 64 levels.',
				{ limit: 64, line: 1, column: 1 },
			])
		}
	})

	it('refuses deep nesting before the stack runs out', () => {
		const sources = [
			'{% if true %}'.repeat(100_000),
			`{{ ${'('.repeat(100_000)}1${')'.repeat(100_000)} }}`,
			`{{ ${'not '.repeat(100_000)}x }}`,
			`{{ ${"'a' if false else ".repeat(100_000)}'b' }}`,
		]
		for (const source of sources) {
			const error = captureError(() => compileChatTemplate(source))
			expect(isLearnError(error) && error.context?.limit).toBe(JINJA_DEPTH_LIMIT)
		}
	})

	it('compiles a run of statements up to the tag that ends it', () => {
		const tokens = scanJinjaTokens('Hi {{ name }}{% endif %}')
		const [statements, end, height] = compileJinjaStatements(tokens, 0, 0, ['endif'], false)
		expect(statements).toStrictEqual([
			{ statement: 'text', text: 'Hi ' },
			{ statement: 'output', value: { expression: 'name', name: 'name' } },
		])
		expect([tokens[end]?.token, tokens[end + 1]?.text, height]).toStrictEqual(['block', 'endif', 1])
		expect(compileJinjaStatements(scanJinjaTokens('Hi'), 0, 0, [], false)[2]).toBe(0)
		const missing = captureError(() =>
			compileJinjaStatements(scanJinjaTokens('Hi'), 0, 0, ['endif'], false),
		)
		expect(isLearnError(missing) && missing.code).toBe('FORMAT')
	})

	it('compiles a set, a break, and a continue block', () => {
		expect(compileJinjaBlock(scanJinjaTokens('{% set turn = 1 %}x'), 1, 0, false)).toStrictEqual([
			{ statement: 'set', target: 'turn', value: { expression: 'literal', value: 1 } },
			6,
			1,
		])
		expect(compileJinjaBlock(scanJinjaTokens('{% break %}'), 1, 0, true)).toStrictEqual([
			{ statement: 'break' },
			3,
			0,
		])
		expect(compileJinjaBlock(scanJinjaTokens('{% continue %}'), 1, 0, true)[0]).toStrictEqual({
			statement: 'continue',
		})
		const outside = captureError(() =>
			compileJinjaBlock(scanJinjaTokens('{% continue %}'), 1, 0, false),
		)
		expect(isLearnError(outside) && outside.code).toBe('FORMAT')
	})

	it('compiles an elif as an alternate holding one if', () => {
		const [statement, , height] = compileJinjaIf(
			scanJinjaTokens('{% if a %}A{% elif b %}B{% else %}C{% endif %}'),
			2,
			0,
			false,
		)
		expect(height).toBe(2)
		expect(statement).toStrictEqual({
			statement: 'if',
			condition: { expression: 'name', name: 'a' },
			body: [{ statement: 'text', text: 'A' }],
			alternate: [
				{
					statement: 'if',
					condition: { expression: 'name', name: 'b' },
					body: [{ statement: 'text', text: 'B' }],
					alternate: [{ statement: 'text', text: 'C' }],
				},
			],
		})
	})

	it('compiles a for loop with its body', () => {
		expect(
			compileJinjaFor(scanJinjaTokens('{% for m in messages %}x{% endfor %}'), 2, 0)[0],
		).toStrictEqual({
			statement: 'for',
			target: 'm',
			sequence: { expression: 'name', name: 'messages' },
			body: [{ statement: 'text', text: 'x' }],
		})
	})

	it('compiles an inline if only where it is admitted', () => {
		const tokens = scanJinjaTokens("{{ 'a' if x else 'b' }}")
		expect(compileJinjaExpression(tokens, 1, 1, true)[0]).toStrictEqual({
			expression: 'conditional',
			condition: { expression: 'name', name: 'x' },
			consequent: { expression: 'literal', value: 'a' },
			alternate: { expression: 'literal', value: 'b' },
		})
		expect(compileJinjaExpression(tokens, 1, 1, false).slice(0, 2)).toStrictEqual([
			{ expression: 'literal', value: 'a' },
			2,
		])
	})

	it('compiles a chain left to right', () => {
		expect(
			compileJinjaChain(scanJinjaTokens("{{ 'a' ~ 'b' ~ 'c' }}"), 1, 1, ['~'], compileJinjaUnary),
		).toStrictEqual([
			{
				expression: 'binary',
				operator: '~',
				left: {
					expression: 'binary',
					operator: '~',
					left: { expression: 'literal', value: 'a' },
					right: { expression: 'literal', value: 'b' },
				},
				right: { expression: 'literal', value: 'c' },
			},
			6,
			2,
		])
	})

	it('compiles not over its operand, any number of times', () => {
		expect(compileJinjaNegation(scanJinjaTokens('{{ not not x }}'), 1, 1)[0]).toStrictEqual({
			expression: 'not',
			value: { expression: 'not', value: { expression: 'name', name: 'x' } },
		})
		expect(
			compileJinjaExpression(scanJinjaTokens('{{ not a == b }}'), 1, 1, true)[0],
		).toMatchObject({
			expression: 'not',
			value: { expression: 'binary', operator: '==' },
		})
	})

	it('compiles a comparison chain as the and of each pair', () => {
		const a = { expression: 'name', name: 'a' }
		const b = { expression: 'name', name: 'b' }
		const c = { expression: 'name', name: 'c' }
		expect(compileJinjaComparison(scanJinjaTokens('{{ a < b not in c }}'), 1, 1)[0]).toStrictEqual({
			expression: 'binary',
			operator: 'and',
			left: { expression: 'binary', operator: '<', left: a, right: b },
			right: { expression: 'binary', operator: 'not in', left: b, right: c },
		})
	})

	it('reads ~ before +, as Jinja does', () => {
		expect(compileJinjaSum(scanJinjaTokens("{{ 'a' + 'b' ~ 'c' }}"), 1, 1)[0]).toStrictEqual({
			expression: 'binary',
			operator: '+',
			left: { expression: 'literal', value: 'a' },
			right: {
				expression: 'binary',
				operator: '~',
				left: { expression: 'literal', value: 'b' },
				right: { expression: 'literal', value: 'c' },
			},
		})
	})

	it('compiles member reads, a call, a filter, and a negated test on one operand', () => {
		const message = {
			expression: 'member',
			object: { expression: 'name', name: 'message' },
			key: { expression: 'literal', value: 'content' },
		}
		expect(
			compileJinjaUnary(scanJinjaTokens("{{ message['content'] | trim() }}"), 1, 1)[0],
		).toStrictEqual({ expression: 'filter', name: 'trim', value: message })
		expect(
			compileJinjaUnary(scanJinjaTokens('{{ message.content is not none }}'), 1, 1)[0],
		).toStrictEqual({
			expression: 'not',
			value: { expression: 'test', name: 'none', value: message },
		})
		expect(compileJinjaUnary(scanJinjaTokens('{{ messages.0 }}'), 1, 1)[0]).toStrictEqual({
			expression: 'member',
			object: { expression: 'name', name: 'messages' },
			key: { expression: 'literal', value: 0 },
		})
		expect(compileJinjaUnary(scanJinjaTokens("{{ shout('Hi') }}"), 1, 1)[0]).toStrictEqual({
			expression: 'call',
			callee: { expression: 'name', name: 'shout' },
			arguments: [{ expression: 'literal', value: 'Hi' }],
		})
	})

	it('compiles literals, joined strings, and parentheses', () => {
		expect(compileJinjaPrimary(scanJinjaTokens(`{{ 'a' "b" }}`), 1, 1)).toStrictEqual([
			{ expression: 'literal', value: 'ab' },
			3,
			0,
		])
		expect(compileJinjaPrimary(scanJinjaTokens('{{ None }}'), 1, 1)[0]).toStrictEqual({
			expression: 'literal',
			value: null,
		})
		expect(compileJinjaPrimary(scanJinjaTokens('{{ (x) }}'), 1, 1).slice(0, 2)).toStrictEqual([
			{ expression: 'name', name: 'x' },
			4,
		])
	})

	it('compiles call arguments, a trailing comma included', () => {
		expect(
			compileJinjaArguments(scanJinjaTokens("{{ raise_exception('No', ) }}"), 2, 1),
		).toStrictEqual([[{ expression: 'literal', value: 'No' }], 6, 0])
		expect(compileJinjaArguments(scanJinjaTokens('{{ f() }}'), 2, 1)).toStrictEqual([[], 4, 0])
	})
})
