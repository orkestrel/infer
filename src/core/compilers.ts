import type {
	ChatTemplateExpression,
	ChatTemplateOperator,
	ChatTemplateStatement,
	ChatTemplateToken,
} from './types.js'
import { keyOf } from '@orkestrel/contract'
import { JINJA_FUNCTIONS, JINJA_LITERALS, JINJA_OPERATOR_FEATURES } from './constants.js'
import { LearnError } from './errors.js'
import {
	buildJinjaError,
	buildKernel,
	checkJinjaClose,
	checkJinjaDepth,
	checkJinjaLoopMember,
	checkJinjaTarget,
	checkJinjaToken,
	decodeJinjaNumber,
	decodeJinjaString,
	matchesJinjaToken,
	normalizeJinjaSource,
	readJinjaToken,
	renderJinjaToken,
	quoteFaultText,
	scanJinjaTokens,
} from './helpers.js'
import { isJinjaComparison } from './validators.js'

/**
 * Compiles the kernel module for one mode and one memory sharing, or returns undefined where the
 * host refuses its bytes.
 *
 * @remarks
 * The host refuses the bytes when `WebAssembly.validate` returns false: a host without fixed-width
 * SIMD refuses both modes, and a host without relaxed SIMD refuses the fast mode. An executor whose
 * context carries no module then runs the TypeScript reference kernels.
 *
 * @param strict - If `true`, compiles the strict mode; if `false`, the fast mode
 * @param shared - If `true`, the module imports a shared memory, for a thread executor; if `false`,
 * an unshared one, for a serial executor
 * @returns The compiled module, or undefined when the host refuses it
 *
 * @example
 * ```ts
 * const module = compileKernel(false, true)
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export function compileKernel(strict: boolean, shared: boolean): WebAssembly.Module | undefined {
	const bytes = buildKernel(strict, shared)
	return WebAssembly.validate(bytes) ? new WebAssembly.Module(bytes) : undefined
}

/**
 * Compiles a chat template's Jinja source into its statements, as learn's Jinja subset admits it.
 *
 * @remarks
 * The source is normalized and scanned as Jinja's lexer reads it under Hugging Face's settings:
 * `trim_blocks` and `lstrip_blocks` on, and the whitespace markers applied. Thrown with the
 * `ARGUMENT` code when the source is not a string. Thrown with the `FORMAT` code, the position in
 * `context.line` and `context.column`, for a malformed source; for a feature the subset leaves out,
 * also naming it in `context.feature`; and for a template that nests more than `JINJA_DEPTH_LIMIT`
 * levels below its top, also holding the limit in `context.limit`. A top-level statement sits at
 * level 0, and each statement, operand, and parenthesized expression one level below what holds
 * it, so 64 nested `if` blocks and a chain of 64 operands compile, and one more of either refuses.
 *
 * @param source - The template's Jinja source
 * @returns The compiled statements, in order
 *
 * @example
 * ```ts
 * compileChatTemplate('{{ bos_token }}') // [{ statement: 'output', value: { expression: 'name', name: 'bos_token' } }]
 * ```
 */
export function compileChatTemplate(source: string): readonly ChatTemplateStatement[] {
	if (typeof source !== 'string') {
		throw new LearnError('A chat template compiles from a string of Jinja source.', {
			code: 'ARGUMENT',
		})
	}
	const [statements] = compileJinjaStatements(
		scanJinjaTokens(normalizeJinjaSource(source)),
		0,
		0,
		[],
		false,
	)
	return statements
}

/**
 * Compiles a run of chat-template statements, up to the end of the source or to a block tag whose
 * name ends the run.
 *
 * @remarks
 * Thrown with the `FORMAT` code, as `compileChatTemplate` states, and when the source ends while
 * `ends` names a tag that has not come.
 *
 * @param tokens - The template's tokens
 * @param start - The position of the run's first token
 * @param depth - The level of the run's statements, 0 at the top of the template
 * @param ends - The names of the block tags that end the run; none, at the top of the template
 * @param loop - If `true`, the run sits inside a `for` loop and admits `break` and `continue`; if
 * `false`, it refuses both
 * @returns The statements, the position of the block tag that ends the run or of the `end` token,
 * and the tallest statement's height: the levels below it, 0 for text
 *
 * @example
 * ```ts
 * compileJinjaStatements(scanJinjaTokens('Hi{% endif %}'), 0, 0, ['endif'], false)[1] // 1
 * ```
 */
export function compileJinjaStatements(
	tokens: readonly ChatTemplateToken[],
	start: number,
	depth: number,
	ends: readonly string[],
	loop: boolean,
): readonly [statements: readonly ChatTemplateStatement[], end: number, height: number] {
	checkJinjaDepth(depth, readJinjaToken(tokens, start))
	const statements: ChatTemplateStatement[] = []
	const heights: number[] = []
	let index = start
	for (let step = 0; step < tokens.length; step += 1) {
		const token = readJinjaToken(tokens, index)
		if (token.token === 'end') {
			if (ends.length === 0) break
			throw buildJinjaError(
				token,
				`ends before a ${ends.map((name) => `{% ${name} %}`).join(' or ')} tag closes the block`,
			)
		}
		if (token.token === 'text') {
			statements.push({ statement: 'text', text: token.text })
			heights.push(0)
			index += 1
			continue
		}
		if (token.token === 'variable') {
			const [value, next, height] = compileJinjaExpression(tokens, index + 1, depth + 1, true)
			checkJinjaDepth(height + 1, token)
			statements.push({ statement: 'output', value })
			heights.push(height + 1)
			index = checkJinjaClose(tokens, next, false)
			continue
		}
		if (token.token !== 'block') {
			throw buildJinjaError(token, `holds ${renderJinjaToken(token)} outside a tag`)
		}
		const name = readJinjaToken(tokens, index + 1)
		if (name.token === 'name' && ends.includes(name.text)) break
		const [statement, next, height] = compileJinjaBlock(tokens, index + 1, depth, loop)
		statements.push(statement)
		heights.push(height)
		index = next
	}
	return [statements, index, heights.reduce((top, height) => Math.max(top, height), 0)]
}

/**
 * Compiles one chat-template block tag from its name: `if`, `for`, `set`, `break`, or `continue`.
 *
 * @remarks
 * Thrown with the `FORMAT` code, as `compileChatTemplate` states: a tag outside the subset, such as
 * `macro` or `generation`, names itself in `context.feature`, and so do the `set` forms the subset
 * leaves out (`namespace`, `tuple target`, `set block`, and `loop assignment`).
 *
 * @param tokens - The template's tokens
 * @param index - The position of the tag's name
 * @param depth - The level of the statement, 0 at the top of the template
 * @param loop - If `true`, the tag sits inside a `for` loop and admits `break` and `continue`; if
 * `false`, it refuses both
 * @returns The statement, the position after its closing tag, and its height: the levels below it
 *
 * @example
 * ```ts
 * compileJinjaBlock(scanJinjaTokens('{% set turn = 1 %}'), 1, 0, false)[0] // { statement: 'set', target: 'turn', value: { expression: 'literal', value: 1 } }
 * ```
 */
export function compileJinjaBlock(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
	loop: boolean,
): readonly [statement: ChatTemplateStatement, end: number, height: number] {
	const name = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, name)
	if (name.token !== 'name') {
		throw buildJinjaError(name, `expects a tag name and finds ${renderJinjaToken(name)}`)
	}
	switch (name.text) {
		case 'if':
			return compileJinjaIf(tokens, index + 1, depth, loop)
		case 'for':
			return compileJinjaFor(tokens, index + 1, depth)
		case 'set': {
			const target = readJinjaToken(tokens, index + 1)
			checkJinjaTarget(target)
			const after = readJinjaToken(tokens, index + 2)
			const feature = matchesJinjaToken(after, 'operator', '.')
				? 'namespace'
				: matchesJinjaToken(after, 'operator', ',')
					? 'tuple target'
					: matchesJinjaToken(after, 'operator', '=')
						? target.text === 'loop'
							? 'loop assignment'
							: undefined
						: 'set block'
			if (feature !== undefined) {
				throw buildJinjaError(
					name,
					`writes a ${quoteFaultText(feature)} form of {% set %}, which the subset does not admit`,
					{ feature },
				)
			}
			const [value, next, height] = compileJinjaExpression(tokens, index + 3, depth + 1, true)
			checkJinjaDepth(height + 1, name)
			return [
				{ statement: 'set', target: target.text, value },
				checkJinjaClose(tokens, next, false),
				height + 1,
			]
		}
		case 'break':
		case 'continue': {
			if (!loop) throw buildJinjaError(name, `writes {% ${name.text} %} outside a for loop`)
			return [{ statement: name.text }, checkJinjaClose(tokens, index + 1, false), 0]
		}
		case 'elif':
		case 'else':
		case 'endif':
		case 'endfor':
			throw buildJinjaError(name, `writes {% ${name.text} %}, which closes no open block`)
		default:
			throw buildJinjaError(
				name,
				`uses the tag ${quoteFaultText(name.text)}, which the subset does not admit`,
				{ feature: name.text },
			)
	}
}

/**
 * Compiles a chat-template `if` tag after its name, with its `elif` and `else` branches, through its
 * `{% endif %}`.
 *
 * @remarks
 * An `elif` compiles to an `alternate` holding one `if`. The condition admits no inline `if`, as
 * Jinja's does not. Thrown with the `FORMAT` code, as `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position after the `if` or `elif` name
 * @param depth - The level of the statement, 0 at the top of the template
 * @param loop - If `true`, the tag sits inside a `for` loop; if `false`, it does not
 * @returns The statement, the position after its `{% endif %}`, and its height: the levels below it
 *
 * @example
 * ```ts
 * compileJinjaIf(scanJinjaTokens('{% if x %}A{% endif %}'), 2, 0, false)[1] // 8
 * ```
 */
export function compileJinjaIf(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
	loop: boolean,
): readonly [statement: ChatTemplateStatement, end: number, height: number] {
	const start = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, start)
	const [condition, next, conditionHeight] = compileJinjaExpression(tokens, index, depth + 1, false)
	const [body, end, bodyHeight] = compileJinjaStatements(
		tokens,
		checkJinjaClose(tokens, next, true),
		depth + 1,
		['elif', 'else', 'endif'],
		loop,
	)
	const branch = readJinjaToken(tokens, end + 1)
	if (branch.text === 'elif') {
		const [alternate, after, alternateHeight] = compileJinjaIf(tokens, end + 2, depth + 1, loop)
		const height = 1 + Math.max(conditionHeight, bodyHeight, alternateHeight)
		checkJinjaDepth(height, start)
		return [{ statement: 'if', condition, body, alternate: [alternate] }, after, height]
	}
	if (branch.text === 'else') {
		const [alternate, close, alternateHeight] = compileJinjaStatements(
			tokens,
			checkJinjaClose(tokens, end + 2, true),
			depth + 1,
			['endif'],
			loop,
		)
		const height = 1 + Math.max(conditionHeight, bodyHeight, alternateHeight)
		checkJinjaDepth(height, start)
		return [
			{ statement: 'if', condition, body, alternate },
			checkJinjaClose(tokens, close + 2, false),
			height,
		]
	}
	const height = 1 + Math.max(conditionHeight, bodyHeight)
	checkJinjaDepth(height, start)
	return [{ statement: 'if', condition, body }, checkJinjaClose(tokens, end + 2, false), height]
}

/**
 * Compiles a chat-template `for` tag after its name, through its `{% endfor %}`.
 *
 * @remarks
 * The sequence admits no inline `if`, as Jinja's does not. Thrown with the `FORMAT` code, as
 * `compileChatTemplate` states: the loop forms the subset leaves out name themselves in
 * `context.feature` (`tuple target`, `loop filter`, `recursive loop`, and `for else`), and a target
 * named `loop`, which Jinja refuses, is malformed.
 *
 * @param tokens - The template's tokens
 * @param index - The position after the `for` name
 * @param depth - The level of the statement, 0 at the top of the template
 * @returns The statement, the position after its `{% endfor %}`, and its height: the levels below it
 *
 * @example
 * ```ts
 * compileJinjaFor(scanJinjaTokens('{% for m in messages %}{% endfor %}'), 2, 0)[0] // { statement: 'for', target: 'm', sequence: { expression: 'name', name: 'messages' }, body: [] }
 * ```
 */
export function compileJinjaFor(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [statement: ChatTemplateStatement, end: number, height: number] {
	const target = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, target)
	checkJinjaTarget(target)
	if (target.text === 'loop') {
		throw buildJinjaError(target, 'names "loop" as a for loop\'s target, which Jinja refuses')
	}
	const after = readJinjaToken(tokens, index + 1)
	if (matchesJinjaToken(after, 'operator', ',')) {
		throw buildJinjaError(after, 'writes a tuple target, which the subset does not admit', {
			feature: 'tuple target',
		})
	}
	checkJinjaToken(tokens, index + 1, 'name', 'in')
	const [sequence, next, sequenceHeight] = compileJinjaExpression(
		tokens,
		index + 2,
		depth + 1,
		false,
	)
	const following = readJinjaToken(tokens, next)
	const feature = matchesJinjaToken(following, 'name', 'if')
		? 'loop filter'
		: matchesJinjaToken(following, 'name', 'recursive')
			? 'recursive loop'
			: undefined
	if (feature !== undefined) {
		throw buildJinjaError(following, `writes a ${feature}, which the subset does not admit`, {
			feature,
		})
	}
	const [body, end, bodyHeight] = compileJinjaStatements(
		tokens,
		checkJinjaClose(tokens, next, true),
		depth + 1,
		['endfor', 'else'],
		true,
	)
	const branch = readJinjaToken(tokens, end + 1)
	if (branch.text === 'else') {
		throw buildJinjaError(
			branch,
			'writes {% else %} on a for loop, which the subset does not admit',
			{
				feature: 'for else',
			},
		)
	}
	const height = 1 + Math.max(sequenceHeight, bodyHeight)
	checkJinjaDepth(height, target)
	return [
		{ statement: 'for', target: target.text, sequence, body },
		checkJinjaClose(tokens, end + 2, false),
		height,
	]
}

/**
 * Compiles one chat-template expression: an `or` chain, with an inline `if` when one is admitted.
 *
 * @remarks
 * An inline `if` without an `else` refuses with the `FORMAT` code, naming the `conditional without
 * else` feature in `context.feature`, because the compiled tree holds an alternate. Thrown with the
 * `FORMAT` code, as `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the expression's first token
 * @param depth - The level of the expression, one below the tag or operand that holds it
 * @param conditional - If `true`, admits `x if c else y`; if `false`, stops before an `if`, as
 * Jinja does in an `if` or `for` tag's header
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaExpression(scanJinjaTokens("{{ 'a' if x else 'b' }}"), 1, 1, true)[0].expression // 'conditional'
 * ```
 */
export function compileJinjaExpression(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
	conditional: boolean,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const start = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, start)
	const [value, next, height] = compileJinjaChain(
		tokens,
		index,
		depth,
		['or'],
		(inner, at, level) => compileJinjaChain(inner, at, level, ['and'], compileJinjaNegation),
	)
	const branch = readJinjaToken(tokens, next)
	if (!conditional || !matchesJinjaToken(branch, 'name', 'if')) return [value, next, height]
	const [condition, after, conditionHeight] = compileJinjaChain(
		tokens,
		next + 1,
		depth + 1,
		['or'],
		(inner, at, level) => compileJinjaChain(inner, at, level, ['and'], compileJinjaNegation),
	)
	if (!matchesJinjaToken(readJinjaToken(tokens, after), 'name', 'else')) {
		throw buildJinjaError(
			branch,
			'writes an inline if without else, which the subset does not admit',
			{ feature: 'conditional without else' },
		)
	}
	const [alternate, end, alternateHeight] = compileJinjaExpression(
		tokens,
		after + 1,
		depth + 1,
		true,
	)
	const total = 1 + Math.max(height, conditionHeight, alternateHeight)
	checkJinjaDepth(total, start)
	return [{ expression: 'conditional', condition, consequent: value, alternate }, end, total]
}

/**
 * Compiles a left-to-right chain of one precedence level's binary operators over its operands.
 *
 * @remarks
 * Each operator in `operators` joins the expression so far to the next operand, so `a + b + c`
 * compiles to `(a + b) + c`. Thrown with the `FORMAT` code, as `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the first operand
 * @param depth - The level of the chain, one below the tag or operand that holds it
 * @param operators - The operators of the level, written as a name or an operator token
 * @param operand - Compiles one operand at a position and depth
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaChain(scanJinjaTokens("{{ 'a' ~ 'b' }}"), 1, 1, ['~'], compileJinjaUnary)[0].expression // 'binary'
 * ```
 */
export function compileJinjaChain(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
	operators: readonly ChatTemplateOperator[],
	operand: (
		tokens: readonly ChatTemplateToken[],
		index: number,
		depth: number,
	) => readonly [expression: ChatTemplateExpression, end: number, height: number],
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const start = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, start)
	const [first, after, firstHeight] = operand(tokens, index, depth)
	let expression = first
	let height = firstHeight
	let position = after
	for (let step = 0; step < tokens.length; step += 1) {
		const token = readJinjaToken(tokens, position)
		const operator = operators.find(
			(candidate) =>
				(token.token === 'name' || token.token === 'operator') && token.text === candidate,
		)
		if (operator === undefined) break
		const [right, next, rightHeight] = operand(tokens, position + 1, depth + 1)
		expression = { expression: 'binary', operator, left: expression, right }
		height = 1 + Math.max(height, rightHeight)
		checkJinjaDepth(height, start)
		position = next
	}
	return [expression, position, height]
}

/**
 * Compiles a chat-template operand that `not` may negate, any number of times.
 *
 * @remarks
 * Thrown with the `FORMAT` code, as `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the operand's first token
 * @param depth - The level of the operand, one below the tag or operand that holds it
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaNegation(scanJinjaTokens('{{ not x }}'), 1, 1)[0].expression // 'not'
 * ```
 */
export function compileJinjaNegation(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const token = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, token)
	if (!matchesJinjaToken(token, 'name', 'not')) return compileJinjaComparison(tokens, index, depth)
	const [value, next, height] = compileJinjaNegation(tokens, index + 1, depth + 1)
	checkJinjaDepth(height + 1, token)
	return [{ expression: 'not', value }, next, height + 1]
}

/**
 * Compiles a chat-template comparison: a sum, or a chain of sums joined by `==`, `!=`, `<`, `>`,
 * `<=`, `>=`, `in`, and `not in`.
 *
 * @remarks
 * A chain compiles as Python reads it: `a < b < c` is `a < b and b < c`. Thrown with the `FORMAT`
 * code, as `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the comparison's first token
 * @param depth - The level of the comparison, one below the tag or operand that holds it
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaComparison(scanJinjaTokens("{{ role not in 'system' }}"), 1, 1)[0] // { expression: 'binary', operator: 'not in', … }
 * ```
 */
export function compileJinjaComparison(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const start = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, start)
	const [first, after, firstHeight] = compileJinjaSum(tokens, index, depth)
	const links: Array<
		readonly [operator: ChatTemplateOperator, operand: ChatTemplateExpression, height: number]
	> = []
	let position = after
	for (let step = 0; step < tokens.length; step += 1) {
		const token = readJinjaToken(tokens, position)
		const negated =
			matchesJinjaToken(token, 'name', 'not') &&
			matchesJinjaToken(readJinjaToken(tokens, position + 1), 'name', 'in')
		const operator: ChatTemplateOperator | undefined =
			token.token === 'operator' && isJinjaComparison(token.text)
				? token.text
				: matchesJinjaToken(token, 'name', 'in')
					? 'in'
					: negated
						? 'not in'
						: undefined
		if (operator === undefined) break
		const [operand, next, height] = compileJinjaSum(tokens, position + (negated ? 2 : 1), depth + 1)
		links.push([operator, operand, height])
		position = next
	}
	const pairs = links.map(
		([operator, operand, height], link): readonly [ChatTemplateExpression, number] => {
			const left = links[link - 1]
			return [
				{ expression: 'binary', operator, left: left?.[1] ?? first, right: operand },
				1 + Math.max(left?.[2] ?? firstHeight, height),
			]
		},
	)
	const [joined, joinedHeight] = pairs
		.slice(1)
		.reduce(
			(left, right): readonly [ChatTemplateExpression, number] => [
				{ expression: 'binary', operator: 'and', left: left[0], right: right[0] },
				1 + Math.max(left[1], right[1]),
			],
			pairs[0] ?? [first, firstHeight],
		)
	checkJinjaDepth(joinedHeight, start)
	return [joined, position, joinedHeight]
}

/**
 * Compiles a chat-template sum: a chain of `~` concatenations joined by `+`.
 *
 * @remarks
 * Jinja reads `~` before `+`, so `a + b ~ c` is `a + (b ~ c)`. A `-` refuses with the `FORMAT`
 * code, naming the `subtraction` feature in `context.feature`. Thrown with the `FORMAT` code, as
 * `compileChatTemplate` states.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the sum's first token
 * @param depth - The level of the sum, one below the tag or operand that holds it
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaSum(scanJinjaTokens("{{ 'a' + 'b' }}"), 1, 1)[0] // { expression: 'binary', operator: '+', … }
 * ```
 */
export function compileJinjaSum(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const [value, next, height] = compileJinjaChain(tokens, index, depth, ['+'], (inner, at, level) =>
		compileJinjaChain(inner, at, level, ['~'], compileJinjaUnary),
	)
	const token = readJinjaToken(tokens, next)
	if (matchesJinjaToken(token, 'operator', '-')) {
		throw buildJinjaError(token, 'subtracts, which the subset does not admit', {
			feature: JINJA_OPERATOR_FEATURES['-'],
		})
	}
	return [value, next, height]
}

/**
 * Compiles a chat-template operand with its member reads, calls, filters, and tests: everything
 * Jinja reads tighter than `~`.
 *
 * @remarks
 * `object.name`, `object.0`, and `object[key]` compile to `member` reads, and `name(…)` to a call;
 * a call on any other expression, a method call included, refuses. `| trim` and `| length` compile
 * to filters, with or without empty parentheses, and `is defined`, `is none`, and `is string` to
 * tests, `is not` adding a `not`. Thrown with the `FORMAT` code, as `compileChatTemplate` states:
 * each form outside the subset names itself in `context.feature`, such as a filter or test by its
 * name, `slice`, `filter arguments`, `test arguments`, `method call`, `unary minus`, and the
 * arithmetic `JINJA_OPERATOR_FEATURES` names.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the operand's first token
 * @param depth - The level of the operand, one below the tag or operand that holds it
 * @returns The expression, the position after it, and its height
 *
 * @example
 * ```ts
 * compileJinjaUnary(scanJinjaTokens("{{ message['content'] | trim }}"), 1, 1)[0].expression // 'filter'
 * ```
 */
export function compileJinjaUnary(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const start = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, start)
	if (matchesJinjaToken(start, 'operator', '-') || matchesJinjaToken(start, 'operator', '+')) {
		const feature = start.text === '-' ? 'unary minus' : 'unary plus'
		throw buildJinjaError(start, `writes a ${feature}, which the subset does not admit`, {
			feature,
		})
	}
	const [primary, after, primaryHeight] = compileJinjaPrimary(tokens, index, depth)
	let expression = primary
	let height = primaryHeight
	let position = after
	for (let step = 0; step < tokens.length; step += 1) {
		const token = readJinjaToken(tokens, position)
		if (matchesJinjaToken(token, 'operator', '.')) {
			const name = readJinjaToken(tokens, position + 1)
			if (name.token !== 'name' && name.token !== 'integer') {
				throw buildJinjaError(
					name,
					`expects a name or an integer after "." and finds ${renderJinjaToken(name)}`,
				)
			}
			const key: ChatTemplateExpression = {
				expression: 'literal',
				value: name.token === 'name' ? name.text : decodeJinjaNumber(name),
			}
			checkJinjaLoopMember(expression, key, name)
			expression = { expression: 'member', object: expression, key }
			height = 1 + Math.max(height, 0)
			position += 2
		} else if (matchesJinjaToken(token, 'operator', '[')) {
			const first = readJinjaToken(tokens, position + 1)
			if (matchesJinjaToken(first, 'operator', ':') || matchesJinjaToken(first, 'operator', ']')) {
				const feature = first.text === ':' ? 'slice' : 'tuple'
				throw buildJinjaError(
					first,
					`writes a ${feature} subscript, which the subset does not admit`,
					{
						feature,
					},
				)
			}
			const [key, next, keyHeight] = compileJinjaExpression(tokens, position + 1, depth + 1, true)
			const closing = readJinjaToken(tokens, next)
			if (
				matchesJinjaToken(closing, 'operator', ':') ||
				matchesJinjaToken(closing, 'operator', ',')
			) {
				const feature = closing.text === ':' ? 'slice' : 'tuple'
				throw buildJinjaError(
					closing,
					`writes a ${feature} subscript, which the subset does not admit`,
					{ feature },
				)
			}
			checkJinjaToken(tokens, next, 'operator', ']')
			checkJinjaLoopMember(expression, key, first)
			expression = { expression: 'member', object: expression, key }
			height = 1 + Math.max(height, keyHeight)
			position = next + 1
		} else if (matchesJinjaToken(token, 'operator', '(')) {
			if (expression.expression !== 'name') {
				const feature = expression.expression === 'member' ? 'method call' : 'call'
				throw buildJinjaError(token, `writes a ${feature}, which the subset does not admit`, {
					feature,
				})
			}
			const [values, next, valuesHeight] = compileJinjaArguments(tokens, position, depth + 1)
			expression = { expression: 'call', callee: expression, arguments: values }
			height = 1 + Math.max(height, valuesHeight)
			position = next
		} else {
			break
		}
		checkJinjaDepth(height, start)
	}
	let filtered = expression
	let filteredHeight = height
	let cursor = position
	for (let step = 0; step < tokens.length; step += 1) {
		const token = readJinjaToken(tokens, cursor)
		const test = matchesJinjaToken(token, 'name', 'is')
		if (!test && !matchesJinjaToken(token, 'operator', '|')) {
			if (matchesJinjaToken(token, 'operator', '(')) {
				throw buildJinjaError(token, 'calls a filter or a test, which the subset does not admit', {
					feature: 'call',
				})
			}
			break
		}
		const negated = test && matchesJinjaToken(readJinjaToken(tokens, cursor + 1), 'name', 'not')
		const at = cursor + (negated ? 2 : 1)
		const name = readJinjaToken(tokens, at)
		if (name.token !== 'name') {
			throw buildJinjaError(
				name,
				`expects a ${test ? 'test' : 'filter'} name and finds ${renderJinjaToken(name)}`,
			)
		}
		const admitted = test ? ['defined', 'none', 'string'] : ['trim', 'length']
		const dotted = matchesJinjaToken(readJinjaToken(tokens, at + 1), 'operator', '.')
		if (dotted || !admitted.includes(name.text)) {
			const spelled = dotted ? `${name.text}.${readJinjaToken(tokens, at + 2).text}` : name.text
			throw buildJinjaError(
				name,
				`uses the ${test ? 'test' : 'filter'} ${quoteFaultText(spelled)}, which the subset does not admit`,
				{ feature: spelled },
			)
		}
		const following = readJinjaToken(tokens, at + 1)
		const empty =
			matchesJinjaToken(following, 'operator', '(') &&
			matchesJinjaToken(readJinjaToken(tokens, at + 2), 'operator', ')')
		const argued = test
			? !empty &&
				(matchesJinjaToken(following, 'operator', '(') ||
					matchesJinjaToken(following, 'operator', '[') ||
					matchesJinjaToken(following, 'operator', '{') ||
					['string', 'integer', 'float'].includes(following.token) ||
					(following.token === 'name' && !['else', 'or', 'and'].includes(following.text)))
			: !empty && matchesJinjaToken(following, 'operator', '(')
		if (test && matchesJinjaToken(following, 'name', 'is')) {
			throw buildJinjaError(following, 'chains two tests with "is", which Jinja refuses')
		}
		if (argued) {
			const feature = test ? 'test arguments' : 'filter arguments'
			throw buildJinjaError(following, `passes ${feature}, which the subset does not admit`, {
				feature,
			})
		}
		const applied: ChatTemplateExpression = test
			? { expression: 'test', name: name.text, value: filtered }
			: { expression: 'filter', name: name.text, value: filtered }
		filtered = negated ? { expression: 'not', value: applied } : applied
		filteredHeight += negated ? 2 : 1
		cursor = at + (empty ? 3 : 1)
		checkJinjaDepth(filteredHeight, start)
	}
	const following = readJinjaToken(tokens, cursor)
	const arithmetic =
		following.token === 'operator' && following.text !== '-'
			? keyOf(JINJA_OPERATOR_FEATURES)(following.text)
				? JINJA_OPERATOR_FEATURES[following.text]
				: undefined
			: undefined
	if (arithmetic !== undefined) {
		throw buildJinjaError(following, `writes ${arithmetic}, which the subset does not admit`, {
			feature: arithmetic,
		})
	}
	return [filtered, cursor, filteredHeight]
}

/**
 * Compiles a chat-template primary: a name, a literal, or an expression in parentheses.
 *
 * @remarks
 * `true`, `false`, and `none` compile to literals in either case, and adjacent strings join into
 * one, as Jinja reads them. One of the `JINJA_FUNCTIONS` refuses, naming itself in
 * `context.feature`, except `raise_exception` before a call. Thrown with the `FORMAT` code, as
 * `compileChatTemplate` states: a list, a dict, and a tuple name themselves in `context.feature`
 * (`list literal`, `dict literal`, and `tuple`).
 *
 * @param tokens - The template's tokens
 * @param index - The position of the primary's token
 * @param depth - The level of the primary, one below the tag or operand that holds it
 * @returns The expression, the position after it, and its height, 0 for a name or a literal
 *
 * @example
 * ```ts
 * compileJinjaPrimary(scanJinjaTokens("{{ 'a' 'b' }}"), 1, 1)[0] // { expression: 'literal', value: 'ab' }
 * ```
 */
export function compileJinjaPrimary(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [expression: ChatTemplateExpression, end: number, height: number] {
	const token = readJinjaToken(tokens, index)
	checkJinjaDepth(depth, token)
	switch (token.token) {
		case 'name': {
			if (keyOf(JINJA_LITERALS)(token.text)) {
				return [{ expression: 'literal', value: JINJA_LITERALS[token.text] }, index + 1, 0]
			}
			const called =
				token.text === 'raise_exception' &&
				matchesJinjaToken(readJinjaToken(tokens, index + 1), 'operator', '(')
			if (!called && JINJA_FUNCTIONS.some((name) => name === token.text)) {
				throw buildJinjaError(
					token,
					`uses the function ${quoteFaultText(token.text)}, which the subset does not admit`,
					{ feature: token.text },
				)
			}
			return [{ expression: 'name', name: token.text }, index + 1, 0]
		}
		case 'string': {
			const parts: string[] = []
			let position = index
			for (let step = 0; step < tokens.length; step += 1) {
				const part = readJinjaToken(tokens, position)
				if (part.token !== 'string') break
				parts.push(decodeJinjaString(part))
				position += 1
			}
			return [{ expression: 'literal', value: parts.join('') }, position, 0]
		}
		case 'integer':
		case 'float':
			return [{ expression: 'literal', value: decodeJinjaNumber(token) }, index + 1, 0]
		case 'operator': {
			if (token.text === '(') {
				if (matchesJinjaToken(readJinjaToken(tokens, index + 1), 'operator', ')')) {
					throw buildJinjaError(token, 'writes an empty tuple, which the subset does not admit', {
						feature: 'tuple',
					})
				}
				const [inner, next, height] = compileJinjaExpression(tokens, index + 1, depth + 1, true)
				if (matchesJinjaToken(readJinjaToken(tokens, next), 'operator', ',')) {
					throw buildJinjaError(token, 'writes a tuple, which the subset does not admit', {
						feature: 'tuple',
					})
				}
				checkJinjaToken(tokens, next, 'operator', ')')
				return [inner, next + 1, height]
			}
			if (token.text === '[' || token.text === '{') {
				const feature = token.text === '[' ? 'list literal' : 'dict literal'
				throw buildJinjaError(token, `writes a ${feature}, which the subset does not admit`, {
					feature,
				})
			}
			throw buildJinjaError(token, `expects a value and finds ${renderJinjaToken(token)}`)
		}
		default:
			throw buildJinjaError(token, `expects a value and finds ${renderJinjaToken(token)}`)
	}
}

/**
 * Compiles the positional arguments of a chat-template call, from its `(` through its `)`.
 *
 * @remarks
 * A trailing comma is admitted, as Jinja admits it. Thrown with the `FORMAT` code, as
 * `compileChatTemplate` states: `keyword arguments` and `argument unpacking` name themselves in
 * `context.feature`.
 *
 * @param tokens - The template's tokens
 * @param index - The position of the `(`
 * @param depth - The level of the arguments, one below the call that holds them
 * @returns The arguments, the position after the `)`, and the tallest argument's height
 *
 * @example
 * ```ts
 * compileJinjaArguments(scanJinjaTokens("{{ raise_exception('No') }}"), 2, 1)[0] // [{ expression: 'literal', value: 'No' }]
 * ```
 */
export function compileJinjaArguments(
	tokens: readonly ChatTemplateToken[],
	index: number,
	depth: number,
): readonly [values: readonly ChatTemplateExpression[], end: number, height: number] {
	checkJinjaDepth(depth, readJinjaToken(tokens, index))
	checkJinjaToken(tokens, index, 'operator', '(')
	const values: ChatTemplateExpression[] = []
	const heights: number[] = []
	let position = index + 1
	for (let step = 0; step < tokens.length; step += 1) {
		if (matchesJinjaToken(readJinjaToken(tokens, position), 'operator', ')')) break
		const later = position > index + 1
		if (later) checkJinjaToken(tokens, position, 'operator', ',')
		const at = later ? position + 1 : position
		const head = readJinjaToken(tokens, at)
		if (later && matchesJinjaToken(head, 'operator', ')')) {
			position = at
			break
		}
		const feature =
			matchesJinjaToken(head, 'operator', '*') || matchesJinjaToken(head, 'operator', '**')
				? 'argument unpacking'
				: head.token === 'name' &&
					  matchesJinjaToken(readJinjaToken(tokens, at + 1), 'operator', '=')
					? 'keyword arguments'
					: undefined
		if (feature !== undefined) {
			throw buildJinjaError(head, `passes ${feature}, which the subset does not admit`, {
				feature,
			})
		}
		const [value, next, height] = compileJinjaExpression(tokens, at, depth + 1, true)
		values.push(value)
		heights.push(height)
		position = next
	}
	checkJinjaToken(tokens, position, 'operator', ')')
	return [values, position + 1, heights.reduce((top, height) => Math.max(top, height), 0)]
}
