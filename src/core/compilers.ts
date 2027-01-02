import type { SchemaDocument, SchemaGrammar, SchemaNode, SchemaObjectProperty } from './types.js'
import {
	attempt,
	canonicalStringify,
	isArray,
	isBoolean,
	isFiniteNumber,
	isInteger,
	isNonNegativeInteger,
	isNull,
	isRecord,
	isSafeInteger,
	isString,
	JSON_SCHEMA_TYPES,
} from '@orkestrel/contract'
import { SCHEMA_GRAMMAR_CACHE, SCHEMA_GRAMMAR_KEYWORDS, UTF8_ENCODER } from './constants.js'
import { isInferError, InferError } from './errors.js'
import { buildKernel, buildSchemaKey } from './helpers.js'
import { isSchemaGrammar } from './validators.js'

/**
 * Compiles the kernel module for one mode and one memory sharing, or returns undefined where the
 * host refuses its bytes.
 *
 * @remarks
 * The host refuses the bytes when `WebAssembly.validate` returns false: a host without fixed-width
 * SIMD refuses every mode, and a host without relaxed SIMD refuses the fast mode's bytes. The fast
 * mode then retries with the strict fixed-width SIMD bytes, which carry neither `relaxed_dot` nor
 * `relaxed_madd`, and returns undefined only when the host refuses those too. The strict mode makes
 * one attempt. An executor whose context carries no module then runs the TypeScript reference
 * kernels.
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
	if (WebAssembly.validate(bytes)) return new WebAssembly.Module(bytes)
	if (!strict) {
		const fallback = buildKernel(true, shared)
		if (WebAssembly.validate(fallback)) return new WebAssembly.Module(fallback)
	}
	return undefined
}

/**
 * Compiles an `@orkestrel/contract` JSON Schema into an immutable pushdown `SchemaGrammar` for
 * `SchemaMask`, refusing malformed or unsatisfiable schemas upfront with the `ARGUMENT` code.
 *
 * @remarks
 * Supports `object` (`properties`, `required`, `additionalProperties`), `array` (`items`,
 * `prefixItems`, `minItems`, `maxItems`), `string` (`minLength`, `maxLength`), `number` and
 * `integer` (`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`), `boolean`, `null`,
 * `const`, `enum`, `anyOf`, `oneOf`, array-valued `type` (distributed whole-node across unique
 * members when `anyOf` and `oneOf` are absent), and unconstrained `{}` schemas. Contradictory
 * bounds, empty `enum`/`anyOf`/`oneOf`/`prefixItems`, empty/non-string/unknown `type` arrays,
 * unsupported constraint keywords listed in `SCHEMA_GRAMMAR_KEYWORDS` (`pattern`, `format`,
 * `multipleOf`, `allOf`, `$ref`, `if`, `then`, `else`, `dependentRequired`, `minProperties`,
 * `contains`, `unevaluatedProperties`), `uniqueItems` outside bounded string arrays with finite
 * `maxItems` and item `maxLength` (or paired with `prefixItems`, throwing `ARGUMENT` without
 * `unsatisfiable: true` when paired with an `object` branch), non-`maxLength` `propertyNames`
 * keywords,
 * unsatisfiable `not: {}`, `maxProperties` below `required.length`, required keys longer than
 * `propertyNames.maxLength`, or `required` keys absent from `properties` under
 * `additionalProperties: false` throw `InferError` with code `'ARGUMENT'`.
 *
 * Non-empty `not` objects, sibling keywords beside `anyOf`/`oneOf` (including validated `type`
 * arrays), and keywords outside `SCHEMA_GRAMMAR_KEYWORDS` (such as `patternProperties`) are
 * ignored silently by the compiler.
 *
 * An object node lists its properties in the order `properties` enumerates them, which is the order
 * `SchemaMask` writes them in, so two schemas that differ only in that order compile to two
 * grammars. JavaScript enumerates array-index keys, integers below 2^32 − 1, first, in numeric
 * order.
 *
 * @param schema - The JSON Schema document to compile
 * @returns The compiled immutable grammar
 *
 * @example
 * ```ts
 * const grammar = compileSchemaGrammar({
 * 	type: 'object',
 * 	properties: { status: { enum: ['met', 'unmet'] } },
 * 	required: ['status'],
 * 	additionalProperties: false,
 * })
 * grammar.nodes[grammar.root]?.form // 'object'
 * ```
 */
export function compileSchemaGrammar(schema: SchemaDocument): SchemaGrammar {
	const candidate: unknown = schema
	if (!isRecord(candidate)) {
		throw new InferError('A schema grammar needs a plain JSON Schema object.', {
			code: 'ARGUMENT',
			context: { schema: typeof candidate },
		})
	}
	const cacheKey = buildSchemaKey(candidate)
	if (cacheKey === undefined) {
		const serial = attempt(() => JSON.stringify(candidate))
		if (!serial.success) {
			throw new InferError('A schema grammar cannot compile a cyclic or unreadable schema.', {
				code: 'ARGUMENT',
				cause: serial.error,
			})
		}
	}
	const slot = Symbol.for('@orkestrel/infer:schemaGrammarCache')
	const existing: unknown = Reflect.get(compileSchemaGrammar, slot)
	const cache = existing instanceof Map ? existing : new Map<string, SchemaGrammar>()
	if (!(existing instanceof Map)) {
		Reflect.defineProperty(compileSchemaGrammar, slot, {
			value: cache,
			configurable: false,
			enumerable: false,
			writable: false,
		})
	}
	if (cacheKey !== undefined) {
		const cached: unknown = cache.get(cacheKey)
		if (cached !== undefined && isSchemaGrammar(cached)) {
			cache.delete(cacheKey)
			cache.set(cacheKey, cached)
			return cached
		}
	}
	const declaredTypeRaw = candidate['type']
	const validTypeList: readonly string[] = JSON_SCHEMA_TYPES
	if (declaredTypeRaw !== undefined) {
		if (isString(declaredTypeRaw)) {
			if (!validTypeList.includes(declaredTypeRaw)) {
				throw new InferError(
					`A schema grammar refuses unsupported JSON Schema type ${JSON.stringify(declaredTypeRaw)}.`,
					{ code: 'ARGUMENT', context: { type: declaredTypeRaw } },
				)
			}
		} else if (isArray(declaredTypeRaw)) {
			if (
				declaredTypeRaw.length === 0 ||
				!declaredTypeRaw.every((name) => isString(name) && validTypeList.includes(name))
			) {
				throw new InferError(
					`A schema grammar refuses unsupported JSON Schema type ${JSON.stringify(declaredTypeRaw)}.`,
					{ code: 'ARGUMENT', context: { type: declaredTypeRaw } },
				)
			}
		} else {
			throw new InferError(
				`A schema grammar refuses unsupported JSON Schema type ${JSON.stringify(declaredTypeRaw)}.`,
				{ code: 'ARGUMENT', context: { type: declaredTypeRaw } },
			)
		}
	}
	const declaredTypes: readonly string[] = isArray(declaredTypeRaw)
		? Array.from(new Set(declaredTypeRaw.filter(isString)))
		: isString(declaredTypeRaw)
			? [declaredTypeRaw]
			: []
	const declaredType = declaredTypes.length === 1 ? declaredTypes[0] : undefined
	for (const keyword of SCHEMA_GRAMMAR_KEYWORDS) {
		if (Object.hasOwn(candidate, keyword)) {
			throw new InferError(
				`A schema grammar refuses unsupported JSON Schema keyword ${JSON.stringify(keyword)}.`,
				{ code: 'ARGUMENT', context: { keyword } },
			)
		}
	}
	const notClause = candidate['not']
	if (notClause !== undefined) {
		if (!isRecord(notClause)) {
			throw new InferError('A schema grammar requires `not` to be a schema object.', {
				code: 'ARGUMENT',
			})
		}
		if (Object.keys(notClause).length === 0) {
			throw new InferError('The schema is unsatisfiable because `not: {}` forbids every value.', {
				code: 'ARGUMENT',
				context: { unsatisfiable: true },
			})
		}
	}
	const minLengthRaw = candidate['minLength']
	const maxLengthRaw = candidate['maxLength']
	if (
		minLengthRaw !== undefined &&
		(!isNonNegativeInteger(minLengthRaw) || !isSafeInteger(minLengthRaw))
	) {
		throw new InferError('A schema grammar requires `minLength` to be a non-negative integer.', {
			code: 'ARGUMENT',
			context: { minLength: minLengthRaw },
		})
	}
	if (
		maxLengthRaw !== undefined &&
		(!isNonNegativeInteger(maxLengthRaw) || !isSafeInteger(maxLengthRaw))
	) {
		throw new InferError('A schema grammar requires `maxLength` to be a non-negative integer.', {
			code: 'ARGUMENT',
			context: { maxLength: maxLengthRaw },
		})
	}
	if (minLengthRaw !== undefined && maxLengthRaw !== undefined && minLengthRaw > maxLengthRaw) {
		throw new InferError(
			`The schema is unsatisfiable because minLength (${minLengthRaw}) exceeds maxLength (${maxLengthRaw}).`,
			{
				code: 'ARGUMENT',
				context: { unsatisfiable: true, minLength: minLengthRaw, maxLength: maxLengthRaw },
			},
		)
	}
	const minItemsRaw = candidate['minItems']
	const maxItemsRaw = candidate['maxItems']
	if (
		minItemsRaw !== undefined &&
		(!isNonNegativeInteger(minItemsRaw) || !isSafeInteger(minItemsRaw))
	) {
		throw new InferError('A schema grammar requires `minItems` to be a non-negative integer.', {
			code: 'ARGUMENT',
			context: { minItems: minItemsRaw },
		})
	}
	if (
		maxItemsRaw !== undefined &&
		(!isNonNegativeInteger(maxItemsRaw) || !isSafeInteger(maxItemsRaw))
	) {
		throw new InferError('A schema grammar requires `maxItems` to be a non-negative integer.', {
			code: 'ARGUMENT',
			context: { maxItems: maxItemsRaw },
		})
	}
	const uniqueItemsRaw = candidate['uniqueItems']
	if (uniqueItemsRaw !== undefined && !isBoolean(uniqueItemsRaw)) {
		throw new InferError('A schema grammar requires `uniqueItems` to be a boolean.', {
			code: 'ARGUMENT',
			context: { uniqueItems: uniqueItemsRaw },
		})
	}
	if (minItemsRaw !== undefined && maxItemsRaw !== undefined && minItemsRaw > maxItemsRaw) {
		throw new InferError(
			`The schema is unsatisfiable because minItems (${minItemsRaw}) exceeds maxItems (${maxItemsRaw}).`,
			{
				code: 'ARGUMENT',
				context: { unsatisfiable: true, minItems: minItemsRaw, maxItems: maxItemsRaw },
			},
		)
	}
	const maxPropertiesRaw = candidate['maxProperties']
	if (
		maxPropertiesRaw !== undefined &&
		(!isNonNegativeInteger(maxPropertiesRaw) || !isSafeInteger(maxPropertiesRaw))
	) {
		throw new InferError(
			'A schema grammar requires `maxProperties` to be a non-negative integer.',
			{
				code: 'ARGUMENT',
				context: { maxProperties: maxPropertiesRaw },
			},
		)
	}
	const propertyNamesRaw = candidate['propertyNames']
	if (propertyNamesRaw !== undefined && !isRecord(propertyNamesRaw)) {
		throw new InferError('A schema grammar requires `propertyNames` to be an object.', {
			code: 'ARGUMENT',
		})
	}
	if (propertyNamesRaw !== undefined) {
		for (const key of Object.keys(propertyNamesRaw)) {
			if (key !== 'maxLength') {
				throw new InferError(
					`A schema grammar refuses unsupported \`propertyNames\` keyword ${JSON.stringify(key)}.`,
					{ code: 'ARGUMENT', context: { keyword: `propertyNames.${key}` } },
				)
			}
		}
	}
	const namesMaxRaw = propertyNamesRaw === undefined ? undefined : propertyNamesRaw['maxLength']
	if (
		namesMaxRaw !== undefined &&
		(!isNonNegativeInteger(namesMaxRaw) || !isSafeInteger(namesMaxRaw))
	) {
		throw new InferError(
			'A schema grammar requires `propertyNames.maxLength` to be a non-negative integer.',
			{ code: 'ARGUMENT', context: { maxLength: namesMaxRaw } },
		)
	}
	const minimumRaw = candidate['minimum']
	if (minimumRaw !== undefined && !isFiniteNumber(minimumRaw)) {
		throw new InferError('A schema grammar requires `minimum` to be a finite number.', {
			code: 'ARGUMENT',
			context: { minimum: minimumRaw },
		})
	}
	const maximumRaw = candidate['maximum']
	if (maximumRaw !== undefined && !isFiniteNumber(maximumRaw)) {
		throw new InferError('A schema grammar requires `maximum` to be a finite number.', {
			code: 'ARGUMENT',
			context: { maximum: maximumRaw },
		})
	}
	const exclusiveMinRaw = candidate['exclusiveMinimum']
	if (exclusiveMinRaw !== undefined && !isFiniteNumber(exclusiveMinRaw)) {
		throw new InferError('A schema grammar requires `exclusiveMinimum` to be a finite number.', {
			code: 'ARGUMENT',
			context: { exclusiveMinimum: exclusiveMinRaw },
		})
	}
	const exclusiveMaxRaw = candidate['exclusiveMaximum']
	if (exclusiveMaxRaw !== undefined && !isFiniteNumber(exclusiveMaxRaw)) {
		throw new InferError('A schema grammar requires `exclusiveMaximum` to be a finite number.', {
			code: 'ARGUMENT',
			context: { exclusiveMaximum: exclusiveMaxRaw },
		})
	}
	const minBound =
		minimumRaw !== undefined && exclusiveMinRaw !== undefined
			? exclusiveMinRaw >= minimumRaw
				? ([exclusiveMinRaw, true] as const)
				: ([minimumRaw, false] as const)
			: exclusiveMinRaw !== undefined
				? ([exclusiveMinRaw, true] as const)
				: minimumRaw !== undefined
					? ([minimumRaw, false] as const)
					: ([undefined, false] as const)
	const maxBound =
		maximumRaw !== undefined && exclusiveMaxRaw !== undefined
			? exclusiveMaxRaw <= maximumRaw
				? ([exclusiveMaxRaw, true] as const)
				: ([maximumRaw, false] as const)
			: exclusiveMaxRaw !== undefined
				? ([exclusiveMaxRaw, true] as const)
				: maximumRaw !== undefined
					? ([maximumRaw, false] as const)
					: ([undefined, false] as const)
	const compiled: { grammar: SchemaGrammar } = {
		grammar: Object.freeze({ root: 0, nodes: Object.freeze([Object.freeze({ form: 'any' })]) }),
	}
	const explicitUnion = candidate['anyOf'] ?? candidate['oneOf']
	const unionRaw =
		explicitUnion !== undefined
			? explicitUnion
			: declaredTypes.length > 1
				? declaredTypes.map((member) => ({ ...candidate, type: member }))
				: undefined
	if (unionRaw !== undefined) {
		if (!isArray(unionRaw)) {
			throw new InferError('A schema grammar requires `anyOf` and `oneOf` to be arrays.', {
				code: 'ARGUMENT',
			})
		}
		if (unionRaw.length === 0) {
			throw new InferError('The schema is unsatisfiable because `anyOf`/`oneOf` is empty.', {
				code: 'ARGUMENT',
				context: { unsatisfiable: true },
			})
		}
		const nodes: SchemaNode[] = []
		const branches: number[] = []
		for (const branch of unionRaw) {
			if (!isRecord(branch)) {
				throw new InferError('Each `anyOf`/`oneOf` branch must be a JSON Schema object.', {
					code: 'ARGUMENT',
				})
			}
			const branchCompiled = attempt(() => compileSchemaGrammar(branch))
			if (!branchCompiled.success) {
				if (
					isInferError(branchCompiled.error) &&
					branchCompiled.error.context?.['unsatisfiable'] === true
				) {
					continue
				}
				throw branchCompiled.error
			}
			const offset = nodes.length
			for (const entry of branchCompiled.value.nodes) {
				if (entry.form === 'array') {
					nodes.push(
						Object.freeze({
							...entry,
							element: entry.element + offset,
							...(entry.prefix === undefined
								? {}
								: { prefix: Object.freeze(entry.prefix.map((idx) => idx + offset)) }),
						}),
					)
				} else if (entry.form === 'object') {
					nodes.push(
						Object.freeze({
							...entry,
							properties: Object.freeze(
								entry.properties.map((prop) =>
									Object.freeze({ ...prop, node: prop.node + offset }),
								),
							),
							additional: entry.additional === false ? false : entry.additional + offset,
						}),
					)
				} else if (entry.form === 'union') {
					nodes.push(
						Object.freeze({
							...entry,
							branches: Object.freeze(entry.branches.map((item) => item + offset)),
						}),
					)
				} else {
					nodes.push(entry)
				}
			}
			branches.push(branchCompiled.value.root + offset)
		}
		if (branches.length === 0) {
			throw new InferError('The schema is unsatisfiable because no `anyOf`/`oneOf` branch holds.', {
				code: 'ARGUMENT',
				context: { unsatisfiable: true },
			})
		}
		if (branches.length === 1) {
			compiled.grammar = Object.freeze({
				root: branches[0] ?? 0,
				nodes: Object.freeze(nodes),
			})
		} else {
			const root = nodes.length
			nodes.push(Object.freeze({ form: 'union', branches: Object.freeze(branches) }))
			compiled.grammar = Object.freeze({ root, nodes: Object.freeze(nodes) })
		}
	} else {
		const hasConst = Object.hasOwn(candidate, 'const')
		const enumRaw = candidate['enum']
		if (enumRaw !== undefined && !isArray(enumRaw)) {
			throw new InferError('A schema grammar requires `enum` to be an array.', {
				code: 'ARGUMENT',
			})
		}
		if (hasConst || enumRaw !== undefined) {
			const rawValues: readonly unknown[] = hasConst ? [candidate['const']] : (enumRaw ?? [])
			const enumList = enumRaw === undefined ? undefined : enumRaw
			const encoded: string[] = []
			const seen = new Set<string>()
			for (const item of rawValues) {
				if (
					item === undefined ||
					(typeof item === 'number' && !Number.isFinite(item)) ||
					typeof item === 'function' ||
					typeof item === 'symbol' ||
					typeof item === 'bigint'
				) {
					continue
				}
				const jsonText = JSON.stringify(item)
				if (jsonText === undefined) continue
				if (hasConst && enumList !== undefined) {
					const canonical = canonicalStringify(item)
					if (
						canonical === undefined ||
						!enumList.some((allowed) => canonicalStringify(allowed) === canonical)
					) {
						continue
					}
				}
				const matchesType =
					declaredType === undefined ||
					(declaredType === 'null' && isNull(item)) ||
					(declaredType === 'boolean' && isBoolean(item)) ||
					(declaredType === 'string' && isString(item)) ||
					(declaredType === 'number' && isFiniteNumber(item)) ||
					(declaredType === 'integer' && isInteger(item)) ||
					(declaredType === 'array' && isArray(item)) ||
					(declaredType === 'object' && isRecord(item))
				if (!matchesType) continue
				if (isString(item)) {
					if (minLengthRaw !== undefined && item.length < minLengthRaw) continue
					if (maxLengthRaw !== undefined && item.length > maxLengthRaw) continue
				}
				if (isFiniteNumber(item)) {
					if (
						minBound[0] !== undefined &&
						(minBound[1] ? item <= minBound[0] : item < minBound[0])
					) {
						continue
					}
					if (
						maxBound[0] !== undefined &&
						(maxBound[1] ? item >= maxBound[0] : item > maxBound[0])
					) {
						continue
					}
				}
				if (isArray(item)) {
					if (minItemsRaw !== undefined && item.length < minItemsRaw) continue
					if (maxItemsRaw !== undefined && item.length > maxItemsRaw) continue
				}
				if (!seen.has(jsonText)) {
					seen.add(jsonText)
					encoded.push(jsonText)
				}
			}
			if (encoded.length === 0) {
				throw new InferError(
					'The schema is unsatisfiable because no `const`/`enum` value satisfies its constraints.',
					{ code: 'ARGUMENT', context: { unsatisfiable: true } },
				)
			}
			compiled.grammar =
				encoded.length === 1
					? Object.freeze({
							root: 0,
							nodes: Object.freeze([
								Object.freeze({
									form: 'literal',
									bytes: UTF8_ENCODER.encode(encoded[0] ?? 'null'),
								}),
							]),
						})
					: Object.freeze({
							root: 0,
							nodes: Object.freeze([
								Object.freeze({
									form: 'enum',
									values: Object.freeze(encoded.map((text) => UTF8_ENCODER.encode(text))),
								}),
							]),
						})
		} else {
			const inferredType =
				declaredType !== undefined
					? declaredType
					: candidate['properties'] !== undefined ||
						  candidate['required'] !== undefined ||
						  candidate['additionalProperties'] !== undefined ||
						  maxPropertiesRaw !== undefined ||
						  propertyNamesRaw !== undefined
						? 'object'
						: candidate['items'] !== undefined ||
							  candidate['prefixItems'] !== undefined ||
							  minItemsRaw !== undefined ||
							  maxItemsRaw !== undefined
							? 'array'
							: minLengthRaw !== undefined || maxLengthRaw !== undefined
								? 'string'
								: minBound[0] !== undefined || maxBound[0] !== undefined
									? 'number'
									: undefined
			if (inferredType === undefined) {
				// Keep the default frozen any grammar.
			} else if (inferredType === 'null') {
				compiled.grammar = Object.freeze({
					root: 0,
					nodes: Object.freeze([Object.freeze({ form: 'null' })]),
				})
			} else if (inferredType === 'boolean') {
				compiled.grammar = Object.freeze({
					root: 0,
					nodes: Object.freeze([Object.freeze({ form: 'boolean' })]),
				})
			} else if (inferredType === 'string') {
				compiled.grammar = Object.freeze({
					root: 0,
					nodes: Object.freeze([
						Object.freeze({
							form: 'string',
							min: minLengthRaw ?? 0,
							...(maxLengthRaw === undefined ? {} : { max: maxLengthRaw }),
						}),
					]),
				})
			} else if (inferredType === 'number' || inferredType === 'integer') {
				const integer = inferredType === 'integer'
				const min =
					integer && minBound[0] !== undefined
						? minBound[1]
							? Math.floor(minBound[0]) + 1
							: Math.ceil(minBound[0])
						: minBound[0]
				const max =
					integer && maxBound[0] !== undefined
						? maxBound[1]
							? Math.ceil(maxBound[0]) - 1
							: Math.floor(maxBound[0])
						: maxBound[0]
				const minOpen = integer ? false : minBound[1]
				const maxOpen = integer ? false : maxBound[1]
				if (
					min !== undefined &&
					max !== undefined &&
					(min > max || (min === max && (minOpen || maxOpen)))
				) {
					throw new InferError(
						`The schema is unsatisfiable because no ${inferredType} lies between ${min} and ${max}.`,
						{ code: 'ARGUMENT', context: { unsatisfiable: true, min, max } },
					)
				}
				compiled.grammar = Object.freeze({
					root: 0,
					nodes: Object.freeze([
						Object.freeze({
							form: 'number',
							integer,
							...(min === undefined ? {} : { min }),
							...(max === undefined ? {} : { max }),
							exclusive: Object.freeze({ min: minOpen, max: maxOpen }),
						}),
					]),
				})
			} else if (inferredType === 'array') {
				const min = minItemsRaw ?? 0
				const prefixItemsRaw = candidate['prefixItems']
				if (
					prefixItemsRaw !== undefined &&
					(!isArray(prefixItemsRaw) || prefixItemsRaw.length === 0)
				) {
					throw new InferError(
						'A schema grammar requires `prefixItems` to be a non-empty array of schema objects.',
						{ code: 'ARGUMENT' },
					)
				}
				const itemsRaw = candidate['items']
				if (itemsRaw !== undefined && !isBoolean(itemsRaw) && !isRecord(itemsRaw)) {
					throw new InferError(
						'A schema grammar requires `items` to be a boolean or a JSON Schema object.',
						{ code: 'ARGUMENT' },
					)
				}
				const nodes: SchemaNode[] = []
				const prefixRoots: number[] = []
				const arrayBounds: { max: number | undefined } = { max: maxItemsRaw }
				if (prefixItemsRaw !== undefined) {
					for (let index = 0; index < prefixItemsRaw.length; index += 1) {
						const slotSchema = prefixItemsRaw[index]
						if (!isRecord(slotSchema)) {
							throw new InferError(
								`A schema grammar requires \`prefixItems[${index}]\` to be a JSON Schema object.`,
								{ code: 'ARGUMENT', context: { index } },
							)
						}
						const compiledSlot = attempt(() => compileSchemaGrammar(slotSchema))
						if (!compiledSlot.success) {
							if (
								isInferError(compiledSlot.error) &&
								compiledSlot.error.context?.['unsatisfiable'] === true
							) {
								if (min > index) {
									throw new InferError(
										`The schema is unsatisfiable because \`minItems\` (${min}) requires \`prefixItems[${index}]\`, which is unsatisfiable.`,
										{ code: 'ARGUMENT', context: { unsatisfiable: true, minItems: min, index } },
									)
								}
								arrayBounds.max =
									arrayBounds.max === undefined ? index : Math.min(arrayBounds.max, index)
								break
							}
							throw compiledSlot.error
						}
						const offset = nodes.length
						for (const entry of compiledSlot.value.nodes) {
							if (entry.form === 'array') {
								nodes.push(
									Object.freeze({
										...entry,
										element: entry.element + offset,
										...(entry.prefix === undefined
											? {}
											: { prefix: Object.freeze(entry.prefix.map((idx) => idx + offset)) }),
									}),
								)
							} else if (entry.form === 'object') {
								nodes.push(
									Object.freeze({
										...entry,
										properties: Object.freeze(
											entry.properties.map((prop) =>
												Object.freeze({ ...prop, node: prop.node + offset }),
											),
										),
										additional: entry.additional === false ? false : entry.additional + offset,
									}),
								)
							} else if (entry.form === 'union') {
								nodes.push(
									Object.freeze({
										...entry,
										branches: Object.freeze(entry.branches.map((item) => item + offset)),
									}),
								)
							} else {
								nodes.push(entry)
							}
						}
						prefixRoots.push(compiledSlot.value.root + offset)
					}
				}
				const compiledItem =
					itemsRaw === undefined || itemsRaw === true
						? {
								success: true as const,
								value: Object.freeze({
									root: 0,
									nodes: Object.freeze([Object.freeze({ form: 'any' as const })]),
								}),
							}
						: itemsRaw === false
							? undefined
							: attempt(() => compileSchemaGrammar(itemsRaw))
				const itemUnsatisfiable =
					compiledItem !== undefined &&
					!compiledItem.success &&
					isInferError(compiledItem.error) &&
					compiledItem.error.context?.['unsatisfiable'] === true
				if (compiledItem !== undefined && !compiledItem.success && !itemUnsatisfiable) {
					throw compiledItem.error
				}
				const closedAfterPrefix = itemsRaw === false || itemUnsatisfiable
				if (closedAfterPrefix) {
					const cap = prefixRoots.length
					if (min > cap) {
						throw new InferError(
							'The schema is unsatisfiable because `minItems` exceeds the admitted prefix while `items` admits no trailing element.',
							{ code: 'ARGUMENT', context: { unsatisfiable: true, minItems: min } },
						)
					}
					arrayBounds.max = arrayBounds.max === undefined ? cap : Math.min(arrayBounds.max, cap)
				}
				const itemOffset = nodes.length
				if (compiledItem !== undefined && compiledItem.success) {
					for (const entry of compiledItem.value.nodes) {
						if (entry.form === 'array') {
							nodes.push(
								Object.freeze({
									...entry,
									element: entry.element + itemOffset,
									...(entry.prefix === undefined
										? {}
										: { prefix: Object.freeze(entry.prefix.map((idx) => idx + itemOffset)) }),
								}),
							)
						} else if (entry.form === 'object') {
							nodes.push(
								Object.freeze({
									...entry,
									properties: Object.freeze(
										entry.properties.map((prop) =>
											Object.freeze({ ...prop, node: prop.node + itemOffset }),
										),
									),
									additional: entry.additional === false ? false : entry.additional + itemOffset,
								}),
							)
						} else if (entry.form === 'union') {
							nodes.push(
								Object.freeze({
									...entry,
									branches: Object.freeze(entry.branches.map((item) => item + itemOffset)),
								}),
							)
						} else {
							nodes.push(entry)
						}
					}
				}
				const elementRoot =
					compiledItem !== undefined && compiledItem.success
						? compiledItem.value.root + itemOffset
						: nodes.push(Object.freeze({ form: 'any' })) - 1
				const root = nodes.length
				const elementNode = nodes[elementRoot]
				if (uniqueItemsRaw === true) {
					if (prefixRoots.length > 0) {
						throw new InferError(
							'A schema grammar refuses `uniqueItems: true` paired with `prefixItems`.',
							{ code: 'ARGUMENT' },
						)
					}
					if (arrayBounds.max === undefined) {
						throw new InferError(
							'A schema grammar requires finite `maxItems` for `uniqueItems: true`.',
							{ code: 'ARGUMENT' },
						)
					}
					if (elementNode?.form !== 'string' || elementNode.max === undefined) {
						throw new InferError(
							'A schema grammar supports `uniqueItems: true` only for string items with finite `maxLength`.',
							{ code: 'ARGUMENT' },
						)
					}
					if (elementNode.max === 0 && min > 1) {
						throw new InferError(
							'The schema is unsatisfiable because `uniqueItems: true` with `maxLength: 0` admits at most one string.',
							{ code: 'ARGUMENT', context: { unsatisfiable: true, minItems: min } },
						)
					}
				}
				nodes.push(
					Object.freeze({
						form: 'array',
						element: elementRoot,
						min,
						...(arrayBounds.max === undefined ? {} : { max: arrayBounds.max }),
						...(prefixRoots.length === 0 ? {} : { prefix: Object.freeze(prefixRoots) }),
						...(uniqueItemsRaw === true ? { unique: true } : {}),
					}),
				)
				compiled.grammar = Object.freeze({ root, nodes: Object.freeze(nodes) })
			} else {
				if (uniqueItemsRaw === true) {
					throw new InferError(
						'A schema grammar supports `uniqueItems: true` only on bounded string arrays.',
						{ code: 'ARGUMENT' },
					)
				}
				// Object schema
				const propertiesRaw = candidate['properties']
				if (propertiesRaw !== undefined && !isRecord(propertiesRaw)) {
					throw new InferError('A schema grammar requires `properties` to be an object.', {
						code: 'ARGUMENT',
					})
				}
				const requiredRaw = candidate['required']
				if (requiredRaw !== undefined && (!isArray(requiredRaw) || !requiredRaw.every(isString))) {
					throw new InferError('A schema grammar requires `required` to be an array of strings.', {
						code: 'ARGUMENT',
					})
				}
				const requiredList = Array.from(new Set(requiredRaw ?? [])).toSorted()
				const requiredSet = new Set(requiredList)
				if (maxPropertiesRaw !== undefined && requiredList.length > maxPropertiesRaw) {
					throw new InferError(
						`The schema is unsatisfiable because required keys (${requiredList.length}) exceed \`maxProperties\` (${maxPropertiesRaw}).`,
						{
							code: 'ARGUMENT',
							context: {
								unsatisfiable: true,
								maxProperties: maxPropertiesRaw,
								required: requiredList.length,
							},
						},
					)
				}
				if (namesMaxRaw !== undefined) {
					for (const name of requiredList) {
						if (Array.from(name).length > namesMaxRaw) {
							throw new InferError(
								`The schema is unsatisfiable because required key ${JSON.stringify(name)} exceeds \`propertyNames.maxLength\` (${namesMaxRaw}).`,
								{
									code: 'ARGUMENT',
									context: { unsatisfiable: true, property: name, maxLength: namesMaxRaw },
								},
							)
						}
					}
				}
				const additionalRaw = candidate['additionalProperties']
				if (additionalRaw !== undefined && !isBoolean(additionalRaw) && !isRecord(additionalRaw)) {
					throw new InferError(
						'A schema grammar requires `additionalProperties` to be a boolean or a schema object.',
						{ code: 'ARGUMENT' },
					)
				}
				const nodes: SchemaNode[] = []
				const properties: SchemaObjectProperty[] = []
				const declaredKeys = new Set<string>()
				const refused: string[] = []
				for (const [name, propSchema] of Object.entries(propertiesRaw ?? {})) {
					if (!isRecord(propSchema)) {
						throw new InferError(
							`A schema grammar requires property ${JSON.stringify(name)} to be a JSON Schema object.`,
							{ code: 'ARGUMENT', context: { property: name } },
						)
					}
					if (namesMaxRaw !== undefined && Array.from(name).length > namesMaxRaw) {
						refused.push(name)
						continue
					}
					const compiledProp = attempt(() => compileSchemaGrammar(propSchema))
					if (!compiledProp.success) {
						if (
							isInferError(compiledProp.error) &&
							compiledProp.error.context?.['unsatisfiable'] === true
						) {
							if (requiredSet.has(name)) {
								throw new InferError(
									`The schema is unsatisfiable because required property ${JSON.stringify(name)} is unsatisfiable.`,
									{ code: 'ARGUMENT', context: { unsatisfiable: true, property: name } },
								)
							}
							refused.push(name)
							continue
						}
						throw compiledProp.error
					}
					const offset = nodes.length
					for (const entry of compiledProp.value.nodes) {
						if (entry.form === 'array') {
							nodes.push(
								Object.freeze({
									...entry,
									element: entry.element + offset,
									...(entry.prefix === undefined
										? {}
										: { prefix: Object.freeze(entry.prefix.map((idx) => idx + offset)) }),
								}),
							)
						} else if (entry.form === 'object') {
							nodes.push(
								Object.freeze({
									...entry,
									properties: Object.freeze(
										entry.properties.map((prop) =>
											Object.freeze({ ...prop, node: prop.node + offset }),
										),
									),
									additional: entry.additional === false ? false : entry.additional + offset,
								}),
							)
						} else if (entry.form === 'union') {
							nodes.push(
								Object.freeze({
									...entry,
									branches: Object.freeze(entry.branches.map((item) => item + offset)),
								}),
							)
						} else {
							nodes.push(entry)
						}
					}
					declaredKeys.add(name)
					properties.push(
						Object.freeze({
							name,
							bytes: UTF8_ENCODER.encode(JSON.stringify(name)),
							node: compiledProp.value.root + offset,
							required: requiredSet.has(name),
						}),
					)
				}
				const additionalCompiled = isRecord(additionalRaw)
					? attempt(() => compileSchemaGrammar(additionalRaw))
					: undefined
				if (
					additionalCompiled !== undefined &&
					!additionalCompiled.success &&
					!(
						isInferError(additionalCompiled.error) &&
						additionalCompiled.error.context?.['unsatisfiable'] === true
					)
				) {
					throw additionalCompiled.error
				}
				const additionalClosed =
					additionalRaw === false ||
					(additionalCompiled !== undefined && !additionalCompiled.success)
				if (additionalClosed) {
					const absent = requiredList.filter((name) => !declaredKeys.has(name))
					if (absent.length > 0) {
						throw new InferError(
							`The schema is unsatisfiable because required keys ${absent.map((name) => JSON.stringify(name)).join(', ')} are absent from \`properties\` under \`additionalProperties: false\`.`,
							{ code: 'ARGUMENT', context: { unsatisfiable: true, required: absent } },
						)
					}
				} else if (maxPropertiesRaw !== undefined) {
					const absentOpen = requiredList.filter((name) => !declaredKeys.has(name))
					if (absentOpen.length > 0) {
						throw new InferError(
							`A schema grammar refuses required keys ${absentOpen.map((name) => JSON.stringify(name)).join(', ')} absent from \`properties\` with open \`additionalProperties\` and \`maxProperties\`.`,
							{
								code: 'ARGUMENT',
								context: { required: absentOpen, maxProperties: maxPropertiesRaw },
							},
						)
					}
				}
				const additionalOffset = nodes.length
				if (additionalCompiled !== undefined && additionalCompiled.success) {
					for (const entry of additionalCompiled.value.nodes) {
						if (entry.form === 'array') {
							nodes.push(
								Object.freeze({
									...entry,
									element: entry.element + additionalOffset,
									...(entry.prefix === undefined
										? {}
										: {
												prefix: Object.freeze(entry.prefix.map((idx) => idx + additionalOffset)),
											}),
								}),
							)
						} else if (entry.form === 'object') {
							nodes.push(
								Object.freeze({
									...entry,
									properties: Object.freeze(
										entry.properties.map((prop) =>
											Object.freeze({ ...prop, node: prop.node + additionalOffset }),
										),
									),
									additional:
										entry.additional === false ? false : entry.additional + additionalOffset,
								}),
							)
						} else if (entry.form === 'union') {
							nodes.push(
								Object.freeze({
									...entry,
									branches: Object.freeze(entry.branches.map((item) => item + additionalOffset)),
								}),
							)
						} else {
							nodes.push(entry)
						}
					}
				}
				const additionalNode: number | false = additionalClosed
					? false
					: additionalCompiled !== undefined && additionalCompiled.success
						? additionalCompiled.value.root + additionalOffset
						: nodes.push(Object.freeze({ form: 'any' })) - 1
				const root = nodes.length
				nodes.push(
					Object.freeze({
						form: 'object',
						properties: Object.freeze(properties),
						required: Object.freeze(requiredList),
						additional: additionalNode,
						...(refused.length === 0 || additionalNode === false
							? {}
							: { refused: Object.freeze(refused) }),
						...(maxPropertiesRaw === undefined ? {} : { max: maxPropertiesRaw }),
						...(namesMaxRaw === undefined ? {} : { names: Object.freeze({ max: namesMaxRaw }) }),
					}),
				)
				compiled.grammar = Object.freeze({ root, nodes: Object.freeze(nodes) })
			}
		}
	}
	if (cacheKey !== undefined) {
		if (cache.size >= SCHEMA_GRAMMAR_CACHE) {
			const oldest = cache.keys().next().value
			if (oldest !== undefined) cache.delete(oldest)
		}
		cache.set(cacheKey, compiled.grammar)
	}
	return compiled.grammar
}
