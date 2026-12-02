import { isInferError, INFER_ERROR_BRAND, INFER_ERROR_CODES, InferError } from '@src/core'
import { createHostileValues } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

describe('InferError', () => {
	it('carries its message, code, context, and cause', () => {
		const cause = new Error('underlying')
		const error = new InferError('The file is not GGUF.', {
			code: 'FORMAT',
			context: { offset: 0 },
			cause,
		})
		expect(error).toBeInstanceOf(Error)
		expect(error.name).toBe('InferError')
		expect(error.message).toBe('The file is not GGUF.')
		expect(error.code).toBe('FORMAT')
		expect(error.context).toEqual({ offset: 0 })
		expect(error.cause).toBe(cause)
	})

	it('omits the context and the cause when none is supplied', () => {
		const error = new InferError('Destroyed.', { code: 'DESTROYED' })
		expect(error.context).toBeUndefined()
		expect(Object.hasOwn(error, 'cause')).toBe(false)
	})

	it('keeps an undefined cause that the options name', () => {
		const error = new InferError('Aborted.', { code: 'ABORT', cause: undefined })
		expect(Object.hasOwn(error, 'cause')).toBe(true)
		expect(error.cause).toBeUndefined()
	})

	it('holds the error itself under a non-enumerable, non-writable brand', () => {
		const error = new InferError('Destroyed.', { code: 'DESTROYED' })
		expect(Object.getOwnPropertyDescriptor(error, INFER_ERROR_BRAND)).toMatchObject({
			value: error,
			enumerable: false,
			writable: false,
		})
	})

	it('keys its brand to the package and the class', () => {
		expect(INFER_ERROR_BRAND).toBe(Symbol.for('@orkestrel/infer.InferError'))
	})

	it('lists every code once', () => {
		expect(new Set(INFER_ERROR_CODES).size).toBe(INFER_ERROR_CODES.length)
		expect(Object.isFrozen(INFER_ERROR_CODES)).toBe(true)
	})
})

describe('isInferError', () => {
	it.each(INFER_ERROR_CODES)('accepts an error carrying %s', (code) => {
		expect(isInferError(new InferError('Refused.', { code }))).toBe(true)
	})

	it('accepts a class instance as context', () => {
		const error = new InferError('Refused.', { code: 'SOURCE' })
		Object.defineProperty(error, 'context', { value: new Date(0) })
		expect(isInferError(error)).toBe(true)
	})

	it('accepts a callable object as context', () => {
		const error = new InferError('Refused.', { code: 'SOURCE' })
		const context = Object.assign(() => undefined, { offset: 0 })
		Object.defineProperty(error, 'context', { value: context })
		expect(isInferError(error)).toBe(true)
	})

	it('accepts an instance of a subclass', () => {
		const Special = class extends InferError {}
		expect(isInferError(new Special('Refused.', { code: 'THREAD' }))).toBe(true)
	})

	it('accepts an error that another copy of the package stamped', () => {
		const foreign = Object.assign(new RangeError('Refused.'), { code: 'SOURCE' })
		Object.defineProperty(foreign, INFER_ERROR_BRAND, { value: foreign })
		expect(foreign).not.toBeInstanceOf(InferError)
		expect(isInferError(foreign)).toBe(true)
	})

	it('refuses a plain error and a look-alike carrying the same code and no brand', () => {
		const lookalike = Object.assign(new RangeError('Refused.'), {
			code: 'FORMAT',
			name: 'InferError',
		})
		expect(isInferError(new Error('Refused.'))).toBe(false)
		expect(isInferError(lookalike)).toBe(false)
	})

	it('refuses a branded error whose prototype is the native error prototype', () => {
		const error = Object.assign(new Error('Refused.'), { code: 'FORMAT' })
		Object.defineProperty(error, INFER_ERROR_BRAND, { value: error })
		expect(isInferError(error)).toBe(false)
	})

	it('refuses a transparent proxy over a branded error', () => {
		const error = new InferError('Refused.', { code: 'FORMAT' })
		expect(isInferError(new Proxy(error, {}))).toBe(false)
	})

	it('refuses a plain object that only carries the brand', () => {
		const forged = { code: 'FORMAT', message: 'Refused.' }
		Object.defineProperty(forged, INFER_ERROR_BRAND, { value: forged })
		expect(isInferError(forged)).toBe(false)
	})

	it('refuses a branded error whose brand holds another value', () => {
		const error = new RangeError('Refused.')
		const other = new InferError('Other.', { code: 'FORMAT' })
		Object.defineProperty(error, INFER_ERROR_BRAND, { value: other })
		Object.defineProperty(error, 'code', { value: 'FORMAT' })
		expect(isInferError(error)).toBe(false)
	})

	it('refuses a branded error that carries an undeclared code or a scalar context', () => {
		const undeclared = new InferError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(undeclared, 'code', { value: 'QUESTION' })
		const scalar = new InferError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(scalar, 'context', { value: 'offset 0' })
		const empty = new InferError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(empty, 'context', { value: null })
		expect(isInferError(undeclared)).toBe(false)
		expect(isInferError(scalar)).toBe(false)
		expect(isInferError(empty)).toBe(false)
	})

	it('refuses an object that inherits a branded error instead of owning the brand', () => {
		const error = new InferError('Refused.', { code: 'FORMAT' })
		expect(isInferError(Object.create(error))).toBe(false)
	})

	it('stays total over hostile values', () => {
		const hostile = new Proxy(
			{},
			{
				get: () => {
					throw new Error('Hostile getter')
				},
				getPrototypeOf: () => {
					throw new Error('Hostile prototype')
				},
			},
		)
		for (const value of [...createHostileValues(), hostile, undefined, null, 'FORMAT', 42]) {
			expect(isInferError(value)).toBe(false)
		}
	})
})
