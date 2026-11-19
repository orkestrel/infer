import { isLearnError, LEARN_ERROR_BRAND, LEARN_ERROR_CODES, LearnError } from '@src/core'
import { createHostileValues } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

describe('LearnError', () => {
	it('carries its message, code, context, and cause', () => {
		const cause = new Error('underlying')
		const error = new LearnError('The file is not GGUF.', {
			code: 'FORMAT',
			context: { offset: 0 },
			cause,
		})
		expect(error).toBeInstanceOf(Error)
		expect(error.name).toBe('LearnError')
		expect(error.message).toBe('The file is not GGUF.')
		expect(error.code).toBe('FORMAT')
		expect(error.context).toEqual({ offset: 0 })
		expect(error.cause).toBe(cause)
	})

	it('omits the context and the cause when none is supplied', () => {
		const error = new LearnError('Destroyed.', { code: 'DESTROYED' })
		expect(error.context).toBeUndefined()
		expect(Object.hasOwn(error, 'cause')).toBe(false)
	})

	it('keeps an undefined cause that the options name', () => {
		const error = new LearnError('Aborted.', { code: 'ABORT', cause: undefined })
		expect(Object.hasOwn(error, 'cause')).toBe(true)
		expect(error.cause).toBeUndefined()
	})

	it('holds the error itself under a non-enumerable, non-writable brand', () => {
		const error = new LearnError('Destroyed.', { code: 'DESTROYED' })
		expect(Object.getOwnPropertyDescriptor(error, LEARN_ERROR_BRAND)).toMatchObject({
			value: error,
			enumerable: false,
			writable: false,
		})
	})

	it('keys its brand to the package and the class', () => {
		expect(LEARN_ERROR_BRAND).toBe(Symbol.for('@orkestrel/learn.LearnError'))
	})

	it('lists every code once', () => {
		expect(new Set(LEARN_ERROR_CODES).size).toBe(LEARN_ERROR_CODES.length)
		expect(Object.isFrozen(LEARN_ERROR_CODES)).toBe(true)
	})
})

describe('isLearnError', () => {
	it.each(LEARN_ERROR_CODES)('accepts an error carrying %s', (code) => {
		expect(isLearnError(new LearnError('Refused.', { code }))).toBe(true)
	})

	it('accepts a class instance as context', () => {
		const error = new LearnError('Refused.', { code: 'SOURCE' })
		Object.defineProperty(error, 'context', { value: new Date(0) })
		expect(isLearnError(error)).toBe(true)
	})

	it('accepts a callable object as context', () => {
		const error = new LearnError('Refused.', { code: 'SOURCE' })
		const context = Object.assign(() => undefined, { offset: 0 })
		Object.defineProperty(error, 'context', { value: context })
		expect(isLearnError(error)).toBe(true)
	})

	it('accepts an instance of a subclass', () => {
		const Special = class extends LearnError {}
		expect(isLearnError(new Special('Refused.', { code: 'THREAD' }))).toBe(true)
	})

	it('accepts an error that another copy of the package stamped', () => {
		const foreign = Object.assign(new RangeError('Refused.'), { code: 'SOURCE' })
		Object.defineProperty(foreign, LEARN_ERROR_BRAND, { value: foreign })
		expect(foreign).not.toBeInstanceOf(LearnError)
		expect(isLearnError(foreign)).toBe(true)
	})

	it('refuses a plain error and a look-alike carrying the same code and no brand', () => {
		const lookalike = Object.assign(new RangeError('Refused.'), {
			code: 'FORMAT',
			name: 'LearnError',
		})
		expect(isLearnError(new Error('Refused.'))).toBe(false)
		expect(isLearnError(lookalike)).toBe(false)
	})

	it('refuses a branded error whose prototype is the native error prototype', () => {
		const error = Object.assign(new Error('Refused.'), { code: 'FORMAT' })
		Object.defineProperty(error, LEARN_ERROR_BRAND, { value: error })
		expect(isLearnError(error)).toBe(false)
	})

	it('refuses a transparent proxy over a branded error', () => {
		const error = new LearnError('Refused.', { code: 'FORMAT' })
		expect(isLearnError(new Proxy(error, {}))).toBe(false)
	})

	it('refuses a plain object that only carries the brand', () => {
		const forged = { code: 'FORMAT', message: 'Refused.' }
		Object.defineProperty(forged, LEARN_ERROR_BRAND, { value: forged })
		expect(isLearnError(forged)).toBe(false)
	})

	it('refuses a branded error whose brand holds another value', () => {
		const error = new RangeError('Refused.')
		const other = new LearnError('Other.', { code: 'FORMAT' })
		Object.defineProperty(error, LEARN_ERROR_BRAND, { value: other })
		Object.defineProperty(error, 'code', { value: 'FORMAT' })
		expect(isLearnError(error)).toBe(false)
	})

	it('refuses a branded error that carries an undeclared code or a scalar context', () => {
		const undeclared = new LearnError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(undeclared, 'code', { value: 'QUESTION' })
		const scalar = new LearnError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(scalar, 'context', { value: 'offset 0' })
		const empty = new LearnError('Refused.', { code: 'FORMAT' })
		Object.defineProperty(empty, 'context', { value: null })
		expect(isLearnError(undeclared)).toBe(false)
		expect(isLearnError(scalar)).toBe(false)
		expect(isLearnError(empty)).toBe(false)
	})

	it('refuses an object that inherits a branded error instead of owning the brand', () => {
		const error = new LearnError('Refused.', { code: 'FORMAT' })
		expect(isLearnError(Object.create(error))).toBe(false)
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
			expect(isLearnError(value)).toBe(false)
		}
	})
})
