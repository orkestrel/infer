import { captureError } from '@orkestrel/test'
import { isInferError, ThinkParser } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('ThinkParser', () => {
	it('switches channels strictly on special <think> and </think> pieces, keeping non-special tags in-channel', () => {
		const parser = new ThinkParser({ open: true })
		expect(parser.read('plan ', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: 'plan ' },
		])
		expect(parser.read('</think>', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: '</think>' },
		])
		expect(parser.read('</think>', { special: true })).toStrictEqual([])
		expect(parser.read('<think>', { special: false })).toStrictEqual([
			{ channel: 'content', text: '<think>' },
		])
		expect(parser.read('answer', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'answer' },
		])
		expect(parser.stop()).toStrictEqual([])
		expect(parser.result).toStrictEqual({
			thinking: 'plan </think>',
			content: '<think>answer',
			calls: [],
		})
	})

	it('reclassifies a long run of prior content on an implicit special </think>', () => {
		const parser = new ThinkParser()
		const pieces = 600_000
		for (let index = 0; index < pieces; index += 1) parser.read('a', { special: false })
		expect(parser.read('</think>', { special: true })).toStrictEqual([])
		expect(parser.result).toStrictEqual({
			thinking: 'a'.repeat(pieces),
			content: '',
			calls: [],
		})
	})

	it('opens reasoning on special <think> and reclassifies prior content on implicit special </think>', () => {
		const explicit = new ThinkParser()
		expect(explicit.read('<think>', { special: true })).toStrictEqual([])
		expect(explicit.read('reason', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: 'reason' },
		])
		expect(explicit.read('</think>', { special: true })).toStrictEqual([])
		expect(explicit.read('final', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'final' },
		])
		expect(explicit.result).toStrictEqual({ thinking: 'reason', content: 'final', calls: [] })

		const implicit = new ThinkParser({ open: false })
		expect(implicit.read('pre', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'pre' },
		])
		expect(implicit.read('</think>', { special: true })).toStrictEqual([])
		expect(implicit.read('after', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'after' },
		])
		expect(implicit.result).toStrictEqual({ thinking: 'pre', content: 'after', calls: [] })
	})

	it('refuses invalid options and read or stop after stop with ARGUMENT', () => {
		const bad = captureError(() => Reflect.construct(ThinkParser, [{ open: 'yes' }]))
		expect(isInferError(bad) && bad.code).toBe('ARGUMENT')
		const parser = new ThinkParser()
		parser.stop()
		const afterRead = captureError(() => parser.read('more', { special: false }))
		const afterStop = captureError(() => parser.stop())
		expect(isInferError(afterRead) && afterRead.code).toBe('ARGUMENT')
		expect(isInferError(afterStop) && afterStop.code).toBe('ARGUMENT')
	})
})
