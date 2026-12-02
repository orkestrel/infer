// Finds which prompts an earlier declaration under studies/ already holds. Every JSON file there is
// parsed, every string in it is read, a string that parses as a JSON object or array is read inside
// too (a scenario's body is one), and a prompt is held where any such string contains it, ignoring
// case. `except` leaves out the files whose path names a part that starts with it, which are the
// files the caller itself writes.
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'

export function collectStrings(value: unknown): readonly string[] {
	if (isString(value)) {
		const parsed = /^\s*[[{]/.test(value) ? parseJSON(value) : undefined
		return parsed === undefined ? [value] : [value, ...collectStrings(parsed)]
	}
	if (isArray(value)) return value.flatMap(collectStrings)
	return isRecord(value) ? Object.values(value).flatMap(collectStrings) : []
}

export function findHeld(
	root: string,
	prompts: readonly string[],
	except: string,
): ReadonlyArray<{ readonly prompt: string; readonly file: string }> {
	const studies = join(root, 'studies')
	const files = readdirSync(studies, { recursive: true, encoding: 'utf8' })
		.filter((path) => path.endsWith('.json'))
		.filter((path) => !path.split(/[\\/]/).some((part) => part.startsWith(except)))
		.map((path) => ({
			path,
			strings: collectStrings(parseJSON(readFileSync(join(studies, path), 'utf8'))).map((text) =>
				text.toLowerCase(),
			),
		}))
	if (files.length === 0) throw new Error('No declaration under studies/ was read')
	const unread = files.filter((file) => file.strings.length === 0)
	if (unread.length > 0) throw new Error(`No string read in ${unread.map((file) => file.path)}`)
	return prompts.flatMap((prompt) => {
		const needle = prompt.toLowerCase()
		const found = files.find((file) => file.strings.some((text) => text.includes(needle)))
		return found === undefined ? [] : [{ prompt, file: found.path }]
	})
}
