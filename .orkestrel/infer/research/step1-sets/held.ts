// Finds which prompts an earlier declaration under studies/ already holds, by a case-folded search of
// every JSON file's text there. A prompt of plain words reads the same inside a scenario's encoded
// body as outside it; a prompt with a quote, a backslash, or a line break is refused, because its
// encoded form would not match.
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'

// Names each prompt an earlier declaration holds, with the first file that holds it. `except` leaves
// out the files whose name starts with it, which are the files the caller itself writes.
export function findHeld(
	root: string,
	prompts: readonly string[],
	except?: string,
): ReadonlyArray<{ readonly prompt: string; readonly file: string }> {
	const studies = join(root, 'studies')
	const files = readdirSync(studies, { recursive: true, encoding: 'utf8' })
		.filter((path) => path.endsWith('.json'))
		.filter(
			(path) =>
				except === undefined || !path.split(/[\\/]/).some((part) => part.startsWith(except)),
		)
		.map((path) => ({ path, text: readFileSync(join(studies, path), 'utf8').toLowerCase() }))
	if (files.length === 0) throw new Error('No declaration under studies/ was read')
	return prompts.flatMap((prompt) => {
		if (/["\\\n\r\t]/.test(prompt)) throw new Error(`The search cannot read ${prompt}`)
		const found = files.find((file) => file.text.includes(prompt.toLowerCase()))
		return found === undefined ? [] : [{ prompt, file: found.path }]
	})
}
