// Reads whether Node's file-backed Blob reports a file's size, for the `q4_K_M` file (under
// 4 GiB, the control that must read equal) and the reference (past 4 GiB). Reads no file data.
// Run from learn's root:
//   node tmp/probes/s1-decode-ref/blob.ts
import { openAsBlob } from 'node:fs'
import { stat } from 'node:fs/promises'
import { resolve } from 'node:path'

const FILES = [
	resolve('tmp', 'ref', 'qwen35-4b', 'model.gguf'),
	resolve('tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf'),
]

for (const file of FILES) {
	const { size } = await stat(file)
	const blob = await openAsBlob(file)
	console.log(
		JSON.stringify({
			node: process.version,
			file,
			size,
			blob: blob.size,
			wrapped: size % 2 ** 32,
			equal: blob.size === size,
		}),
	)
}
