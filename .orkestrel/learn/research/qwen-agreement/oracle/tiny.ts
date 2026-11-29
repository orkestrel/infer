// Builds tiny `qwen35` files over learn's `buildGGUF`: every metadata key and tensor the 0.8B file
// carries, at small widths, with the layer pattern, the widths, the head counts, and the weights' seed
// as parameters. The weights are F32 and scaled so that the layers, not the token's own embedding,
// decide the logits, and the states stay finite.
// Run: node tmp/probes/qwn-oracle/tiny.ts   (writes tmp/probes/qwn-oracle/files/<name>.gguf)
import type { GGUFTensor, GGUFValue } from '../../../dist/src/core/index.js'
import { seededRandom } from '@orkestrel/contract'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { GGUF_ALIGNMENT, buildGGUF } from '../../../dist/src/core/index.js'

/** Holds one tiny file's parameters. `faint` scales every second value head's rows, so that the delta rule's output reaches the gated norm's epsilon. */
export interface TinyOptions {
	readonly name: string
	readonly seed: number
	readonly layers: readonly boolean[]
	readonly dimension: number
	readonly feed: number
	readonly queries: number
	readonly groups: number
	readonly head: number
	readonly rotary: number
	readonly sections: readonly number[]
	readonly state: number
	readonly keys: number
	readonly values: number
	readonly faint: number
	readonly inert: readonly number[]
}

/** Holds one tensor before its offset is fixed. */
export interface TinyTensor {
	readonly name: string
	readonly dimensions: readonly number[]
	readonly values: Float32Array<ArrayBuffer>
}

const SPECIALS: readonly string[] = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
const MERGES: readonly string[] = [
	't h',
	'th e',
	'Ġ t',
	'i n',
	'e r',
	'a n',
	'o n',
	'r e',
	'Ġ a',
	's t',
	'Ġ s',
	'e n',
	'o r',
	'Ġ w',
	'l l',
]
const LETTERS: readonly string[] = [
	...Array.from({ length: 94 }, (_, index) => String.fromCharCode(33 + index)),
	'Ġ',
	'Ċ',
]

/** Holds the tiny vocabulary: the printable ASCII characters, the space, the newline, the merges, and the specials. */
export const TINY_TOKENS: readonly string[] = [
	...LETTERS,
	...MERGES.map((merge) => merge.replace(' ', '')),
	...SPECIALS,
]

const BASE: Omit<TinyOptions, 'name' | 'seed' | 'layers'> = {
	dimension: 32,
	feed: 64,
	queries: 4,
	groups: 2,
	head: 16,
	rotary: 8,
	sections: [2, 1, 1, 0],
	state: 16,
	keys: 2,
	values: 2,
	faint: 0.003,
	inert: [],
}

/** Holds the one-kind files Ollama's runner stops on: it asserts on the input that only the absent kind's layers read. */
export const TINY_REFUSED: readonly TinyOptions[] = [
	{ ...BASE, name: 'delta-alone', seed: 22, layers: [true] },
	{ ...BASE, name: 'attention-alone', seed: 58, layers: [false] },
]

/** Holds the tiny files the comparison reads: each layer kind beside an inert layer of the other kind, the pattern of four, and fewer key heads than value heads. */
export const TINY_FILES: readonly TinyOptions[] = [
	{ ...BASE, name: 'delta', seed: 22, layers: [true, false], inert: [1] },
	{ ...BASE, name: 'attention', seed: 30, layers: [true, false], inert: [0] },
	{ ...BASE, name: 'pattern', seed: 13, layers: [true, true, true, false] },
	{ ...BASE, name: 'tiled', seed: 14, layers: [true, true, true, false], values: 4 },
]

/** Draws normal values of one deviation, by the Box-Muller transform over a seeded source. */
export function drawNormals(
	random: () => number,
	count: number,
	deviation: number,
): Float32Array<ArrayBuffer> {
	return Float32Array.from(
		{ length: count },
		() => deviation * Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()),
	)
}

/** Draws evenly spread values between two bounds. */
export function drawSpread(
	random: () => number,
	count: number,
	low: number,
	high: number,
): Float32Array<ArrayBuffer> {
	return Float32Array.from({ length: count }, () => low + (high - low) * random())
}

/** Builds one gated delta layer's mixer tensors. */
export function buildDeltaTensors(
	options: TinyOptions,
	prefix: string,
	random: () => number,
): readonly TinyTensor[] {
	const { dimension, state, keys, values, faint } = options
	const inner = values * state
	const channels = 2 * keys * state + inner
	const mixed = drawNormals(random, dimension * channels, 0.18).map((value, index) => {
		const head = Math.floor((Math.floor(index / dimension) - 2 * keys * state) / state)
		return head >= 0 && head % 2 === 0 ? value * faint : value
	})
	return [
		{ name: `${prefix}attn_qkv.weight`, dimensions: [dimension, channels], values: mixed },
		{
			name: `${prefix}attn_gate.weight`,
			dimensions: [dimension, inner],
			values: drawNormals(random, dimension * inner, 0.18),
		},
		{
			name: `${prefix}ssm_beta.weight`,
			dimensions: [dimension, values],
			values: drawNormals(random, dimension * values, 0.25),
		},
		{
			name: `${prefix}ssm_alpha.weight`,
			dimensions: [dimension, values],
			values: drawNormals(random, dimension * values, 0.18),
		},
		{
			name: `${prefix}ssm_dt.bias`,
			dimensions: [values],
			values: drawSpread(random, values, -3, 0),
		},
		{ name: `${prefix}ssm_a`, dimensions: [values], values: drawSpread(random, values, -2, -0.05) },
		{
			name: `${prefix}ssm_conv1d.weight`,
			dimensions: [4, channels],
			values: drawNormals(random, 4 * channels, 0.5),
		},
		{
			name: `${prefix}ssm_norm.weight`,
			dimensions: [state],
			values: drawSpread(random, state, 0.5, 1.5),
		},
		{
			name: `${prefix}ssm_out.weight`,
			dimensions: [inner, dimension],
			values: drawNormals(random, inner * dimension, 1),
		},
	]
}

/** Builds one gated full-attention layer's mixer tensors. */
export function buildAttentionTensors(
	options: TinyOptions,
	prefix: string,
	random: () => number,
): readonly TinyTensor[] {
	const { dimension, queries, groups, head } = options
	return [
		{
			name: `${prefix}attn_q.weight`,
			dimensions: [dimension, 2 * queries * head],
			values: drawNormals(random, dimension * 2 * queries * head, 0.18),
		},
		{
			name: `${prefix}attn_k.weight`,
			dimensions: [dimension, groups * head],
			values: drawNormals(random, dimension * groups * head, 0.18),
		},
		{
			name: `${prefix}attn_v.weight`,
			dimensions: [dimension, groups * head],
			values: drawNormals(random, dimension * groups * head, 0.18),
		},
		{
			name: `${prefix}attn_q_norm.weight`,
			dimensions: [head],
			values: drawSpread(random, head, 0.6, 1.8),
		},
		{
			name: `${prefix}attn_k_norm.weight`,
			dimensions: [head],
			values: drawSpread(random, head, 0.6, 1.8),
		},
		{
			name: `${prefix}attn_output.weight`,
			dimensions: [queries * head, dimension],
			values: drawNormals(random, queries * head * dimension, 1.5),
		},
	]
}

/** Builds one layer's tensors: its mixer, its norms, and its feed-forward block. */
export function buildLayerTensors(
	options: TinyOptions,
	index: number,
	recurrent: boolean,
	random: () => number,
): readonly TinyTensor[] {
	const { dimension, feed } = options
	const prefix = `blk.${index}.`
	const outputs = ['ssm_out.weight', 'attn_output.weight', 'ffn_down.weight'].map(
		(name) => `${prefix}${name}`,
	)
	const tensors: readonly TinyTensor[] = [
		...(recurrent
			? buildDeltaTensors(options, prefix, random)
			: buildAttentionTensors(options, prefix, random)),
		{
			name: `${prefix}attn_norm.weight`,
			dimensions: [dimension],
			values: drawSpread(random, dimension, 0.7, 1.3),
		},
		{
			name: `${prefix}post_attention_norm.weight`,
			dimensions: [dimension],
			values: drawSpread(random, dimension, 0.7, 1.3),
		},
		{
			name: `${prefix}ffn_gate.weight`,
			dimensions: [dimension, feed],
			values: drawNormals(random, dimension * feed, 0.18),
		},
		{
			name: `${prefix}ffn_up.weight`,
			dimensions: [dimension, feed],
			values: drawNormals(random, dimension * feed, 0.18),
		},
		{
			name: `${prefix}ffn_down.weight`,
			dimensions: [feed, dimension],
			values: drawNormals(random, feed * dimension, 0.4),
		},
	]
	return options.inert.includes(index)
		? tensors.map((tensor) =>
				outputs.includes(tensor.name) ? { ...tensor, values: tensor.values.map(() => 0) } : tensor,
			)
		: tensors
}

/** Encodes one unsigned integer for the metadata. */
export function whole(value: number): GGUFValue {
	return { encoding: 'uint32', value }
}

/** Encodes one single-precision number for the metadata. */
export function single(value: number): GGUFValue {
	return { encoding: 'float32', value }
}

/** Encodes one string for the metadata. */
export function text(value: string): GGUFValue {
	return { encoding: 'string', value }
}

/** Builds the metadata the 0.8B file carries, at the tiny widths; the specials' ids follow the vocabulary. */
export function buildTinyMetadata(options: TinyOptions): ReadonlyMap<string, GGUFValue> {
	return new Map<string, GGUFValue>([
		['general.architecture', text('qwen35')],
		['general.type', text('model')],
		['general.name', text(`tiny ${options.name}`)],
		['qwen35.block_count', whole(options.layers.length)],
		['qwen35.context_length', whole(4096)],
		['qwen35.embedding_length', whole(options.dimension)],
		['qwen35.feed_forward_length', whole(options.feed)],
		['qwen35.attention.head_count', whole(options.queries)],
		['qwen35.attention.head_count_kv', whole(options.groups)],
		[
			'qwen35.rope.dimension_sections',
			{ encoding: 'array', element: 'int32', value: options.sections },
		],
		['qwen35.rope.freq_base', single(10_000_000)],
		['qwen35.attention.layer_norm_rms_epsilon', single(Math.fround(1e-6))],
		['qwen35.attention.key_length', whole(options.head)],
		['qwen35.attention.value_length', whole(options.head)],
		['qwen35.ssm.conv_kernel', whole(4)],
		['qwen35.ssm.state_size', whole(options.state)],
		['qwen35.ssm.group_count', whole(options.keys)],
		['qwen35.ssm.time_step_rank', whole(options.values)],
		['qwen35.ssm.inner_size', whole(options.values * options.state)],
		[
			'qwen35.attention.recurrent_layers',
			{ encoding: 'array', element: 'bool', value: options.layers },
		],
		['qwen35.full_attention_interval', whole(4)],
		['qwen35.rope.dimension_count', whole(options.rotary)],
		['tokenizer.ggml.model', text('gpt2')],
		['tokenizer.ggml.pre', text('qwen35')],
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: TINY_TOKENS }],
		[
			'tokenizer.ggml.token_type',
			{
				encoding: 'array',
				element: 'int32',
				value: TINY_TOKENS.map((token) => (SPECIALS.includes(token) ? 3 : 1)),
			},
		],
		['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: MERGES }],
		['tokenizer.ggml.eos_token_id', whole(TINY_TOKENS.indexOf('<|im_end|>'))],
		['tokenizer.ggml.padding_token_id', whole(TINY_TOKENS.indexOf('<|endoftext|>'))],
		['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: false }],
		['general.quantization_version', whole(2)],
		['general.file_type', whole(0)],
	])
}

/** Builds one tiny file's bytes. The specials' embeddings are small, so that no special token leads. */
export function buildTiny(options: TinyOptions): Uint8Array<ArrayBuffer> {
	const { dimension } = options
	const random = seededRandom(options.seed)
	const embedding = drawNormals(random, dimension * TINY_TOKENS.length, 1).map((value, index) =>
		SPECIALS.includes(TINY_TOKENS[Math.floor(index / dimension)] ?? '') ? value / 100 : value,
	)
	const tensors: readonly TinyTensor[] = [
		{
			name: 'token_embd.weight',
			dimensions: [dimension, TINY_TOKENS.length],
			values: embedding,
		},
		{
			name: 'output_norm.weight',
			dimensions: [dimension],
			values: drawSpread(random, dimension, 0.7, 1.3),
		},
		...options.layers.flatMap((recurrent, index) =>
			buildLayerTensors(options, index, recurrent, random),
		),
	]
	const sizes = tensors.map(
		(tensor) => Math.ceil(tensor.values.byteLength / GGUF_ALIGNMENT) * GGUF_ALIGNMENT,
	)
	const offsets = sizes.map((_, index) =>
		sizes.slice(0, index).reduce((sum, size) => sum + size, 0),
	)
	const data = new Uint8Array(sizes.reduce((sum, size) => sum + size, 0))
	for (const [index, tensor] of tensors.entries()) {
		data.set(new Uint8Array(tensor.values.buffer), offsets[index] ?? 0)
	}
	const records = tensors.map<GGUFTensor>((tensor, index) => ({
		name: tensor.name,
		dimensions: tensor.dimensions,
		format: 'F32',
		offset: offsets[index] ?? 0,
	}))
	return buildGGUF(buildTinyMetadata(options), records, data)
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
	const folder = join('tmp', 'probes', 'qwn-oracle', 'files')
	await mkdir(folder, { recursive: true })
	for (const options of TINY_FILES) {
		const bytes = buildTiny(options)
		await writeFile(join(folder, `${options.name}.gguf`), bytes)
		console.log(JSON.stringify({ name: options.name, bytes: bytes.length }))
	}
}
