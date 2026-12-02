// Holds the raw prompts of the comparison: the tiny files' ASCII texts, and the real file's prose, code,
// digits, accented text, and the fixed chat lines of `qwn-absorb.md` § 8. Holds the tokenizer texts that
// only the runner's own ids check.

const PASSAGE =
	'the river ran under the old stone bridge and on past the mill where three men stood in the rain; '

/** Holds the prompts each tiny file reads; one is longer than a chunk of 64 tokens, and one is one token. */
export const TINY_PROMPTS: readonly string[] = [
	'a',
	'the cat in the hat',
	'Zebra/quartz & 7 vexed wizards?',
	'{"id": 88, "ok": true}',
	'WHY NOT <STOP> here~',
	'Refund my order #4417, then call (555) 010-2299!',
	'x = [1, 2, 3]\nfor y in x:\n  print(y * 2)\n',
	PASSAGE.repeat(2),
]

/** Holds the prompts the real file reads. */
export const REAL_PROMPTS: readonly string[] = [
	'The lighthouse keeper climbed the last of the stairs, set down his lamp, and looked out over the water, where',
	'In the second year of the drought the town council met every week to decide',
	'function sumSquares(values) {\n\treturn values.reduce((total, value) => total +',
	'def read_rows(path):\n    """Reads a CSV file and returns its rows as dictionaries."""\n    with open(path) as',
	'3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36,',
	'El señor Muñoz llegó a la estación después del café, y la niña le preguntó si el tren de Málaga',
	'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nName three rivers in France.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	'<|im_start|>user\nWhat is 17 times 6?<|im_end|>\n<|im_start|>assistant\n<think>\n',
]

/** Holds texts whose splitting the pre-tokenizer's classes decide: combining marks, scripts, spaces, digits, contractions, and specials. */
export const TOKENIZER_TEXTS: readonly string[] = [
	'e\u0301te\u0301 cafe\u0301 na\u00efve',
	'\u0301 leading mark, 9\u0301, #\u0301x, \n\u0301y',
	'हिन्दी में नमस्ते, தமிழ் வணக்கம், ภาษาไทย ที่นี่',
	'한국어 문장입니다。日本語のテキスト、中文字符！',
	'مرحبا بالعالم שלום עולם',
	'Здравствуйте, мир — «кавычки»',
	'Ελληνικά ΚΕΊΜΕΝΟ ς',
	"I'm you're WE'LL they'Ve it'S can'T he'D don't 'tis rock'n'roll 'RE",
	'\u2019s curly \u2019ll, \u02bcm, \u0149',
	'1234567890 ١٢٣ ⅷ ² ½ ① 一二三 12,345.67e-8',
	'a  b   c    d\t\te\t \tf',
	'  leading and trailing  ',
	'line\r\nline\r\n\r\n  indented\n\n\n\tend\n',
	'trail \n \n  \r \n x',
	'\u00a0no\u00a0break\u3000ideographic\u2003em\u200bzero\u2028line\u2029para\u0085next',
	'!!!??? ... --- *** === <<<>>> ~~~ @@@ ###\n\n$$$ %%%\r\n&&& ',
	'😀 👩‍👩‍👧‍👦 🇫🇷 👍🏽 ❤️ 🏴‍☠️ a😀b',
	'\u0000nul \u0007bell \u001besc \u007fdel',
	'foo_bar fooBar __init__ a.b.c x->y a::b #include <stdio.h>',
	'https://example.com/a?b=1&c=%20d#e user@host.org',
	'if (a && !b || c != d) { return x ? y : z; } // done\n/* block */',
	'<|im_start|>user\n<tool_call>\n{"name": "f"}\n</tool_call><|im_end|><|endoftext|>',
	'<|im_start| >broken <|im_start <think>x</think> <|fim_prefix|><|vision_start|>',
	'\u{1d400}\u{1d41a} \u{20000}\u{2a6d6} \u{10330}\u{1f1e6}',
	'a\u0300\u0301\u0302b \u0915\u094d\u0937\u093f \u0e01\u0e33',
	'ﬁ ﬂ ǆ ℃ Å \u212b K \u212a ſ İ ı ß ẞ',
	'\ufeffbom \ufffd replacement \ue000 private \u0378 unassigned',
	'word\u00adsoft\u2060joiner\u200dzwj\u200c',
	'',
	' ',
	'\n',
	'\t',
	'  \n',
	'x\u2028\u2028y\u000bz\u000cw',
]
