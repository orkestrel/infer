import type { StudyAgreementStratumName, StudyConsumerConversation } from './types.js'

/** Holds the least margin, in nats, between Ollama's top-1 and top-2 log-probabilities that makes a position decisive. */
export const STUDY_AGREEMENT_MARGIN = 1

/** Holds the least share of a stratum's decisive positions where learn must agree with Ollama. */
export const STUDY_AGREEMENT_BAR = 0.995

/** Holds the least count of decisive positions a stratum must read before its bar is read. */
export const STUDY_AGREEMENT_FLOOR = 384

/** Holds how many alternatives Ollama reports at each position; mirrors `top_logprobs`. */
export const STUDY_AGREEMENT_ALTERNATIVES = 5

/** Names the agreement arms: learn on the base as the file holds it, and learn on the base with the planted fault. */
export const STUDY_AGREEMENT_ARMS: readonly string[] = Object.freeze(['learn', 'flipped'])

/** Names an agreement scenario's ordered goals: Ollama's continuation, then learn's forced read. */
export const STUDY_AGREEMENT_GOALS: readonly string[] = Object.freeze(['ollama', 'learn'])

/** Names the consumer arm: learn's provider driven by an agent with its default options. */
export const STUDY_CONSUMER_ARM = 'agent'

/** Names the driver bundle a generation declaration selects. */
export const STUDY_GENERATION_DRIVER = 'generation'

/** Names the agreement set's strata, in the order a set draws and lists them. */
export const STUDY_AGREEMENT_STRATA: readonly StudyAgreementStratumName[] = Object.freeze([
	'prose',
	'code',
	'digits',
	'unicode',
	'chat',
	'whitespace',
	'long',
])

/** Holds the non-ASCII stratum's authored prompts: multilingual text and symbols cut mid-sentence. */
export const STUDY_AGREEMENT_UNICODE: readonly string[] = Object.freeze([
	'Le marché de la place Saint-Michel ouvre à sept heures ; les étals de fromages et de pâtisseries',
	'Die Bäckerei an der Ecke verkauft frische Brötchen, Brezeln und süße Teilchen, bevor die Straßenbahn',
	'En la plaza mayor, los niños juegan al fútbol mientras sus abuelos conversan a la sombra del árbol más',
	'Москва — столица России, крупнейший по численности населения город страны, расположенный на реке',
	'Η Αθήνα είναι η πρωτεύουσα της Ελλάδας και μία από τις αρχαιότερες πόλεις του κόσμου, με ιστορία που',
	'東京は日本の首都であり、世界でも有数の大都市です。毎日多くの人々が電車で通勤し、',
	'北京是中华人民共和国的首都，也是全国的政治、文化中心。每年都有大量游客来这里参观',
	'서울은 대한민국의 수도이며, 한강을 중심으로 발전한 대도시입니다. 많은 사람들이 지하철을',
	'القاهرة هي عاصمة مصر وأكبر مدنها، وتقع على ضفاف نهر النيل حيث يعيش ملايين',
	'Tel Aviv ו-ירושלים הן שתי הערים הגדולות בישראל, וכל אחת מהן מושכת מבקרים רבים בכל',
	'नई दिल्ली भारत की राजधानी है और यहाँ कई ऐतिहासिक इमारतें और सुंदर बाग़',
	'Ταχύτητα v = Δx/Δt, επιτάχυνση a = Δv/Δt, και η δύναμη F = m·a ισχύει για κάθε σώμα με μάζα',
	'Prices this week: café 2,50 €, croissant 1,20 €, thé vert 3,10 €, and the naïve façade sale ends',
	'The recipe calls for 250 g of crème fraîche, 3 œufs, a pinch of piment d’Espelette, and a jalapeño',
	'Temperature log: −4 °C at dawn, 12 °C by noon, ±0.5 °C sensor drift, ≈ 7 °C average over the',
	'Math notes: ∀x ∈ ℝ, x² ≥ 0; ∑ᵢ aᵢ converges when ∫₀^∞ f(t) dt < ∞, and √2 ≈ 1.41421 while π',
	'Status board: ✅ build passed, ⚠️ two warnings, ❌ one flaky test, 🚀 deploy queued for',
	'Reactions so far: 😀 12, 🎉 7, 👍🏽 31, ❤️ 5, and the thread is still growing with',
	'Straße, Größe, Übung, Ärger, Öffnung, Fußgänger — German nouns keep their umlauts and the eszett when',
	'Lisboa é a capital de Portugal; as ruas íngremes de Alfama descem até ao rio Tejo, onde os',
	'Kraków leży nad Wisłą; na Rynku Głównym stoją Sukiennice, a hejnał gra się co godzinę z',
	'İstanbul, Boğaziçi’nin iki yakasında kurulmuş, Avrupa ile Asya’yı birleştiren tarihî bir şehirdir ve',
	'Việt Nam có nhiều món ăn nổi tiếng như phở, bánh mì và gỏi cuốn, được du khách',
	'Quotation styles differ: “double”, ‘single’, «guillemets», „German“, and 「Japanese」 brackets all mark',
])

/** Holds the rendered-chat stratum's authored user questions. */
export const STUDY_AGREEMENT_QUESTIONS: readonly string[] = Object.freeze([
	'What is the capital of France?',
	'Give me three tips for watering houseplants.',
	'How do I boil an egg so the yolk stays soft?',
	'Explain what a prime number is in one sentence.',
	'Write a short greeting for a new team member.',
	'What should I pack for a weekend hiking trip?',
	'How many minutes are there in a day?',
	'Suggest a name for a small bakery.',
	'Why is the sky blue?',
	'List two benefits of regular exercise.',
	'How do I convert Celsius to Fahrenheit?',
	'What is a good way to start learning to paint?',
	'Describe a calm morning routine.',
	'What does a librarian do?',
	'How can I keep my desk tidy?',
	'Translate "good night" into Spanish.',
	'What is the difference between weather and climate?',
	'Recommend a healthy breakfast.',
	'How do bees make honey?',
	'Write one sentence about the ocean.',
	'What are the primary colors?',
	'How do I write a polite email asking for a meeting?',
	'Name three fruits that are rich in vitamin C.',
	'What is photosynthesis?',
])

/** Holds the authored system messages the rendered-chat stratum and the consumer conversations open with. */
export const STUDY_AGREEMENT_SYSTEMS: readonly string[] = Object.freeze([
	'You are a concise assistant. Answer in one or two sentences.',
	'You are a friendly gardening helper.',
	'You are a patient teacher for young students.',
	'You answer like a careful librarian.',
	'You are a cheerful kitchen assistant.',
	'You are a travel planner who keeps answers short.',
])

/** Holds the consumer read's authored three-turn conversations, in five strata. */
export const STUDY_CONSUMER_CONVERSATIONS: readonly StudyConsumerConversation[] = Object.freeze([
	{
		stratum: 'system',
		system: 'You are a concise assistant. Answer in one or two sentences.',
		turns: ['What is a comet?', 'How fast do they travel?', 'Can I see one without a telescope?'],
	},
	{
		stratum: 'system',
		system: 'You are a friendly gardening helper.',
		turns: [
			'My basil is wilting. What should I do?',
			'How often should I water it?',
			'Does it need full sun?',
		],
	},
	{
		stratum: 'system',
		system: 'You are a patient teacher for young students.',
		turns: [
			'What is two plus three?',
			'And what is that number times four?',
			'Is the answer even or odd?',
		],
	},
	{
		stratum: 'system',
		system: 'You answer like a careful librarian.',
		turns: [
			'Where would I find books about birds?',
			'What is a call number?',
			'Can I borrow more than one book?',
		],
	},
	{
		stratum: 'system',
		system: 'You are a cheerful kitchen assistant.',
		turns: ['How do I make pancakes?', 'Can I use oat milk instead?', 'How do I keep them warm?'],
	},
	{
		stratum: 'plain',
		turns: [
			'Tell me a fun fact about octopuses.',
			'Why do they have three hearts?',
			'What do they eat?',
		],
	},
	{
		stratum: 'plain',
		turns: [
			'What is a good name for a goldfish?',
			'Give me another one.',
			'Which of the two do you like more?',
		],
	},
	{
		stratum: 'plain',
		turns: ['How do I tie a square knot?', 'What is it used for?', 'Is it safe for climbing?'],
	},
	{
		stratum: 'plain',
		turns: ['What time zone is London in?', 'Does it change in summer?', 'What about Tokyo?'],
	},
	{
		stratum: 'plain',
		turns: [
			'Recommend a board game for four people.',
			'How long does a game take?',
			'Is it good for children?',
		],
	},
	{
		stratum: 'followup',
		turns: ['My name is Priya and I like hiking.', 'What is my name?', 'What do I like to do?'],
	},
	{
		stratum: 'followup',
		turns: [
			'I have a red bicycle and a blue scooter.',
			'What color is my bicycle?',
			'Which one is blue?',
		],
	},
	{
		stratum: 'followup',
		turns: [
			'Remember the number 42.',
			'What number did I ask you to remember?',
			'Add eight to it.',
		],
	},
	{
		stratum: 'followup',
		turns: [
			'Write a haiku about rain.',
			'Now make it about snow.',
			'Which of the two do you prefer?',
		],
	},
	{
		stratum: 'followup',
		turns: [
			'Summarize the water cycle in one sentence.',
			'Make that shorter.',
			'Now explain it to a child.',
		],
	},
	{
		stratum: 'unicode',
		turns: [
			'Bonjour ! Comment ça va aujourd’hui ?',
			'Peux-tu me recommander un café à Paris ?',
			'Merci beaucoup !',
		],
	},
	{
		stratum: 'unicode',
		turns: ['¿Cuál es la capital de España?', '¿Qué puedo visitar allí?', '¿Hace calor en agosto?'],
	},
	{
		stratum: 'unicode',
		turns: [
			'What does “Fußgängerzone” mean in German?',
			'And “Straße”?',
			'How do I pronounce “ü”?',
		],
	},
	{
		stratum: 'unicode',
		turns: ['Convert 25 °C to °F, please.', 'And −10 °C?', 'Is 0 °C the freezing point of water?'],
	},
	{
		stratum: 'unicode',
		turns: [
			'I love 🍕 and 🍦. Which is healthier?',
			'What about 🥗?',
			'Give me a fun emoji for dessert.',
		],
	},
	{
		stratum: 'stop',
		stop: ['.'],
		turns: ['Describe the moon.', 'Describe the sun.', 'Describe the stars.'],
	},
	{
		stratum: 'stop',
		stop: ['\n'],
		turns: [
			'List three colors, one per line.',
			'List three animals, one per line.',
			'List three cities, one per line.',
		],
	},
	{
		stratum: 'stop',
		stop: [','],
		turns: ['Name some vegetables.', 'Name some musical instruments.', 'Name some sports.'],
	},
	{
		stratum: 'stop',
		stop: ['!'],
		turns: ['Cheer me on for my exam!', 'Now cheer for my friend!', 'One more cheer, please!'],
	},
])

/**
 * Holds the environment a dedicated daemon runs under so that it loads every model on the CPU alone.
 * @remarks Each key mirrors the GPU runtime variable of the same name: CUDA's and the Vulkan backend's.
 */
export const STUDY_GENERATION_DEVICES: Readonly<Record<string, string>> = Object.freeze({
	CUDA_VISIBLE_DEVICES: '-1',
	GGML_VK_VISIBLE_DEVICES: '-1',
})

/** Holds how long, in milliseconds, one request to a dedicated daemon may take, a GGUF file's upload included. */
export const STUDY_GENERATION_TIMEOUT = 600_000

/** Holds how long, in milliseconds, a stopped daemon's process tree may take to exit before its stop refuses. */
export const STUDY_GENERATION_TERMINATION = 30_000

/** Holds the template a dedicated store gives every model it creates: the raw prompt, unchanged; mirrors Ollama's `template` member. */
export const STUDY_GENERATION_TEMPLATE = '{{ .Prompt }}'

/**
 * Holds the Ollama options every generation request sends besides its `num_predict` and `num_ctx`: greedy
 * decoding with no penalty and a pinned seed.
 * @remarks Each key mirrors the Ollama `options` member of the same name.
 */
export const STUDY_GENERATION_OPTIONS: Readonly<Record<string, number>> = Object.freeze({
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 0,
	seed: 0,
})
