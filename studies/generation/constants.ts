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

/** Holds the fresh sealed set's authored user questions for the rendered-chat stratum, none among `STUDY_AGREEMENT_QUESTIONS`. */
export const STUDY_SEALED_QUESTIONS: readonly string[] = Object.freeze([
	'How do I make a cup of green tea?',
	'What is the tallest mountain in the world?',
	'Give me two ideas for a rainy afternoon.',
	'Explain what an echo is in simple words.',
	'What is a good way to remember names?',
	'How many days are there in a leap year?',
	'Write a short thank-you note to a neighbor.',
	'Why do leaves change color in autumn?',
	'What does a postal worker do?',
	'Suggest a quick lunch that needs no cooking.',
	'How do I clean a cast iron pan?',
	'What is the difference between a lake and a pond?',
	'Name three musical instruments with strings.',
	'How can I fall asleep faster?',
	'Describe the smell of fresh bread.',
	'What is the boiling point of water in Celsius?',
	'Tell me a fun fact about penguins.',
	'How do I plant a tomato seedling?',
	'Write a one-line slogan for a bicycle shop.',
	'What is the main job of a lighthouse?',
	'Translate "thank you" into French.',
	'How long should I steep black tea?',
	'What are the seasons of the year?',
	'Give me a tip for saving money each month.',
	'What is a rainbow made of?',
	'How do airplanes stay in the air?',
	'List two ways to reduce food waste.',
	'What is a good first book for a young reader?',
	'Describe a quiet evening at home.',
	'How do I fold a paper boat?',
])

/** Holds the fresh sealed set's authored non-ASCII prompts: multilingual text and symbols cut mid-sentence, none among `STUDY_AGREEMENT_UNICODE`. */
export const STUDY_SEALED_UNICODE: readonly string[] = Object.freeze([
	'Au petit matin, les pêcheurs du port de Concarneau déchargent leurs caisses de sardines pendant que les mouettes',
	'La bibliothèque municipale de Lyon propose chaque mercredi un atelier de lecture pour les enfants qui',
	'Pour préparer une ratatouille réussie, il faut d’abord faire revenir les aubergines dans un peu d’huile d’olive avant de',
	'Le château de Chambord, bâti à la demande de François Ier, compte plus de quatre cents pièces et un escalier à double',
	'Après la pluie, les vignerons de Bourgogne inspectent leurs parcelles afin de vérifier que le raisin',
	'Nous avons réservé une table près de la fenêtre, mais le serveur nous a expliqué qu’à cause d’un événement privé',
	'L’électricité du quartier a été coupée hier soir, et les habitants de l’immeuble se sont retrouvés dans l’escalier avec des',
	'Où est passée la clé de l’appartement ? Je l’avais pourtant laissée sur la commode, à côté du',
	'Quand l’été arrive en Provence, les champs de lavande se couvrent d’un tapis violet qui attire des',
	'Mes grands-parents habitaient un village niché au creux d’une vallée où l’hiver, la neige recouvrait toutes les',
	'Im Herbst färben sich die Blätter der Buchen im Schwarzwald rot und golden, und die Wanderer',
	'Die Straßenbahnlinie drei fährt wegen einer Baustelle nur noch bis zum Hauptbahnhof, sodass Pendler',
	'Meine Großmutter backt jeden Sonntag einen Apfelkuchen nach einem Rezept, das sie von ihrer Mutter',
	'Für die Prüfung im Frühjahr müssen die Studierenden mindestens zwölf Übungsaufgaben bearbeiten und außerdem',
	'Das Münchner Oktoberfest zieht jedes Jahr Millionen Besucher an, die in großen Festzelten Brezeln essen und',
	'Wegen der außergewöhnlichen Kälte haben die Stadtwerke angekündigt, dass die Heizungen in öffentlichen Gebäuden',
	'Könnten Sie mir bitte erklären, wie ich die Fahrkarte für die Fähre nach Helgoland möglichst günstig',
	'Der Bürgermeister eröffnete gestern die neue Brücke über die Elbe und betonte, dass sie nicht nur den Verkehr,',
	'Süßwasserfische wie Forellen und Äschen brauchen sauerstoffreiches Wasser, weshalb Naturschützer fordern, die',
	'En el mercado de la Boquería, los puestos de frutas ofrecen mangos, chirimoyas y fresas que los vecinos',
	'La profesora explicó que el examen de matemáticas incluiría problemas de álgebra, geometría y, por primera vez,',
	'Cuando llegamos a Oaxaca, lo primero que hicimos fue probar el mole negro que preparaba la señora Rosario en su',
	'¿Podrías decirme a qué hora sale el último autobús hacia Valencia? Mañana tengo que madrugar y no quisiera',
	'El río Guadalquivir atraviesa Sevilla y desemboca en el Atlántico, formando antes unas marismas donde cada invierno',
	'Mi hermano pequeño aprendió a montar en bicicleta este verano, aunque se cayó tantas veces que mamá le compró',
	'Según el pronóstico, mañana habrá fuertes lluvias en el norte del país y, en consecuencia, las autoridades han pedido a los',
	'El año pasado viajamos a Perú para recorrer el Camino Inca, una experiencia inolvidable que nos enseñó que la',
	'Los niños construyeron un castillo de arena tan grande que los turistas se detenían a fotografiarlo antes de que la',
	'A feira de domingo em Belém vende pastéis de nata ainda quentes, e as filas chegam até a esquina onde',
	'Depois de três horas de viagem, o comboio chegou finalmente a Coimbra, cidade universitária cujas ruelas estreitas',
	'O professor pediu que cada aluno escrevesse uma redação sobre a importância da preservação das nascentes e dos',
	'No Brasil, o café da manhã costuma incluir pão de queijo, frutas tropicais e, em algumas regiões, tapioca recheada com',
	'A previsão do tempo indica que, a partir de quinta-feira, o calor diminui e as noites ficarão mais',
	'Quando a avó contava histórias à beira da lareira, todos os netos ficavam em silêncio, porque ninguém queria perder o',
	'Ieri sera siamo andati in una trattoria di Trastevere dove il cameriere ci ha consigliato i carciofi alla giudia e, siccome era già tardi, un',
	'La città di Venezia è costruita su più di cento piccole isole collegate da ponti, e i vaporetti',
	'Per fare un buon ragù alla bolognese ci vogliono almeno tre ore di cottura lenta, con carne macinata, sedano, carota e',
	'Il treno regionale per Firenze parte dal binario quattro con dieci minuti di ritardo, perché un guasto alla linea elettrica ha reso più lenta la',
	'Domani mattina andremo al mercato di Porta Palazzo per comprare verdure fresche, formaggi di montagna e, se avremo più tempo, anche qualche',
	'Mia sorella studia medicina a Bologna e dice che gli esami più difficili sono anatomia e fisiologia, perché bisogna',
	'Wczoraj wieczorem wybraliśmy się nad Wisłę, gdzie rodziny z dziećmi grillowały kiełbaski i słuchały muzyki, a',
	'Zimą w Zakopanem śnieg pokrywa wszystkie szczyty Tatr, więc narciarze z całej Polski przyjeżdżają tu, żeby',
	'Nasza babcia piecze najlepsze pierogi z jagodami, które podaje ze słodką śmietaną i odrobiną cukru, a każdy',
	'Żeby dotrzeć na dworzec, trzeba przejść przez park, skręcić w lewo przy fontannie i dalej iść wzdłuż',
	'Łódź była niegdyś największym ośrodkiem przemysłu włókienniczego w kraju, a dziś w dawnych fabrykach działają muzea, galerie i',
	'Praha je město stověžaté, kde se po úzkých uličkách Malé Strany prochází turisté, zatímco místní spěchají do',
	'V neděli jsme se vypravili na hrad Karlštejn a průvodkyně nám vyprávěla, že císař Karel IV. tam uschoval',
	'Moje sestra se přestěhovala do Brna, protože tam našla práci v malé softwarové firmě, která se zabývá',
	'Budapest két részből áll, a hegyes Budából és a síkságon fekvő Pestből, amelyeket a Duna választ el, és a hidak',
	'A magyar konyha leghíresebb étele a gulyásleves, amelyet marhahúsból, burgonyából és paprikából főznek, és sok család',
	'Tegnap este hosszú sétát tettünk a Margit-szigeten, ahol a fák alatt padok sorakoznak, és egy öreg házaspár',
	'București este capitala României și cel mai mare oraș al țării, iar în centrul vechi se află multe cafenele unde',
	'Bunica mea pregătește sarmale în fiecare iarnă, învelind carnea tocată în foi de varză murată și gătindu-le încet, până când',
	'Dacă vrei să ajungi la gară înainte de plecarea trenului, ar fi bine să iei un taxi, pentru că autobuzul',
	'İstanbul’da vapurla Kadıköy’den Karaköy’e geçmek yaklaşık yirmi dakika sürer, ve yolcular simit yiyip martılara',
	'Dün akşam arkadaşlarımla birlikte eski mahalledeki küçük bir lokantaya gittik; mercimek çorbası ve ızgara köfte sipariş ettik, ama',
	'Kapadokya’nın peri bacaları binlerce yıl boyunca rüzgâr ve yağmurun aşındırdığı volkanik kayalardan oluşmuştur ve her sabah',
	'Öğretmenimiz yarın sınıfa getirmemiz gereken kitapların listesini tahtaya yazdı, fakat bazı öğrenciler',
	'Stockholms tunnelbana kallas ofta världens längsta konstgalleri eftersom många stationer är dekorerade med skulpturer och',
	'Min morfar plockade varje höst svamp i skogen bakom stugan och torkade den på ett snöre ovanför spisen, så att',
	'København er kendt for sine cykelstier, og om morgenen cykler tusindvis af mennesker over broerne mens solen',
	'Talvella Lapissa yö on pitkä ja pimeä, mutta revontulet värittävät taivaan vihreäksi ja turistit tulevat katsomaan',
	'In Amsterdam rijden de fietsers bijna altijd door, ook als het regent, en wie met de auto komt moet vaak lang zoeken naar één',
	'Wie in Utrecht wil wonen, moet er rekening mee houden dat de huurprijzen flink zijn gestegen, waardoor veel studenten uitwijken naar dorpen als Zeist en Vleuten, waar ze financiële',
	'Hà Nội nổi tiếng với những con phố cổ nhộn nhịp, nơi người dân bán hoa quả, bún chả và cà phê trứng cho du khách',
	'Mùa mưa ở miền Nam thường bắt đầu vào tháng Năm, khi những cơn mưa rào bất chợt làm ngập các con đường và',
	'Bà tôi nấu món canh chua cá lóc rất ngon, với me, dứa, cà chua và rau thơm, và cả nhà thường',
	'Chúng tôi đã đặt vé tàu từ Sài Gòn đi Nha Trang, nhưng vì trời bão nên chuyến đi bị hoãn và',
	'Санкт-Петербург был основан Петром Первым в тысяча семьсот третьем году на берегах реки Невы, и с тех пор',
	'Каждое утро я пью крепкий чай с лимоном и читаю новости, прежде чем отправиться на работу, потому что',
	'В нашем дворе растёт старая яблоня, под которой летом собираются соседи, чтобы поиграть в шахматы и',
	'Байкал — самое глубокое озеро на планете, в нём содержится около пятой части всей пресной воды, и',
	'Мой дедушка рассказывал, что в детстве он ходил в школу за пять километров пешком, а зимой, когда метели',
	'Чтобы приготовить настоящий борщ, нужно сварить мясной бульон, добавить свёклу, капусту, морковь и картофель, а затем',
	'Расписание поездов изменилось с первого числа, поэтому пассажирам рекомендуется заранее проверить время отправления и',
	'Московский метрополитен считается одним из красивейших в мире: на станциях «Маяковская» и «Киевская» можно увидеть',
	'Київ розташований на високих берегах Дніпра, і щороку навесні тут цвітуть каштани, які стали символом',
	'Моя бабуся в селі завжди пече пироги з вишнями, а коли ми приїжджаємо в гості, вона виходить до хвіртки і',
	'Карпатські гори славляться чистим повітрям та мальовничими полонинами, куди влітку піднімаються пастухи з вівцями, щоб',
	'У неділю ми поїхали до Львова, де ходили вузенькими вуличками, пили каву в старовинних кав’ярнях та',
	'София е столицата на България и се намира в подножието на планината Витоша, откъдето през зимата',
	'Баба ми приготвя най-вкусната баница със сирене, която се яде топла сутрин с кисело мляко, а всички роднини',
	'Београд лежи на ушћу Саве у Дунав, а у старој тврђави Калемегдан туристи могу да уживају у погледу на',
	'Ова књига говори о једном дечаку који је одрастао поред реке и који је целог живота сањао да једном',
	'Η Θεσσαλονίκη είναι μια πόλη με πλούσια ιστορία, και κάθε καλοκαίρι οι κάτοικοί της κατεβαίνουν στην παραλία για να',
	'Ο παππούς μου έφτιαχνε πάντα το καλύτερο ψωμί του χωριού, ζυμώνοντας το αλεύρι νωρίς το πρωί και περιμένοντας να',
	'Για να φτάσετε στην Ακρόπολη, ακολουθήστε τον πεζόδρομο της Διονυσίου Αρεοπαγίτου και μετά ανεβείτε τα σκαλιά που',
	'Τα νησιά των Κυκλάδων φημίζονται για τα λευκά σπίτια με τα γαλάζια παράθυρα, τους ανεμόμυλους και τα στενά σοκάκια όπου',
	'Οι φοιτητές του πανεπιστημίου οργάνωσαν μια εκδήλωση για το περιβάλλον, στην οποία κλήθηκαν ειδικοί να μιλήσουν για την',
	'Το ελληνικό καλοκαίρι έχει μεγάλες μέρες και ζεστές νύχτες, και οι άνθρωποι συχνά κάθονται στην πλατεία μέχρι αργά, πίνοντας',
	'京都の秋は紅葉がとても美しく、毎年多くの観光客が清水寺や嵐山を訪れて、',
	'私は毎朝六時に起きて、近くの公園を三十分ほど散歩してから、朝ごはんにご飯と味噌汁を',
	'新幹線は東京から大阪までおよそ二時間半で結んでおり、出張で利用する人が',
	'日本の夏祭りでは、浴衣を着た人々が屋台でたこ焼きやかき氷を楽しみ、夜になると花火が',
	'昨日の会議では、来年度の予算について長い時間議論しましたが、結局のところ結論は',
	'北海道の冬は雪が深く、札幌では毎年二月に雪まつりが開かれて、大きな雪像が街の中心に',
	'この本は、小さな町の図書館で働く女性が、ある日古い手紙を見つけたことをきっかけに、',
	'電車が遅れたため、約束の時間に間に合わないと友達に連絡しようとしたが、携帯電話の電池が',
	'ラーメンの味は地域によって大きく異なり、福岡では豚骨スープが、札幌では味噌が、',
	'上海是中国最大的城市之一，黄浦江两岸高楼林立，每到夜晚，外滩的灯光',
	'春节是中国最重要的传统节日，家家户户都会贴春联、放鞭炮，一家人围坐在一起吃年夜饭，',
	'我的奶奶住在一个安静的小村子里，每天早上她都会去菜园里摘新鲜的蔬菜，然后',
	'为了准备下个月的考试，同学们每天晚上都在图书馆复习功课，有的人甚至',
	'四川菜以麻辣著称，其中麻婆豆腐和回锅肉是最受欢迎的两道菜，许多外地游客来到成都就是为了',
	'近年来，随着互联网技术的快速发展，越来越多的人选择在网上购物，这不仅方便了生活，而且',
	'黄山以奇松、怪石、云海和温泉闻名于世，每年秋天都有大批摄影爱好者前来，等待',
	'昨天下午我和朋友去公园划船，湖面上微风轻拂，岸边的柳树随风摆动，我们一边聊天一边',
	'한국의 가을은 하늘이 높고 맑아서 산에 단풍이 곱게 물들고, 많은 사람들이 주말마다',
	'제주도는 화산 활동으로 만들어진 섬으로, 한라산과 성산일출봉 같은 아름다운 자연 경관이 있어서',
	'우리 할머니는 매년 겨울이 오기 전에 가족이 먹을 김치를 담그시는데, 배추를 소금에 절여서',
	'어제 저녁에는 친구들과 함께 홍대 근처의 작은 식당에 가서 불고기와 된장찌개를 먹으며',
	'서울의 지하철은 노선이 매우 다양하고 환승이 편리해서 처음 방문하는 관광객도 어렵지 않게',
	'내일 아침 아홉 시에 회의가 있으니 모두 자료를 미리 준비해 오시고, 특히 지난달 판매 실적을',
	'تقع مدينة دبي على ساحل الخليج العربي، وقد تحولت في العقود الأخيرة إلى مركز تجاري وسياحي يزوره الملايين من',
	'في كل صباح يذهب الأطفال إلى المدرسة مشياً على الأقدام، وفي الطريق يمرّون بالمخبز الذي تفوح منه رائحة الخبز',
	'اللغة العربية من أقدم اللغات الحية في العالم، ويتحدث بها أكثر من ثلاثمئة مليون شخص، وتُكتب من اليمين إلى',
	'سافرنا الصيف الماضي إلى مدينة مراكش، حيث تجولنا في الأسواق القديمة واشترينا التوابل والسجاد، ثم جلسنا في مقهى',
	'يحتفل المسلمون في أنحاء العالم بعيد الفطر بعد انتهاء شهر رمضان، فتجتمع العائلات على موائد الطعام وتتبادل',
	'أخبرني صديقي أنه سيبدأ العمل في شركة جديدة الأسبوع المقبل، وأنه متحمس جداً لأن الراتب أفضل وأن',
	'ירושלים היא עיר עתיקה שבה נפגשים שלוש דתות, ובכל יום מגיעים אליה אלפי מבקרים כדי לראות את הכותל ואת',
	'בכל יום שישי אנחנו מתכנסים אצל סבתא לארוחת ערב משפחתית, והיא מכינה חלה טרייה ומרק עוף שכולם',
	'החורף בישראל קצר וגשום יחסית, ובתקופה הזאת הנגב מתכסה בפרחי בר צבעוניים שמושכים אליהם מטיילים',
	'אתמול בערב הלכנו לים בתל אביב, ישבנו על החול והסתכלנו על השקיעה, ואחר כך הלכנו לאכול',
	'تهران پایتخت ایران است و در دامنه کوه‌های البرز قرار دارد، و هر سال در فصل بهار گردشگران زیادی برای دیدن',
	'مادربزرگ من هر شب قبل از خواب برای ما قصه‌های قدیمی تعریف می‌کرد، قصه‌هایی درباره شاهزاده‌ها و',
	'दिल्ली में हर साल सर्दियों के मौसम में कोहरा छा जाता है, और सुबह के समय लोग गर्म चाय पीते हुए',
	'मेरी माँ हर रविवार को घर पर स्वादिष्ट राजमा चावल बनाती हैं, जिसकी खुशबू पूरे मोहल्ले में',
	'भारत के दक्षिणी हिस्से में केरल नाम का एक राज्य है, जो अपने नारियल के पेड़ों और शांत नहरों के लिए',
	'আমাদের গ্রামের পাশে একটি ছোট নদী বয়ে গেছে, বর্ষাকালে যার জল দুই কূল ছাপিয়ে',
	'தமிழ்நாட்டின் தலைநகரம் சென்னை, இங்கு ஒவ்வொரு ஆண்டும் மார்கழி மாதத்தில் இசை விழா நடைபெறும், அதில்',
	'กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย มีตลาดน้ำและวัดเก่าแก่มากมาย และนักท่องเที่ยวมักจะ',
	'ทุกเช้าฉันจะตื่นแต่เช้าเพื่อไปตลาดซื้อผักสดและผลไม้ แล้วกลับมาทำอาหารให้ครอบครัวรับประทาน โดย',
	'Shopping list: 2 × tomates, 1 kg of pommes de terre, ½ litre de lait, and a bunch of crème',
	'Distance covered: 12,5 km in 1 h 40 min, i.e. ≈ 7,5 km/h, which is ≥ the average pace we',
	'Formula check: E = mc², a² + b² = c², and for every integer n ≥ 1 the sum 1 + 2 + … + n equals n(n + 1)/2, so',
	'Set theory: A ∪ B, A ∩ B, A ⊆ B, ∅ ⊂ A, and x ∈ A implies x ∈ B, while the complement of',
	'Weather this week: ☀️ Monday, ⛅ Tuesday, 🌧️ Wednesday, ❄️ Thursday, and a forecast of 🌈 for',
	'Team lunch poll: 🍕 8 votes, 🍣 5 votes, 🥗 3 votes, 🌮 6 votes, and the last few people haven’t',
	'Trip checklist ✈️: passport 🛂, tickets 🎫, charger 🔌, umbrella ☂️, and don’t forget the',
	'Currency table: 100 € ≈ 108 $, 100 £ ≈ 125 $, 1 000 ¥ ≈ 6,70 $, and the rate for the franc suisse (CHF) is',
	'Chemical notes: H₂O boils at 100 °C, CO₂ is a gas, NaCl dissolves in water, and the pH of vinegar is about',
	'Quotes from the speech: “We rise together,” she said, ‘not alone’, and «nous» became the word that',
	'Keyboard shortcuts: ⌘ + C copies, ⌘ + V pastes, ⌥ + ⇧ + K opens the symbol panel, and ⌃ + ⌘ + Space',
	'Greek letters in physics: α for angular acceleration, β for the speed ratio, γ for the Lorentz factor, Δ for a change, and Σ for',
	'Café menu: Crème brûlée 6,50 €, Tarte Tatin 5,80 €, Café noisette 2,20 €, Thé à la menthe 3,00 €, and our',
	'Temperature readings: −12 °C at night, +3 °C at noon, ±1 °C accuracy, and the wind chill made it feel like −20 °C until the',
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
