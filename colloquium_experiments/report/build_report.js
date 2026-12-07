const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat,
  Footer, PageNumber, PageBreak, VerticalAlign,
} = require("docx");
const R = "/home/claude/colq";
const FONT = "Times New Roman";
const BODY = 24;              // 12 pt
const CW = 9921;              // A4 11906 − 2×(1.0 in ≈ 1134) … поля 2 см / 1.5 см
const t = (text, o = {}) => new TextRun({ text, font: FONT, size: BODY, ...o });
const runs = (arr) => arr.map((x) => (typeof x === "string" ? t(x) : x));
const p = (c, o = {}) => new Paragraph({ children: typeof c === "string" ? [t(c)] : runs(c),
  alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 567 }, spacing: { after: 30, line: 250 }, ...o });
const center = (c, o = {}) => p(c, { alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, ...o });
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(text, { bold: true, size: 26 })] });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [t(text, { bold: true })] });
const formula = (text) => center([t(text, { italics: true })], { spacing: { before: 40, after: 60 } });
const mono = (lines, size = 17) => lines.map((l) => new Paragraph({ spacing: { after: 0, line: 228 },
  shading: { fill: "F3F4F6", type: ShadingType.CLEAR, color: "auto" },
  children: [new TextRun({ text: l.length ? l : " ", font: "Courier New", size })] }));
const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, fs_ = 19, align = AlignmentType.CENTER) {
  const cell = (txt, w, bold, shade) => new TableCell({ borders, width: { size: w, type: WidthType.DXA },
    margins: { top: 30, bottom: 30, left: 70, right: 70 }, verticalAlign: VerticalAlign.CENTER,
    shading: shade ? { fill: "E7EEF9", type: ShadingType.CLEAR, color: "auto" } : undefined,
    children: String(txt).split("\n").map((ln) => new Paragraph({ alignment: shade ? AlignmentType.CENTER : align,
      spacing: { after: 0, line: 228 }, children: [t(ln, { size: fs_, bold })] })) });
  return new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, true)) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false, false)) }))] });
}
const caption = (text) => p([t(text, { italics: true, size: 22 })], { indent: { firstLine: 0 }, spacing: { before: 100, after: 50 }, keepNext: true });
let figNo = 0;
function figure(file, cap, width = 600) {
  figNo += 1;
  const buf = fs.readFileSync(path.join(R, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return [center([new ImageRun({ type: "png", data: buf, transformation: { width, height: Math.round(h * width / w) } })],
      { keepNext: true, spacing: { before: 60, after: 20 } }),
    center([t(`Рисунок ${figNo} – ${cap}`, { size: 22 })], { spacing: { after: 100 } })];
}
const L = (text) => p([t(text)], { alignment: AlignmentType.LEFT, indent: { left: 5400, firstLine: 0 }, spacing: { after: 0 } });
const title = [
  center("МІНІСТЕРСТВО ОСВІТИ І НАУКИ УКРАЇНИ", { spacing: { after: 0 } }),
  center("ПРИКАРПАТСЬКИЙ НАЦІОНАЛЬНИЙ УНІВЕРСИТЕТ ІМЕНІ ВАСИЛЯ СТЕФАНИКА", { spacing: { after: 0 } }),
  center("КАФЕДРА КОМП’ЮТЕРНИХ НАУК ТА ІНФОРМАЦІЙНИХ СИСТЕМ", { spacing: { after: 0 } }),
  ...Array(8).fill(0).map(() => center(" ")),
  center([t("ТЕХНІЧНИЙ ЗВІТ", { bold: true, size: 32 })], { spacing: { after: 120 } }),
  center("з письмового колоквіуму", { spacing: { after: 0 } }),
  center("з дисципліни «Інтелектуальні технології автоматизації»", { spacing: { after: 0 } }),
  center([t("«Інтегрований конвеєр інтелектуальної автоматизації: архітектура та експериментальні дослідження (ЛР1–ЛР7)»", { bold: true })], { spacing: { after: 0 } }),
  center("Варіант 10"),
  ...Array(7).fill(0).map(() => center(" ")),
  L("Виконав:"), L("студент групи ІСТ-41"), L("Могіш Іван Васильович"), center(" "),
  L("Перевірив:"), L("Штаєр Лідія Омелянівна"),
  ...Array(9).fill(0).map(() => center(" ")),
  center("Івано-Франківськ – 2026"),
  new Paragraph({ children: [new PageBreak()] }),
];
const stage1 = [
  center([t("Репозиторій з кодом: ", { bold: true }), t("https://github.com/IvanMohish/ita-lab8-agent"),
    t(" (папка "), t("colloquium_experiments", { font: "Courier New", size: 21 }), t(")")], { spacing: { after: 20 } }),
  center([t("Скрипти ЛР1–ЛР7: репозиторії bpmn-lab1-variant10, ita-lab3-scraping, ita-lab4-ocr, IvanMohish-ita-lab5-nlp, ita-lab6-llm, ita-lab7-rag", { size: 20 })], { spacing: { after: 80 } }),
  h1("Етап 1. Архітектурний синтез конвеєра (ЛР1–ЛР6)"),
  h2("1.1. Структурна блок-схема"),
  ...figure("fig/pipeline.png", "Інтегрований конвеєр ЛР1–ЛР6 з підписаними потоками даних і контуром Human-in-the-Loop (червоний)", 640),
  p("Контур HITL вмикається у двох місцях: коли середня впевненість OCR нижча за 0.4 (межа відмовостійкості з ЛР4) і коли LLM-відповідь не проходить контракт Pydantic або арифметичну перевірку (сума позицій ≠ TOTAL). Такий документ не потрапляє в Google Sheets автоматично: n8n надсилає картку в Telegram (виконання № 23 у ЛР6), оператор виправляє або підтверджує запис, і тільки тоді рядок записується. Збої API обробляє окремий Error Workflow (ЛР2, виконання 10–15)."),
  h2("1.2. Матриця архітектурних рішень"),
  caption("Таблиця 1 – Матриця архітектурних рішень"),
  table(["Етап та ваш варіант", "Теоретичний принцип / патерн", "Реалізація у вашому коді", "Наслідки заміни на наївний підхід"], [
    ["1. Оркестрація & API (ЛР1–2).\nВ. 10: BPMN «Отримання довідки з місця навчання»; n8n ETL «Моніторинг IP» (ip-api.com)",
     "Подієва оркестрація (workflow-as-code), шлюз за статусом відповіді, патерн Error Workflow / dead-letter",
     "Schedule Trigger (1 хв) → HTTP Request → IF «Відповідь успішна?» → Edit Fields → Google Sheets; гілка помилки Stop and Error → Error Workflow → Telegram (виконання 10–15)",
     "cron + скрипт без перевірки статусу: при збої API у таблицю пишуться порожні рядки або процес мовчки падає, немає журналу виконань і сповіщення"],
    ["2. SPA-скрапінг без API (ЛР3).\nВ. 10: Rozetka, холодильники → appliances.csv",
     "Auto-waiting (перевірка готовності елемента) + Network Interception: дані беруться з XHR-JSON, а не з DOM",
     "Playwright: route.abort для картинок/шрифтів; клік «Показати ще»; page.on(\"response\") перехоплює catalog/category і get-characteristic; 40 товарів, 4 поля",
     "requests + BeautifulSoup отримує порожній HTML-шаблон (контент рендерить JS); time.sleep дає «плаваючі» збої; CSS-селектори ламаються після редизайну"],
    ["3. OCR + класичний NLP (ЛР4–5).\nВ. 10: накладна «Нова Пошта», пікселізація N; фокус NER — PER; RegEx «кількість × ціна»",
     "CV-препроцесинг; CRAFT-детекція + CRNN (LSTM + CTC); фільтр за confidence; нормалізація тексту, стійкі класи символів у RegEx, BERT NER з агрегацією WordPiece",
     "EasyOCR ['uk','en'], conf > 0.3; межа N = 5 (conf 0.672 → 0.353); preprocess_ocr_text (латиниця → кирилиця, регістр); wikineural NER; стійкий RegEx 8/8",
     "OCR без порога пропускає «інформаційне сміття»; наївний RegEx знаходить 2/8 значень; BERT на тексті капсом втрачає PER (Upper-case bias)"],
    ["4. Детермінований JSON через LLM (ЛР6).\nВ. 10: ExtractedWaybill, Groq qwen/qwen3.8-27b",
     "Контракт схеми: T = 0.0 (greedy), response_format = json_object, Few-Shot + поле reasoning (CoT), валідація Pydantic, арифметична перевірка, маршрутизація HITL",
     "ExtractedWaybill (16 полів); validate(): сума позицій = TOTAL ± 0.05; n8n IF is_valid → Sheets (вик. 22) / Telegram (вик. 23); точність полів 71.4 % проти 17.9 % у BERT",
     "Промпт «витягни в JSON» при T = 1.0: 3/3 відповіді не JSON (markdown-обгортка), вигадані значення (місто «ТЕРНОПІЛЬ», номер «204»), невалідні дані йдуть у таблицю"],
  ], [1980, 2380, 2900, 2660], 17, AlignmentType.LEFT),
  h2("1.3. Обґрунтування захисних механізмів"),
  p("Auto-waiting і Network Interception (ЛР3) прибирають джерело недетермінізму на вході: скрапер чекає реальної готовності елемента і бере структурований JSON із мережевої відповіді, тому в конвеєр не потрапляють порожні або напівзавантажені сторінки. Попередня обробка OpenCV (ЛР4) нормалізує зображення до виду, на якому навчено CRNN, а поріг confidence відсікає блоки, які модель «вгадала», тому шум не множиться на етапах NER і LLM. Типізація Pydantic при T = 0.0 (ЛР6) перетворює ймовірнісну відповідь LLM на детермінований контракт: однаковий вхід дає однаковий JSON, а будь-яке порушення типу чи арифметики стає явною помилкою, яка маршрутизується в HITL і не записується мовчки. Разом ці три механізми розміщують контроль якості на кожній межі між етапами, тому помилка зупиняється там, де виникла."),
];
const study1 = [
  h1("Етап 2. Експериментальні дослідження"),
  h2("Дослідження 1 (ЛР4). Спотворення OpenCV, Confidence і метрики CER / WER"),
  caption("Таблиця 2 – Вплив розмиття GaussianBlur на EasyOCR (receipt_1_normal.jpg, 3024×4032, Colab)"),
  table(["Варіант", "Блоків", "Сер. Confidence", "Блоків > 0.30", "Блоків > 0.75", "Рядок «ВАГА…»: CER", "WER"], [
    ["before: оригінал (ЛР4)", "68", "45.22 / 68 = 0.665", "62", "26", "2/23 = 0.087", "1/4 = 0.25"],
    ["after: GaussianBlur k = 21", "56", "20.01 / 56 = 0.357", "24", "7", "5/23 = 0.217", "4/4 = 1.00"],
  ], [2400, 800, 1800, 1100, 1100, 1500, 1000], 19),
  ...figure("shots/s1.png", "Вивід study1_ocr_cer_wer.py у Colab: до/після, CER і WER рядка з підставленими числами", 330),
  p("Змінено один параметр OpenCV: перед OCR накладено розмиття Гаусса з ядром k = 21. Середня впевненість упала з 0.665 до 0.357 < 0.4, тобто нижче межі відмовостійкості. Підвищення порога фільтра з 0.30 до 0.75 залишає на оригіналі лише 26 із 68 блоків, а на розмитому фото 7 із 56: високий поріг відкидає і правильні блоки (рядок «ВАГА…» має conf 0.625), тому без контуру HITL він «з’їдає» дані."),
  p("Чому виникають Deletions і Substitutions. CRNN видає для кожного вертикального зрізу рядка розподіл імовірностей символів, а CTC-декодер склеює повтори й прибирає «порожній» символ blank. Розмиття згладжує межі штрихів, тому LSTM у зрізах літер Ф і Ч бачить ознаки, ближчі до blank: найкращий шлях CTC проходить через blank, і літера зникає (D). Подібні за формою гліфи плутаються: К → A, кирилична А → латинська A (S). Пробіл, який CTC вставив перед «)», дав вставку (I)."),
  formula("CER = (S + D + I) / N_симв = (2 + 2 + 1) / 23 = 0.217;     WER = (S + D + I) / N_слів = (3 + 0 + 1) / 4 = 1.00"),
  p("Ручний розрахунок для слова «ФАКТИЧНА» → «АКТИНА»: вирівнювання Ф/∅, А/А, К/К, Т/Т, И/И, Ч/∅, Н/Н, А/А дає S = 0, D = 2, I = 0, N = 8, отже CER = 2/8 = 0.25, а WER = 1/1 = 1.0. WER росте швидше, бо одиниця помилки — ціле слово: будь-яка зміна одного символу (навіть латинська A замість кириличної у «ВАГA:») робить слово повністю помилковим. При 4 словах у рядку 5 символьних помилок розподілилися на 3 слова й дали WER = 100 % при CER = 21.7 %."),
];
const study2 = [
  h2("Дослідження 2 (ЛР5). BERT на чистому та деградованому тексті: WordPiece, Self-Attention, ΔScore"),
  caption("Таблиця 3 – Сутність-фокус PER «Анастасія Вадимівна», модель Babelscape/wikineural-multilingual-ner"),
  table(["Текст (файл)", "Рядок після OCR", "WordPiece-розбиття", "Клас", "Score", "ΔScore", "Class Drift"], [
    ["clean\n(ocr_result_clean.txt)", "Анастасія Вадимівна", "Ана ##ста ##сія Вадим ##івна (5)", "PER", "0.797", "0", "ні"],
    ["N2\n(ocr_result_degraded_N2.txt)", "Анастасія Вадімівна", "Ана ##ста ##сія В ##ад ##імі ##вна (7)", "PER", "0.651", "−0.146", "ні"],
    ["N3\n(ocr_result_degraded_N3.txt)", "рядок втрачено OCR", "найближчий рядок «ЧНС Дставкм»: Ч ##Н ##С Д ##став ##к ##м", "—", "—", "—", "—"],
    ["degraded N5\n(ocr_result_degraded.txt)", "рядок втрачено OCR", "найближчий рядок «Тдправник»: Т ##д ##пра ##вник", "—", "—", "—", "—"],
  ], [2050, 1650, 2750, 650, 750, 950, 1100], 18),
  ...figure("shots/s2.png", "Вивід study2_bert_wordpiece.py: файли, ΔScore і WordPiece-розбиття з ##", 380),
  formula("ΔScore = score_noisy − score_clean = 0.651 − 0.797 = −0.146"),
  formula("Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k)·V"),
  p("WordPiece ділить слово на найдовші фрагменти зі словника; префікс ## означає продовження слова. Чисте «Вадимівна» розбивається на відомий корінь «Вадим» і закінчення «##івна». Одна OCR-заміна и → і («Вадімівна») руйнує корінь: замість 2 токенів виходить 4 рідкісні фрагменти «В ##ад ##імі ##вна», а речення росте з 5 до 7 сабтокенів. Модель тегує кожен сабтокен окремо (B-PER / I-PER), а агрегація simple усереднює їхні score (для рядка без контексту: (0.999 + 0.605 + 0.955 + 0.997 + 0.939) / 5 = 0.899)."),
  p("У Self-Attention кожен токен будує запит Q, ключ K і значення V; ваги softmax(Q·Kᵀ/√d_k) визначають, з яких сусідів токен бере інформацію. У повному тексті накладної рідкісні фрагменти «##ад», «##імі» мають слабший зв’язок із контекстом («Відправник», «Приватна особа»), тому score сутності впав на 0.146 при тому ж класі PER (Class Drift немає). На N3 і N5 OCR узагалі не розпізнав рядок із ПІБ: сутність втрачено (у PR вона дає 0), а найближчі рядки розпадаються на односимвольні токени «Ч ##Н ##С», що є ознакою шуму, а не слова. Class Drift — це зміна класу збереженої сутності (наприклад, PER → LOC); для фокусної сутності її не зафіксовано, деградація проявилася через ΔScore і повну втрату."),
];
const study3 = [
  h2("Дослідження 3 (ЛР6). Схема Pydantic ExtractedWaybill при T = 1.0 і T = 0.0"),
  caption("Таблиця 4 – 5 запусків на кожну температуру, той самий system prompt + few-shot, response_format = json_object"),
  table(["Модель, max_tokens", "T", "JSON + Pydantic OK", "Точність полів (min / сер. / max)", "Різних JSON", "Примітка"], [
    ["qwen/qwen3.8-27b (ЛР6), 1000", "1.0", "2 / 5", "75.0 / 75.0 / 75.0 %", "2", "3 відповіді — API 400 json_validate_failed"],
    ["qwen/qwen3.8-27b (ЛР6), 1000", "0.0", "1 / 5", "50.0 % (1 запуск)", "1", "4 × 400; успішний обрізано на 1000 токенах"],
    ["openai/gpt-oss-120b, 4000", "1.0", "5 / 5", "46.4 / 60.7 / 67.9 %", "5", "змінюються carrier_name, date, vat_rate"],
    ["openai/gpt-oss-120b, 4000", "0.0", "5 / 5", "32.1 / 55.0 / 60.7 %", "3", "3 запуски по 1184 ток. і 60.7 %; запуск 7 — 32.1 %"],
  ], [2300, 500, 1300, 2000, 1050, 2770], 18),
  ...figure("shots/s3.png", "Вивід study3_llm_temperature.py: qwen/qwen3.8-27b (зверху) і контроль на gpt-oss-120b (знизу)", 330),
  formula("p_i = exp(z_i / T) / Σ_j exp(z_j / T);   z = (4.0; 2.6; 1.9; 1.2) для «90», «200», «900», «null»"),
  formula("T = 1.0: p(90) = 0.699, p(200) = 0.172;   T = 0.5: p(90) = 0.926;   T = 0.1: p(90) = 1.000  →  T → 0: argmax (greedy)"),
  p("Температура ділить логіти z_i перед softmax. При T = 1 розподіл зберігає «хвіст»: у прикладі з ілюстративними логітами хибний токен «200» (оголошена цінність замість суми 90 грн) має 17.2 %, «900» — 8.6 %. Під час генерації JSON модель робить сотні таких виборів, тому ймовірність, що хоча б один токен буде хибним (зайва кома, лапка, markdown-обгортка або «схоже» число), швидко зростає. При T → 0 ділення на мале T робить різницю логітів величезною, і softmax вироджується в argmax: це greedy decoding, де кожен крок детермінований."),
  p("Результати на реальному API складніші за теорію. У qwen із лімітом 1000 вихідних токенів (обмеження безкоштовного тарифу) усі збої мають причину finish_reason = length: діагностичний прогін без response_format показав, що 6 / 6 відповідей обрізано на 1000-му токені (клітинка «Діагностика» у блокноті). Найімовірніше, відповідь із довгим полем reasoning не вміщується в ліміт, і Groq відхиляє недописаний JSON (помилка 400), тому порівняти температури на цій моделі коректно не можна. Значення T = 1.0 спотворює дані: запуск №1 вигадав ЄДРПОУ «31231653» і номер «347122600123», яких немає в тексті, а при T = 0.0 ці поля дорівнюють null, як вимагає промпт. Контроль на gpt-oss-120b без обрізання показав: при T = 1.0 усі 5 JSON різні (точність 46–68 %), при T = 0.0 на 5 запусків лише 3 різні JSON (три запуски дали по 1184 токени і 60.7 %). Повного детермінізму API не дає (запуск №7 — 32.1 %), тому захист у конвеєрі тримається на трьох рівнях одночасно: T = 0.0, json_object і валідація Pydantic з маршрутизацією в HITL."),
];
const concl = [
  h1("Висновки"),
  p("Контроль якості стоїть на кожній межі між етапами конвеєра, і експерименти підтвердили його необхідність реальними числами: розмиття k = 21 знизило Confidence з 0.665 до 0.357 (CER 0.087 → 0.217, WER 0.25 → 1.00); одна OCR-заміна и → і знизила score PER на 0.146, а на N3/N5 сутність втрачено; T = 1.0 дає 5 різних JSON із 5 і вигадані реквізити; L2 без cosine перетворює схожість на 2·cos − 1 (0.78 → 0.56), а чанки по 2000 символів обрізаються MiniLM до 128 токенів і втрачають відповідь із top-10."),
];
const study4 = [
  h2("Дослідження 4 (ЛР7). Варіант А — метрика L2; варіант Б — конфігурації C і D"),
  caption("Таблиця 5 – Варіант А: In-Domain запит, конфігурація B (800/150), 267 чанків"),
  table(["Ранг (стор.)", "cosine: distance", "cosine: 1 − d", "L2: distance = ‖q−d‖²", "L2: «схожість» 1 − d", "2·cos − 1"], [
    ["1 (39)", "0.2183", "0.7817", "0.4365", "0.5635", "0.5635"],
    ["2 (26, «талон №3»)", "0.2800", "0.7200", "0.5599", "0.4401", "0.4400"],
    ["3 (28)", "0.3111", "0.6889", "0.6222", "0.3778", "0.3778"],
    ["5 (58)", "0.3147", "0.6853", "0.6293", "0.3707", "0.3706"],
    ["Out-of-Domain, top-1", "0.5525", "+0.4475", "1.1049", "−0.1049", "−0.1050"],
  ], [2300, 1350, 1350, 1850, 1650, 1400], 19),
  formula("‖q − d‖² = ‖q‖² + ‖d‖² − 2·q·d = 1 + 1 − 2·cos = 2 − 2·0.7817 = 0.4365  (‖q‖ = ‖d‖ = 1.0000)"),
  ...figure("shots/s4A.png", "Вивід study4_rag_metric_chunks.py, варіант А: rag_engine.py (cosine) vs rag_engine_l2.py (L2) і перевірка формули", 330),
  p("Без collection_metadata={\"hnsw:space\": \"cosine\"} Chroma будує індекс HNSW з метрикою L2 (квадрат евклідової відстані), а код ЛР7 і далі рахує «схожість» як 1 − distance. Для нормалізованих векторів (normalize_embeddings=True) відстань L2 рівно вдвічі більша за косинусну: 0.4365 = 2·0.2183, тому «схожість» перетворюється на 2·cos − 1. Порядок документів не змінився (монотонне перетворення), і відповідь LLM залишилась правильною («не більше двох разів: викладачеві (талон №2), комісії (талон №3)», стор. 26). Але числа в контексті LLM впали з [0.78, 0.72, 0.69, 0.69, 0.69] до [0.56, 0.44, 0.38, 0.37, 0.37], а для Out-of-Domain запиту «схожість» стала від’ємною (−0.105). Будь-який поріг релевантності, підібраний під косинус (наприклад 0.5), тепер відкине 4 з 5 релевантних чанків, а пояснення «схожість 0.38» вводить в оману."),
  caption("Таблиця 6 – Варіант Б: стратегії фрагментації без дедуплікації / MMR (top-10, In-Domain)"),
  table(["Конфігурація", "N чанків", "RR, %", "Sim top-1 (стор.)", "Avg top-5", "Чанк «талон №3» у top-10", "Пари-дублікати ≥ 25 %", "Токенів у top-1 / 128"], [
    ["B 800/150 (еталон)", "267", "5.8", "0.782 (39)", "0.712", "ранг 2, sim 0.720", "(1,6) 0.29; (6,9) 0.31", "108"],
    ["C 800/400", "331", "41.7", "0.782 (39)", "0.714", "ранг 2, sim 0.711", "(1,6) 0.29; (6,8) 0.31", "108"],
    ["D 2000/200", "130", "3.1", "0.731 (33)", "0.698", "відсутній", "(1,2) 0.74", "280 → 54 % обрізано"],
  ], [1650, 900, 700, 1350, 950, 1650, 1550, 1150], 18),
  ...figure("shots/s4B.png", "Вивід варіанта Б: top-5 для B, C, D, підсумкова таблиця і ранг чанка з відповіддю в top-10", 330),
  p("Конфігурація C (перекриття 400 з 800) дала RR = 41.7 %: в індекс записано на 41.7 % більше тексту, ніж є в документі, і весь цей надлишок — копії сусідніх фрагментів; кількість чанків зросла з 267 до 331, а індекс на 24 % більший. Без дедуплікації чи MMR такі сусіди потрапляють у top-k разом, якщо релевантний абзац лежить на межі двох чанків: LLM отримує той самий текст двічі замість нової інформації. У нашому запиті релевантні абзаци лежать на різних сторінках, тому в top-10 C має ті самі часткові перекриття (29–31 %), що й B, а виграшу в схожості немає (0.782 = 0.782): надмірне перекриття коштує місця й часу без користі."),
  p("Конфігурація D знижує Top-1 з 0.782 до 0.731, а чанк із відповіддю (стор. 26) взагалі випадає з top-10. Причина — обмеження моделі: paraphrase-multilingual-MiniLM-L12-v2 читає лише перші 128 токенів, а top-1 чанк D має 280 токенів, тому 54 % його тексту не потрапляє в 384-вимірний вектор. Вектор (mean pooling) будується лише з цього префікса, тож абзац про «талон №3», що стоїть далі у великому чанку, для пошуку невидимий, а сам префікс охоплює кілька тем, які один 384-вимірний вектор усереднює. Крім того, у D сусідні чанки 1 і 2 перекриваються на 74 %."),
];
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1000, bottom: 1000, left: 1134, right: 851 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: [...title, ...stage1, ...study1, ...study2, ...study3, ...study4, ...concl],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(R, "report/out/Колоквіум_ІТА_Могіш_ІСТ-41.docx"), b); console.log("ok"); });
