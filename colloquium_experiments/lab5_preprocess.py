import re
LAT2CYR = str.maketrans("ABCEHIKMOPTXaceiopxyb", "АВСЕНІКМОРТХасеіорхуь")
CYR = re.compile(r'[А-ЩЬЮЯЄІЇҐа-щьюяєіїґ]')

def _sub(s, idx, pattern, repl):
    """re.sub, що паралельно перебудовує карту «символ → індекс в оригіналі»."""
    out_s, out_i, pos = [], [], 0
    for m in re.finditer(pattern, s):
        out_s.append(s[pos:m.start()]); out_i += idx[pos:m.start()]
        r = repl(m) if callable(repl) else m.expand(repl)
        span = idx[m.start():m.end()] or [idx[m.start() - 1] if m.start() else 0]
        out_i += span if len(r) == len(span) else [span[0]] * len(r)
        out_s.append(r); pos = m.end()
    out_s.append(s[pos:]); out_i += idx[pos:]
    return "".join(out_s), out_i

def _fix_lookalikes(m):
    w = m.group(0)
    if not CYR.search(w):                 # чисто латинські слова (WRATHA, IluVapushta) не чіпаємо
        return w
    t = w.translate(LAT2CYR)
    return t.upper() if len(t) >= 3 and t[:-1].isupper() else t   # МІCЦb → МІСЦЬ (b → Ь у слові капсом)

def _fix_case(m):
    w = m.group(0)
    if len(w.replace("-", "")) >= 4 and any(ch.isupper() for ch in w[1:]):
        return "-".join(p.capitalize() for p in w.split("-"))
    return w

def preprocess_ocr_text(text: str, fix_case: bool = True):
    s, idx = text, list(range(len(text)))
    # 1) прибрати шумові рядки без жодної літери/цифри довжиною ≥ 2 (#, [, ₽ ...)
    s, idx = _sub(s, idx, r'(?m)^[^\w]*$|^\S$', "")
    # 2) латинські «двійники» → кирилиця, але лише в словах, де вже є кирилиця (МІCЦb → МІСЦЬ)
    s, idx = _sub(s, idx, r'[A-Za-zА-ЯІЇЄҐа-яіїєґ]+', _fix_lookalikes)
    # 3) аномалія варіанта: кирилична х / ×, * між числами → латинська x з пробілами
    #    (час «13:34*19» не чіпаємо: перед кількістю не може стояти «:»)
    s, idx = _sub(s, idx, r'(?<![\d:.,])(\d{1,4}(?:[.,]\d{1,3})?)\s*(?:шт\.?)?\s*[хХ×*]\s*(?=[$₴]?\d)', r"\1 x ")
    # 4) регістр: СЛОВА КАПСОМ (≥ 4 літер) → «Слова» (зменшує Upper-case Bias моделей NER);
    #    так само «рвані» слова зі змішаним регістром (ПредстаВНИК → Представник); абревіатури ТОВ, ПДВ, ГРН залишаються
    if fix_case:
        s, idx = _sub(s, idx, r"[^\W\d_]+(?:-[^\W\d_]+)*", _fix_case)
    # 5) пробіли: здвоєні пробіли/табуляції → один; порожні рядки прибираємо; рядки залишаються рядками
    s, idx = _sub(s, idx, r'[ \t]+', " ")
    s, idx = _sub(s, idx, r' ?\n[\n ]*', "\n")
    s, idx = _sub(s, idx, r'^\s+|\s+$', "")
    return s, idx

