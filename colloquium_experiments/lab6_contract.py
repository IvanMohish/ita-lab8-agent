"""Контракт ЛР6 (без змін): схема Pydantic ExtractedWaybill, виклик Groq ask(), system prompt + few-shot,
еталон TRUTH і функція score(), арифметична валідація validate(). Код скопійовано з Lab6_LLM_Mohish.ipynb."""
import os, json, re, time
from pydantic import BaseModel, Field
from typing import List, Optional

class WaybillItem(BaseModel):
    name: str = Field(description="Послуга або вантаж (напр., 'Доставка', 'Документи')")
    quantity: float = Field(description="Кількість одиниць / місць", default=1.0)
    price: Optional[float] = Field(description="Ціна за одиницю, грн", default=None)
    total: Optional[float] = Field(description="Вартість позиції, грн", default=None)

class ExtractedWaybill(BaseModel):
    reasoning: str = Field(description=(
        "Chain-of-Thought: 1) виправлення помилок OCR (схожі літери, латиниця/кирилиця, розірвані числа); "
        "2) звірка з сутностями BERT (ЛР5); 3) визначення ролей (відправник/одержувач); "
        "4) арифметична перевірка: сума позицій = сумі до сплати, ПДВ входить у суму."))
    carrier_name: Optional[str] = Field(description="Перевізник (назва юрособи)", default=None)
    edrpou: Optional[str] = Field(description="Код ЄДРПОУ перевізника (8 цифр)", default=None)
    waybill_number: Optional[str] = Field(description="Номер експрес-накладної (14 цифр, без пробілів)", default=None)
    date: Optional[str] = Field(description="Дата оформлення у форматі YYYY-MM-DD", default=None)
    sender_name: Optional[str] = Field(description="ПІБ відправника", default=None)
    sender_city: Optional[str] = Field(description="Місто відправника", default=None)
    recipient_name: Optional[str] = Field(description="ПІБ одержувача", default=None)
    recipient_city: Optional[str] = Field(description="Місто одержувача", default=None)
    weight_kg: Optional[float] = Field(description="Вага, кг", default=None)
    places: Optional[int] = Field(description="Кількість місць", default=None)
    declared_value: Optional[float] = Field(description="Оголошена цінність, грн", default=None)
    items: List[WaybillItem] = Field(description="Платні позиції (послуги), які входять у суму до сплати", default_factory=list)
    vat_rate: Optional[float] = Field(description="Ставка ПДВ, %", default=None)
    total_amount: Optional[float] = Field(description="Сума до сплати, грн (TOTAL)", default=None)
    payment_method: Optional[str] = Field(description="Спосіб оплати (готівка / безготівковий)", default=None)

#print("[+] Схему ExtractedWaybill скомпільовано. Полів:", len(ExtractedWaybill.model_fields))

client_groq = None
MODEL = None

def ask(messages, temperature, json_mode=False):
    """Виклик Groq; для моделей Qwen3 вимикаємо «думання» вголос, щоб у відповіді був лише результат."""
    # max_tokens=1000: безкоштовний тариф Groq для цієї моделі обмежує вихід 1000 токенів/хв (OTPM)
    kw = dict(model=MODEL, temperature=temperature, messages=messages, max_tokens=1000)
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    if MODEL.startswith("qwen/qwen3"):
        kw["reasoning_effort"] = "none"
    for attempt in range(6):
        try:
            r = client_groq.chat.completions.create(**kw)
            break
        except Exception as e:
            if "reasoning" in str(e) and "reasoning_effort" in kw:   # модель не підтримує reasoning_effort
                kw.pop("reasoning_effort"); continue
            if "rate_limit" in str(e) and attempt < 5:               # ліміт токенів за хвилину — чекаємо
                print(f"   [rate limit] очікування 30 с (спроба {attempt + 1})"); time.sleep(30); continue
            raise
    return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()


schema = ExtractedWaybill.model_json_schema()

system_prompt = (
    "Ти — експертний автономний модуль інтелектуального вилучення даних з логістичних документів. "
    "Тобі надано: 1) сирий текст експрес-накладної після OCR (Лаб. 4) — у ньому є помилки: схожі літери "
    "(А↔Н, Х↔Ж, И↔М), латиниця замість кирилиці, розірвані числа, переставлені рядки; "
    "2) попередньо розпізнані моделлю BERT сутності (Лаб. 5) з класами PER/LOC/ORG і впевненістю. "
    "Твоє завдання — зіставити ці джерела, виправити шуми розпізнавання, визначити ролі (відправник, одержувач) "
    "та повернути СТРОГО валідний JSON за наданою схемою.\n"
    f"Контракт схеми: {json.dumps(schema, ensure_ascii=False)}\n"
    "ВИМОГИ:\n"
    "- Поверни ТІЛЬКИ чистий JSON-об'єкт без маркдаун-тегів.\n"
    "- Спочатку заповни поле reasoning: опиши виправлення OCR, звірку з BERT і арифметичну перевірку суми.\n"
    "- Не вигадуй значень: якщо поле неможливо надійно відновити з тексту — став null.\n"
    "- Номер накладної — рівно 14 цифр без пробілів (у тексті його частини можуть стояти в різних рядках).\n"
    "- Використовуй точні імена ключів зі схеми."
)
few_shot_example = (
    "\n\nПРИКЛАД ОБРОБКИ (умовні дані, не з цього документа):\n"
    "Текст: 'ТОВ ЕКСПРЕС-ЛОГІСТИК | ЄДРПОУ 12345678 | ЕКСПРЕС-НАКЛАДНА № | 5900 1234 567890 | ДАТН ОФОРМЛЕННЯ ПТ 05.03.2026 | "
    "ВІДПРАВНИК | ПЕТРЕНКО ОЛЕГ | М.ЛЬВІВ | ОДЕРЧУВАЧ | ІВАНЕНКО ОЛЬГА | М.КИЇВ | ВАГА: 2 КГ | МІCЦb: 1 | "
    "ОГОЛОШЕНА ЦІННІСТЬ: 500 ГРН | ДОСТАВКУ СПЛАЧУЄ ВІДПРАВНИК: 120 ГРН, В ТОМУ ЧИСЛІ ПДВ 20% | БЕЗГОТІВКОВИЙ РОЗРАЖУНОК'\n"
    "Відповідь: {\n"
    ' "reasoning": "ДАТН→ДАТА, ОДЕРЧУВАЧ→ОДЕРЖУВАЧ, РОЗРАЖУНОК→РОЗРАХУНОК, МІCЦb→МІСЦЬ; номер 5900+1234+567890 = 59001234567890 (14 цифр); '
    'дата 05.03.2026 → 2026-03-05; платна позиція одна — доставка 120 грн; сума позицій 120 = до сплати 120; ПДВ 20% входить у суму (20 грн).",\n'
    ' "carrier_name": "ТОВ «Експрес-Логістик»", "edrpou": "12345678", "waybill_number": "59001234567890", "date": "2026-03-05",\n'
    ' "sender_name": "Петренко Олег", "sender_city": "Львів", "recipient_name": "Іваненко Ольга", "recipient_city": "Київ",\n'
    ' "weight_kg": 2.0, "places": 1, "declared_value": 500.0,\n'
    ' "items": [{"name": "Доставка", "quantity": 1.0, "price": 120.0, "total": 120.0}],\n'
    ' "vat_rate": 20.0, "total_amount": 120.0, "payment_method": "безготівковий"\n'
    "}"
)
system_prompt = system_prompt + few_shot_example


import difflib
TRUTH = {
    "carrier_name": "ТОВ «Нова Пошта»", "edrpou": "31316718", "waybill_number": "20451491634136",
    "date": "2026-07-20", "sender_name": "Кушнірчук Анастасія Вадимівна", "sender_city": "Івано-Франківськ",
    "recipient_name": "Ковтун Людмила", "recipient_city": "Бучач", "weight_kg": 0.5, "places": 1,
    "declared_value": 200.0, "vat_rate": 20.0, "total_amount": 90.0, "payment_method": "готівка",
}
norm = lambda s: re.sub(r"[^\w]", "", str(s).casefold().replace("м.", "").replace("тов", ""))

def score(pred, truth):
    if pred is None or pred == "":
        return 0.0
    if isinstance(truth, (int, float)):
        try:
            return 1.0 if abs(float(pred) - float(truth)) < 1e-6 else 0.0
        except Exception:
            return 0.0
    a, b = norm(pred), norm(truth)
    if a == b:
        return 1.0
    if truth == "готівка" and a.startswith("готівк"):
        return 1.0
    return 0.5 if (b in a or a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8) else 0.0


def validate(d: ExtractedWaybill):
    calc_sum = round(sum(it.total for it in d.items if it.total is not None), 2)
    doc_total = d.total_amount or 0.0
    discrepancy = round(abs(calc_sum - doc_total), 2)
    problems, warnings = [], []              # problems блокують запис, warnings лише позначаються
    if doc_total <= 0:                       problems.append("немає суми до сплати")
    if discrepancy > 0.05:                   problems.append(f"сума позицій {calc_sum} ≠ TOTAL {doc_total}")
    if not d.carrier_name:                   problems.append("немає перевізника")
    if not d.date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.date):
        problems.append("дата не у форматі YYYY-MM-DD")
    if not re.fullmatch(r"\d{14}", d.waybill_number or ""):
        warnings.append("номер накладної не відновлено (не 14 цифр)")
    vat = round(doc_total * d.vat_rate / (100 + d.vat_rate), 2) if (d.vat_rate and doc_total) else None
    return {"calc_sum": calc_sum, "doc_total": doc_total, "discrepancy": discrepancy, "vat_included": vat,
            "is_valid": not problems, "problems": problems, "warnings": warnings}

