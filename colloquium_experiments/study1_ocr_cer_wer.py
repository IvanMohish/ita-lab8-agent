# %% [markdown]
# # Дослідження 1 (ЛР4). Спотворення OpenCV → падіння Confidence → CER / WER
# Модифікація ЛР4: замість пікселізації (варіант 10) застосовано **розмиття Гаусса `cv2.GaussianBlur` з ядром k = 21**
# (параметр «ядро розмиття k» з колоквіуму) і додатково підвищено поріг фільтра з 0.3 до **0.75**.
# Еталонний рядок накладної (з фото): `ВАГА: 0.5 КГ (ФАКТИЧНА)`.

# %%
import os, json, urllib.request
import cv2, numpy as np, torch, easyocr
import matplotlib.pyplot as plt

IMG = "receipt_1_normal.jpg"          # фото з ЛР4 (ПІБ і телефони розмито)
if not os.path.exists(IMG):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/IvanMohish/ita-lab4-ocr/main/data/" + IMG, IMG)
os.makedirs("results", exist_ok=True)

BLUR_K = 21                            # ← змінений параметр (до: без розмиття)
CONF_OLD, CONF_NEW = 0.30, 0.75        # ← поріг фільтра ЛР4 і підвищений поріг
GT_LINE = "ВАГА: 0.5 КГ (ФАКТИЧНА)"    # еталон, переписаний вручну з фото
GT_WORD = "ФАКТИЧНА"

gray = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2GRAY)
variants = {"before: оригінал (ЛР4)": gray,
            f"after: GaussianBlur k={BLUR_K}": cv2.GaussianBlur(gray, (BLUR_K, BLUR_K), 0)}

reader = easyocr.Reader(['uk', 'en'], gpu=torch.cuda.is_available(), verbose=False)
ocr = {name: reader.readtext(img) for name, img in variants.items()}

print(f"Файл: {IMG} | розмір {gray.shape[1]}x{gray.shape[0]}")
print(f"{'Варіант':<26}{'Блоків':>7}{'Сер. conf':>11}{'> 0.30':>8}{'> 0.75':>8}")
summary = {}
for name, res in ocr.items():
    confs = [float(c) for *_, c in res]
    m = sum(confs) / len(confs)
    summary[name] = {"blocks": len(res), "mean_conf": round(m, 3),
                     "kept_030": sum(c > CONF_OLD for c in confs), "kept_075": sum(c > CONF_NEW for c in confs)}
    s = summary[name]
    print(f"{name:<26}{s['blocks']:>7}{m:>11.3f}{s['kept_030']:>8}{s['kept_075']:>8}")
    print(f"   Confidence = Σc_i / n = {sum(confs):.2f} / {len(confs)} = {m:.3f}" + ("  < 0.4 → відмова" if m < 0.4 else ""))

# %%
import difflib

def edit_ops(ref, hyp):
    """Левенштейн із зворотним проходом: повертає S, D, I та вирівнювання (ref/hyp можуть бути рядками або списками слів)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (ref[i-1] != hyp[j-1]))
    i, j, S, D, I, al = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        # серед рівноцінних (мінімальних) шляхів: збіг → вставка → видалення → заміна
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1] and d[i][j] == d[i-1][j-1]:
            al.append((ref[i-1], hyp[j-1], "=")); i, j = i-1, j-1
        elif j > 0 and d[i][j] == d[i][j-1] + 1:
            I += 1; al.append(("∅", hyp[j-1], "I")); j -= 1
        elif i > 0 and d[i][j] == d[i-1][j] + 1:
            D += 1; al.append((ref[i-1], "∅", "D")); i -= 1
        else:
            S += 1; al.append((ref[i-1], hyp[j-1], "S")); i, j = i-1, j-1
    return S, D, I, al[::-1]

def best_block(res, target):
    return max(res, key=lambda r: difflib.SequenceMatcher(None, r[1].upper(), target).ratio())

report = {"image": IMG, "blur_k": BLUR_K, "summary": summary, "lines": {}}
for name, res in ocr.items():
    box, hyp, conf = best_block(res, GT_LINE)
    hyp = hyp.strip()
    S, D, I, al = edit_ops(GT_LINE, hyp)
    N = len(GT_LINE); cer = (S + D + I) / N
    wr, wh = GT_LINE.split(), hyp.split()
    Sw, Dw, Iw, alw = edit_ops(wr, wh)
    wer = (Sw + Dw + Iw) / len(wr)
    print(f"\n=== {name} ===")
    print(f"еталон : «{GT_LINE}»\nOCR    : «{hyp}»   (confidence блоку = {conf:.3f})")
    print("символи:", " ".join(f"{a}→{b}" for a, b, op in al if op != "="), "(лише помилки)")
    print("коди   :", "".join(op for *_, op in al))
    print(f"CER = (S + D + I) / N = ({S} + {D} + {I}) / {N} = {cer:.3f}")
    print("слова  :", " | ".join(f"{a}→{b} [{op}]" for a, b, op in alw))
    print(f"WER = (S + D + I) / N = ({Sw} + {Dw} + {Iw}) / {len(wr)} = {wer:.3f}")
    report["lines"][name] = {"hyp": hyp, "conf": round(float(conf), 3), "CER": [S, D, I, N, round(cer, 3)],
                             "WER": [Sw, Dw, Iw, len(wr), round(wer, 3)]}

# %%
# Одне спотворене слово «ФАКТИЧНА» (розрахунок, який перевіряється вручну)
name_after = list(ocr)[1]
hyp_line = report["lines"][name_after]["hyp"]
hyp_word = max(hyp_line.replace("(", " ").replace(")", " ").split(),
               key=lambda w: difflib.SequenceMatcher(None, w.upper(), GT_WORD).ratio())
S, D, I, al = edit_ops(GT_WORD, hyp_word)
print(f"Слово-еталон: {GT_WORD} (N = {len(GT_WORD)} символів) | після розмиття OCR: {hyp_word}")
print("Вирівнювання:")
print("  ref: " + " ".join(f"{a:>2}" for a, _, _ in al))
print("  hyp: " + " ".join(f"{b:>2}" for _, b, _ in al))
print("  op : " + " ".join(f"{o:>2}" for *_, o in al))
print(f"CER(слово) = ({S} + {D} + {I}) / {len(GT_WORD)} = {(S + D + I) / len(GT_WORD):.3f}")
print(f"WER(слово) = {int(hyp_word != GT_WORD)} / 1 = {float(hyp_word != GT_WORD):.1f}  (слово або збіглося повністю, або ні)")
report["word"] = {"ref": GT_WORD, "hyp": hyp_word, "S": S, "D": D, "I": I}
json.dump(report, open("results/study1_ocr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %%
# Візуалізація «до / після»: рамки блоків (зелена — conf > 0.75, жовта — 0.3…0.75, червона — ≤ 0.3)
fig, axes = plt.subplots(1, 2, figsize=(14, 9))
for ax, (name, img) in zip(axes, variants.items()):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for box, t, c in ocr[name]:
        col = (0, 170, 0) if c > CONF_NEW else (230, 170, 0) if c > CONF_OLD else (220, 0, 0)
        cv2.polylines(vis, [np.array(box, dtype=np.int32)], True, col, 6)
    ax.imshow(vis[1100:3500, 850:2200]); ax.axis("off")
    ax.set_title(f"{name}\nсер. conf = {summary[name]['mean_conf']}", fontsize=11)
plt.tight_layout(); plt.savefig("results/study1_boxes.png", dpi=80); plt.show()
