"""PDF の章を、4頁ずつ1枚の画像に並べる。全頁の体裁を少ない枚数で見る。

python pages.py <冊の PDF> <出力フォルダ> ch 9        第9章（解答も含む）の全頁
python pages.py <冊の PDF> <出力フォルダ> 120-131      頁の範囲（PDFの通し番号）
python pages.py <冊の PDF> <出力フォルダ> 125 one      1頁だけを大きく（文字の重なりが疑わしいとき）
"""
import os, re, sys
import fitz
sys.stdout.reconfigure(encoding="utf-8")
pdf, out, spec = sys.argv[1:4]
rest = sys.argv[4:]
d = fitz.open(pdf)
os.makedirs(out, exist_ok=True)
if spec == "ch":
    n = int(rest[0])
    toc = [x for x in d.get_toc() if x[0] == 1]
    i = next((i for i, x in enumerate(toc) if re.match(rf"\s*(第\s*{n}\s*章|{n}\s)", x[1])), None)
    if i is None:
        print("章が目次に見つからない。目次:", [x[1:] for x in toc]); sys.exit(1)
    a = toc[i][2]; b = (toc[i + 1][2] - 1) if i + 1 < len(toc) else len(d)
else:
    a, b = (list(map(int, spec.split("-"))) * 2)[:2]
b = min(max(a, b), len(d))
if "one" in rest:
    p = f"{out}/p{a:03d}.png"; d[a - 1].get_pixmap(dpi=130).save(p); print(p); sys.exit()
W, H = 760, 1075
for s in range(a, b + 1, 4):
    doc = fitz.open(); pg = doc.new_page(width=2 * W, height=2 * H)
    for k in range(4):
        if s + k <= b:
            x, y = (k % 2) * W, (k // 2) * H
            pg.show_pdf_page(fitz.Rect(x + 4, y + 4, x + W - 4, y + H - 4), d, s + k - 1)
            pg.draw_rect(fitz.Rect(x + 2, y + 2, x + W - 2, y + H - 2), color=(.7, .7, .7))
    p = f"{out}/s{s:03d}-{min(s + 3, b):03d}.png"; pg.get_pixmap(dpi=72).save(p); print(p)
