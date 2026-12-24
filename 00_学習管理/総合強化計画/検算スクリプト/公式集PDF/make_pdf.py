"""08_数理統計学/statistics_grade1_formulas_v7.md から 統計検定１級_公式集.pdf を作る。

使い方:
    python make_pdf.py           # 一時フォルダで作り、今の PDF と文字を比べるだけ
    python make_pdf.py --write   # 作った PDF で置き換える

必要なもの: Node.js、Google Chrome、VS Code 拡張の Marp for VS Code と Markdown Preview Enhanced、PyMuPDF。
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

import fitz

HERE = pathlib.Path(__file__).resolve().parent
BOOK = HERE.parents[3] / "08_数理統計学"
SRC = BOOK / "statistics_grade1_formulas_v7.md"
PDF = BOOK / "統計検定１級_公式集.pdf"
CHROME = pathlib.Path("C:/Program Files/Google/Chrome/Application/chrome.exe")


def text(p):
    with fitz.open(p) as d:
        return len(d), "".join("".join(page.get_text().split()) for page in d)


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    t = pathlib.Path(t)
    html, out = t / "f.html", t / "f.pdf"
    subprocess.run(["node", str(HERE / "render.js"), str(SRC), str(html)], check=True)
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", f"--user-data-dir={t / 'prof'}",
                    "--no-pdf-header-footer", f"--print-to-pdf={out}", html.as_uri()],
                   check=True, timeout=60, capture_output=True)
    new, old = text(out), text(PDF)
    print("頁数", new[0], "（今のPDF", old[0], "）、文字は", "同じ" if new[1] == old[1] else "違う")
    if "--write" in sys.argv:
        shutil.copy(out, PDF)
        print("置き換えた", PDF.name)
