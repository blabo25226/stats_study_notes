"""設計書R9の「現状の表」と「範囲対応表」を、実際のファイルから確かめる。

- 02・03・04 の問題ノート、概念リンク、難易度、答案、模試の数を数える
- 設計書の対応表（§4）に、既出の90大問がすべて1回以上現れるかを調べる
- 設計書のウィキリンクの参照先が存在するかを調べる
- 演習の一覧（§6）の問数を数える

ファイルは読むだけで、変更しない。
実行: python r9_check_inventory.py
"""
import collections
import re
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").exists())
DOC = next((ROOT / "00_学習管理/総合強化計画/設計書").glob("設計書_R9_*.md"))
YEARS = [16, 17, 18, 19, 21, 22, 23, 24, 25]


def front(text, key):
    m = re.search(rf"^{key}:[ \t]*(.*)$", text.split("---")[1], re.M)
    return m[1].strip() if m else None


for folder in ("02_統計数理過去問", "03_統計応用医薬生物学過去問", "04_統計応用理工学過去問"):
    base = ROOT / folder
    notes = [p.read_text(encoding="utf-8") for p in sorted(base.glob("20*/*.md"))]
    print(f"== {folder}: 問題ノート {len(notes)}")
    if notes:
        print("  難易度", dict(collections.Counter(front(t, "difficulty") or "空" for t in notes)))
        print("  status 空", sum(not front(t, "status") for t in notes),
              " 答案は未転記", sum("答案は未転記。" in t for t in notes),
              " concepts あり", sum('"[[' in t.split("---")[1] for t in notes))
        print("  stats-category", dict(collections.Counter(front(t, "stats-category") for t in notes)))
    print("  直下のmd", [p.name for p in base.glob("*.md")])
    for mock in sorted(base.glob("模試/*")):
        print("  模試", mock.name, "ファイル", sum(p.is_file() for p in mock.iterdir()))
    for sub in ("解説", "演習"):
        print(f"  {sub}フォルダ", "あり" if (base / sub).exists() else "なし")

doc = DOC.read_text(encoding="utf-8")
sec4 = doc.split("\n## 4. ")[1].split("\n## 5. ")[0]
for tag in "数医":
    want = {f"{tag}{y}-{q}" for y in YEARS for q in range(1, 6)}
    got = set(re.findall(rf"{tag}\d\d-\d", sec4))
    print(f"対応表 {tag}: {len(want & got)}/45  不足 {sorted(want - got)}  存在しない番号 {sorted(got - want)}")

names = {p.stem for p in ROOT.rglob("*.md") if ".git" not in p.parts}
body = re.sub(r"```.*?```|`[^`\n]*`", "", doc, flags=re.S)
links = {re.split(r"[|#\\]", x)[0] for x in re.findall(r"\[\[(.+?)\]\]", body)}
print("リンク", len(links), " 参照先なし", sorted(links - names))

for prefix in ("SM-E", "SA-E", "ST-E"):
    ids = re.findall(rf"^\| {prefix}(\d\d) ", doc, re.M)
    print(prefix, "問数", len(ids), "重複なし" if len(set(ids)) == len(ids) else "重複あり")
