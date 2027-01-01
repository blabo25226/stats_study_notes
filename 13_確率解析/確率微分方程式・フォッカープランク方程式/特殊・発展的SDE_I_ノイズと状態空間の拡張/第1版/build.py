"""parts/ を連結して 特殊・発展的SDE_I.tex を生成し、LuaLaTeX でコンパイルする。

使い方:
    python build.py            # 連結のみ
    python build.py compile    # 連結 + lualatex 3回（出力は ../build_out、PDF は親フォルダへコピー）。警告があれば非0で終了
"""
import pathlib
import re
import shutil
import subprocess
import sys

WORK = pathlib.Path(__file__).resolve().parent
PARTS = WORK / "parts"
OUT = WORK.parent / "特殊・発展的SDE_I.tex"
BUILD = WORK.parent / "build_out"  # lualatex は非ASCIIの出力先を扱えないため

CHAPTERS = [1, 2, 3, 4, 8, 9]  # 書けた章の番号を足していく

ORDER = [
    "00_preamble.tex",
    "01_front.tex",
    # 各章の直後に、その章の演習の解答を置く
    *[name for i in CHAPTERS for name in (f"ch{i:02d}.tex", f"ch{i:02d}_ans.tex")],
    "99_bib.tex",
]


def concat() -> None:
    chunks = []
    for name in ORDER:
        p = PARTS / name
        if not p.exists():
            raise SystemExit(f"missing part: {name}")
        text = p.read_text(encoding="utf-8").rstrip() + "\n"
        m = re.fullmatch(r"ch(\d+)\.tex", name)
        if m:
            i = int(m.group(1))
            k = CHAPTERS.index(i)
            # 飛ばした章があるときは、章番号を合わせる
            if k and CHAPTERS[k - 1] != i - 1:
                text = f"\\setcounter{{chapter}}{{{i - 1}}}\n" + text
        chunks.append(f"% ===== {name} =====\n" + text)
    body = "\n".join(chunks)
    if "\\begin{document}" not in body:
        raise SystemExit("front matter missing \\begin{document}")
    body += "\n\\end{document}\n"
    OUT.write_text(body, encoding="utf-8")
    print(f"wrote {OUT} ({len(body.encode('utf-8'))} bytes)")


def compile_pdf(runs: int = 3) -> None:
    BUILD.mkdir(exist_ok=True)
    for i in range(runs):
        r = subprocess.run(
            ["lualatex", "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory=build_out", OUT.name],
            cwd=OUT.parent, capture_output=True)
        print(f"run {i+1}: exit {r.returncode}")
        if r.returncode != 0:
            tail = r.stdout[-4000:].decode("utf-8", "replace")
            print(tail)
            raise SystemExit(1)
    log = (BUILD / (OUT.stem + ".log")).read_text(encoding="utf-8", errors="replace")
    shutil.copy(BUILD / (OUT.stem + ".pdf"), OUT.with_suffix(".pdf"))
    print(f"copied PDF to {OUT.with_suffix('.pdf')}")
    if report(log):
        raise SystemExit("build has warnings (see above)")


def report(log: str) -> int:
    """警告を表示し、総数を返す。overfull は 5pt を超えるものだけを数える。"""
    pats = {
        "undefined": r"Undefined control sequence",
        "undef_ref": r"Reference `[^']+' on page \d+ undefined",
        "undef_cite": r"Citation `[^']+' on page \d+ undefined",
        "multiply": r"multiply defined",
        "overfull": r"Overfull \\hbox \((\d+\.\d+)pt too wide\)",
        "missing_char": r"Missing character",
        "rerun": r"Rerun to get",
    }
    errors = 0
    for k, pat in pats.items():
        found = re.findall(pat, log)
        if k == "overfull":
            big = [float(x) for x in found if float(x) > 5.0]
            errors += len(big)
            print(f"{k}: {len(found)} total, {len(big)} > 5pt, max {max(map(float, found), default=0):.1f}pt")
            for m in re.finditer(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)[^\n]*?lines (\d+)--(\d+)", log):
                if float(m.group(1)) > 5.0:
                    print(f"   {m.group(1)}pt at lines {m.group(2)}--{m.group(3)}")
        else:
            print(f"{k}: {len(found)}")
            errors += len(found)
    for m in re.finditer(r"(Reference|Citation) `([^']+)' on page (\d+) undefined", log):
        print("  ", m.group(0))
    return errors


if __name__ == "__main__":
    concat()
    if len(sys.argv) > 1 and sys.argv[1] == "compile":
        compile_pdf()
