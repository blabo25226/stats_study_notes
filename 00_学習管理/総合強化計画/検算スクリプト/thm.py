"""ほかの章・冊の定理を、番号つきで短く調べる。

python thm.py                     冊の略号の一覧
python thm.py PR3 11              PR3 第11章の定義・定理・式番号つき環境の一覧（番号・題・ラベル）
python thm.py PR3 thm:11-ost ...  そのラベルの環境の全文（仮定と結論）
python thm.py PR3 11.12 12.3      番号で指定してもよい
python thm.py PR3 -g 可予測        題・本文に語を含む環境の一覧（全章）
"""
import glob, os, pathlib, re, sys
sys.stdout.reconfigure(encoding="utf-8")
R = str(pathlib.Path(__file__).resolve().parents[3]).replace("\\", "/") + "/"
B = {
 "PR1": "13_確率解析/測度論・ルベーグ積分", "PR2": "13_確率解析/測度論的確率論",
 "PR3": "13_確率解析/確率過程・マルチンゲール",
 "PR4": "13_確率解析/確率微分方程式・フォッカープランク方程式/伊藤解析とSDE基礎",
 "M1": "06_数学/微積分・線形代数", "M2": "06_数学/集合・位相", "M3": "06_数学/複素解析・フーリエ・ラプラス",
 "M5": "06_数学/常微分方程式・力学系", "M6": "06_数学/偏微分方程式・変分法・特殊関数",
 "M7": "06_数学/関数解析/第I巻_基礎編", "M7-II": "06_数学/関数解析/第II巻_非有界作用素と半群",
 "SV1": "10_医療統計学/生存時間解析/SV1_古典理論と実践", "SV2": "10_医療統計学/生存時間解析/SV2_計数過程とマルチンゲール",
 "ST1": "08_数理統計学/発展数理統計学/第1巻_有限標本理論", "ST1-II": "08_数理統計学/発展数理統計学/第2巻_漸近理論", "MB2": "11_研究関連/数理生物学/MB2_確率的数理生物学",
 "PH1": "14_物理学/PH1_力学・振動・波動", "PH3": "14_物理学/熱力学", "PH4": "14_物理学/解析力学", "PH5": "14_物理学/統計力学",
}
JP = dict(teigi="定義", teiri="定理", meidai="命題", hodai="補題", kei="系", rei="例", hanrei="反例", reidai="例題", enshu="演習")
a = sys.argv[1:]
if not a:
    for k, v in B.items():
        ch = sorted(os.path.basename(f)[2:4] for f in glob.glob(R + v + "/第1版/parts/ch??.tex"))
        print(k, v, "章:", " ".join(ch) or "未執筆")
    sys.exit()
d = R + B[a[0]]
num = {}
for f in glob.glob(d + "/build_out/*.aux"):
    for m in re.finditer(r"\\newlabel\{([^}@]+)\}\{\{([^{}]*)\}\{([^{}]*)\}", open(f, encoding="utf-8", errors="replace").read()):
        num[m[1]] = (m[2], m[3])
items = []
for f in sorted(glob.glob(d + "/第1版/parts/ch??.tex")):
    t = open(f, encoding="utf-8").read()
    for m in re.finditer(r"\\begin\{(" + "|".join(JP) + r")\}(\[[^\n]*?\])?(.*?)\\end\{\1\}", t, re.S):
        l = re.search(r"\\label(?:\[\w+\])?\{([^}]+)\}", m[3][:300])
        lab = l[1] if l else ""
        items.append((os.path.basename(f)[2:4], JP[m[1]], num.get(lab, ("?", "?")), (m[2] or "")[1:-1], lab, m[0], t.count("\n", 0, m.start()) + 1))
def line(x): return f"{x[1]}{x[2][0]} {x[3]} [{x[4]}] ch{x[0]}.tex:{x[6]} p{x[2][1]}"
q = a[1:]
if q and q[0] == "-g":
    hit = [x for x in items if q[1] in x[5]]
    print("\n".join(map(line, hit[:60])), f"\n{len(hit)}件")
elif len(q) == 1 and q[0].isdigit():
    print("\n".join(line(x) for x in items if int(x[0]) == int(q[0]) and x[1] not in ("演習",)))
else:
    for k in q:
        hit = [x for x in items if k in (x[4], x[2][0])]
        for x in hit: print("##", line(x)); print(x[5], "\n")
        if not hit: print("##", k, "は環境のラベルにない。節や式なら番号は", num.get(k, "見つからない"))
