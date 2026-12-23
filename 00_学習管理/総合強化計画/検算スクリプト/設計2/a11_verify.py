"""既存教材監査 A11 の第三者検証。a11_check.py とは別に、厳密計算（分数・全列挙）を中心に書いた。
乱数は恒等式に入れる母数を選ぶためだけに使う（種は固定）。
"""
import math
import random
import re
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
MOCK = ROOT / "03_統計応用医薬生物学過去問" / "模試"
random.seed(20261224)
mp.mp.dps = 30
Q = lambda z: float(mp.erfc(z / mp.sqrt(2)) / 2)
rf = lambda: F(random.randint(1, 99), 100)


def head(s):
    print("\n== " + s)


# ------------------------------------------------------------ 付表と真値
head("付表1・3・5 の全数値を計算値と比べる（最終桁が違うものを出す）")
txt = (ROOT / "統計検定1級出題表" / "統計検定1級_付表数値表.md").read_text(encoding="utf-8")
sec = re.split(r"^## ", txt, flags=re.M)
rows = lambda s: [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in s.splitlines()
                  if re.match(r"\|\s*[-\d]", ln) and "---" not in ln]
tab1 = next(s for s in sec if s.startswith("付表1"))
tab5 = next(s for s in sec if s.startswith("付表5"))
cnt, bad = 0, []
for r in rows(tab1):
    for j, v in enumerate(r[1:]):
        u = float(r[0]) + j / 100
        cnt += 1
        if abs(float(v) - Q(u)) > 0.5e-4 + 1e-9:
            bad.append((round(u, 2), v, Q(u)))
print("付表1", cnt, "個 不一致", bad)
ex, lg = tab5.split("### 常用対数")
E, L, bad, cnt = {}, {}, [], 0
for s, d, fn in ((ex, E, math.exp), (lg, L, math.log10)):
    for r in rows(s):
        for x, v in ((r[0], r[1]), (r[2], r[3])):
            d[round(float(x), 2)] = float(v)
            cnt += 1
            if abs(float(v) - fn(float(x))) > 0.5e-4 + 1e-9:
                bad.append((x, v, fn(float(x))))
print("付表5", cnt, "個 不一致", bad)
print("chi2 上側5% 自由度1,2:", stats.chi2.isf(.05, 1), stats.chi2.isf(.05, 2))

# ------------------------------------------------------------ 候補
head("A11-1: G^2")
g = 20 * mp.log(mp.mpf(3125) / 1728)
print("真値", g, " 展開式との差", g - 2 * (50 * mp.log(5) - 60 * mp.log(2) - 30 * mp.log(3)))
step = [round(2.3026 * L[x], 4) for x in (5., 2., 3.)]
print("模範解答の経路", step, 2 * (50 * step[0] - 60 * step[1] - 30 * step[2]),
      " 途中を丸めない場合", 2 * 2.3026 * (50 * L[5.] - 60 * L[2.] - 30 * L[3.]))
print("付表の丸め誤差の上限", 2 * 2.3026 * 0.5e-4 * 140)
r = 3125 / 1728
print("逆補間の経路", 20 * (.59 + .01 * (r - E[.59]) / (E[.60] - E[.59])),
      " セルごとに log10(x/y) を足す経路", 2 * 2.3026 * (50 * (L[5.] - L[4.]) + 20 * (L[2.] - L[3.]) + 30 * (L[3.] - L[4.]) + 40 * (L[4.] - L[3.])))

print("2.24 を使ったときのFWER: 和の上界", 4 * Q(2.24), " 独立なら", 1 - (1 - Q(2.24))**4)

head("A11-2: プール検査の区間")
ph = 1 - mp.mpf("0.9")**mp.mpf("0.1")
se = mp.sqrt(mp.mpf("0.0018")) * (1 - ph) / 9
print("真値", ph, se, ph - mp.mpf("1.96") * se, ph + mp.mpf("1.96") * se)
x1 = .9895 * (1 + (.9 - .9895**10) / 9)
p1, s1 = 1 - x1, x1 / 9 * math.sqrt(.0018)
print("補正の経路", x1, p1, s1, p1 - 1.96 * s1, p1 + 1.96 * s1)
for s in (.00466, .004665):
    print("  pを0.01048、標準誤差を", s, "に丸めると", .01048 - 1.96 * s, .01048 + 1.96 * s)
th = [.1 - 1.96 * math.sqrt(.0018), .1 + 1.96 * math.sqrt(.0018)]
print("thetaの区間を変換した別解", [1 - (1 - t)**.1 for t in th])

head("A11-3: 「不変」の差の95%区間（併合しない分散。両群0.30なので併合しても同じ）")
print(1.96 * math.sqrt(2 * .21 / 100))

head("A11-4: 差が0になる条件（全列挙）")
grid = [F(i, 5) for i in range(1, 5)]
cc = lambda p, a, b, m, n: (p * a * m + (1 - p) * b * n) / (p * a + (1 - p) * b) - (p * m + (1 - p) * n)
z = [(a == b, m == n) for p in grid for a in grid for b in grid for m in grid for n in grid if cc(p, a, b, m, n) == 0]
print("差0の組", len(z), " MCARでない組", sum(1 for a, _ in z if not a), " どちらでもない組", sum(1 for a, m in z if not a and not m))

# ------------------------------------------------------------ 「一致」とされた小問の解き直し
head("1-1 Cox: スコア・情報量・最大点（分数）")
D = [(0, F(0), 1, 1), (0, F(0), 3, 0), (0, F(5, 2), 5, 1), (0, F(0), 6, 0),
     (1, F(0), 2, 1), (1, F(0), 4, 1), (1, F(7, 2), 6, 0), (1, F(0), 6, 0)]


def score_info(t):
    U = I = 0
    for x, a, y, d in D:
        if d:
            R = [q[0] for q in D if q[1] <= y <= q[2]]
            pr = t * sum(R) / (len(R) - sum(R) + t * sum(R))
            U += x - pr
            I += pr * (1 - pr)
    return U, I


print("theta=1:", score_info(F(1)), " theta=sqrt(2/3):", float(score_info(math.sqrt(2 / 3))[0]))

head("1-3 部分検証: 任意の母数での恒等式")
ok = True
for _ in range(300):
    q, a, b, v1, v0 = (rf() for _ in range(5))
    h = q * a / (q * a + (1 - q) * b)
    ok &= q * a * v1 / (q * a * v1 + (1 - q) * b * v0) == v1 * h / (v1 * h + v0 * (1 - h))
print(ok, " 分散", F(1, 25) * F(24, 100) / 200 + F(16, 25) * F(475, 10000) / 100)

head("1-4 K=29,30 の検出力と、境界付近の整数計画（分数で比較）")
print([1 - Q(2 / math.sqrt(15.2 / K) - 1.96) for K in (29, 30)])
best = sorted((F(2, K) * (4 + F(36, m)), m, K) for m in range(1, 5101) for K in [5200 // (100 + m)] if K)[:3]
print([(float(v), m, K) for v, m, K in best])

head("1-5 E[M], Var(M) と Holm の証明の鍵になる包含関係")
f = lambda x: 2 * mp.npdf(x) * mp.ncdf(x)
m1 = mp.quad(lambda x: x * f(x), [-12, 0, 12])
m2 = mp.quad(lambda x: x * x * f(x), [-12, 0, 12])
print(m1 - 1 / mp.sqrt(mp.pi), m2 - m1**2 - (1 - 1 / mp.pi))
viol = cases = 0
for _ in range(20000):
    m = random.randint(1, 6)
    T = set(random.sample(range(m), random.randint(1, m)))
    p = [random.randint(1, 60) / 1000 for _ in range(m)]
    rej = set()
    for k, j in enumerate(sorted(range(m), key=lambda j: p[j]), 1):
        if p[j] * (m - k + 1) > .05:
            break
        rej.add(j)
    if rej & T:
        cases += 1
        viol += min(p[j] for j in T) * len(T) > .05 + 1e-12
print("誤棄却のあった例", cases, " 反例", viol)

head("2-1 グリーンウッドと二項分散（打ち切りなし、分数）")
ok = True
for _ in range(300):
    n = n0 = random.randint(3, 40)
    S, G = F(1), F(0)
    while n > 1 and random.random() < .8:
        d = random.randint(1, n - 1)
        S *= F(n - d, n)
        G += F(d, n * (n - d))
        n -= d
    ok &= S * S * G == S * (1 - S) / n0
print(ok)

head("2-2 群の人数が違うときの Var(n1j-e1j) と r=z（全列挙・分数）")
bpm = lambda n, p: [math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(n + 1)]
for m_1, m_2, p in ((3, 7, F(1, 3)), (6, 4, F(2, 5))):
    N = m_1 + m_2
    A, B = bpm(m_1, p), bpm(m_2, p)
    v = sum(A[i] * B[j] * (i - F(m_1 * (i + j), N))**2 for i in range(m_1 + 1) for j in range(m_2 + 1))
    r2 = all((i - F(m_1 * c, N))**2 / (F(m_1 * c, N) * F(m_2, N) * (1 - F(c, N)))
             == (F(i, m_1) - F(j, m_2))**2 / (F(c, N) * (1 - F(c, N)) * (F(1, m_1) + F(1, m_2)))
             for i in range(m_1 + 1) for j in range(m_2 + 1) for c in [i + j] if 0 < c < N)
    print(v == F(m_1 * m_2, N) * p * (1 - p), r2)

head("2-3 同時分布から直接計算（CC・LOCF・IPW・k）")
ok = True
for _ in range(300):
    p, a, b, m, n, k = (rf() for _ in range(6))
    P = {}
    for y1, py, pi, mu in ((1, p, a, m), (0, 1 - p, b, n)):
        for y2 in (0, 1):
            for R in (0, 1):
                P[y1, y2, R] = py * (mu if y2 else 1 - mu) * (pi if R else 1 - pi)
    ex_ = lambda g: sum(w * g(*s) for s, w in P.items())
    th = ex_(lambda y1, y2, R: y2)
    ok &= ex_(lambda y1, y2, R: y2 * R) / ex_(lambda y1, y2, R: R) - th == p * (1 - p) * (a - b) * (m - n) / (p * a + (1 - p) * b)
    ok &= ex_(lambda y1, y2, R: y2 if R else y1) - th == p * (1 - a) * (1 - m) - (1 - p) * (1 - b) * n
    ok &= ex_(lambda y1, y2, R: F(R * y2) / (a if y1 else b)) == th
print(ok, " theta(k) の切片と傾き", F(81, 200), F(8, 200) * F(7, 8) + F(60, 200) * F(3, 10))

head("2-4 ケース・コントロール（分数）と NNT の最小")
ok = True
for _ in range(300):
    P0, P1, f1, f0 = (rf() for _ in range(4))
    s = lambda p: p * f1 / (p * f1 + (1 - p) * f0)
    od = lambda p: p / (1 - p)
    ok &= od(s(P1)) / od(s(P0)) == od(P1) / od(P0) and od(s(P0)) == od(P0) * f1 / f0
print(ok)
nnt = lambda p: 1 / (p - (p / 2) / (1 - p / 2))
x = mp.findroot(lambda p: mp.diff(nnt, p), 0.6)
print("NNT(定義から)", nnt(.4), nnt(.05), " 最小", x, nnt(x), " 端", nnt(1e-3), nnt(.999))
lo, hi = [math.log(.625) + s * 1.96 * math.sqrt(.045) for s in (-1, 1)]
print("RR区間", math.exp(lo), math.exp(hi), " 逆比", math.exp(-hi), math.exp(-lo))

head("2-5 最尤推定・偏り・分散（全列挙）")
for x, n, k in ((5, 50, 10), (3, 7, 4)):
    ll = lambda p: x * mp.log(1 - (1 - p)**k) + (n - x) * k * mp.log(1 - p)
    g0 = 1 - (1 - mp.mpf(x) / n)**(mp.mpf(1) / k)
    print("スコア", mp.nstr(mp.diff(ll, g0), 3), " 2階微分", mp.nstr(mp.diff(ll, g0, 2), 5))


def exact(n, k, p):
    p = mp.mpf(p)
    t = 1 - (1 - p)**k
    w = [mp.binomial(n, i) * t**i * (1 - t)**(n - i) for i in range(n + 1)]
    e = [1 - (1 - mp.mpf(i) / n)**(mp.mpf(1) / k) for i in range(n + 1)]
    mean = sum(a * b for a, b in zip(w, e))
    return mean - p, sum(a * b * b for a, b in zip(w, e)) - mean**2


for n in (50, 500, 5000):
    k, p = 10, mp.mpf("0.01")
    q = 1 - p
    b, v = exact(n, k, p)
    print(n, "偏りの比", mp.nstr(b / ((k - 1) * (1 - q**k) * q**(1 - k) / (2 * k**2 * n)), 7),
          "分散の比", mp.nstr(v / ((1 - q**k) * q**(2 - k) / (k**2 * n)), 7))
print("E[phat]>p:", all(exact(n, k, p)[0] > 0 for n in (1, 2, 5, 30) for k in (2, 3, 10, 60) for p in (.001, .05, .5, .95)))
print("n=50,p=.01 で k を増やす (k, 偏り, 分散):",
      [(k, float(mp.nstr(exact(50, k, .01)[0], 3)), float(mp.nstr(exact(50, k, .01)[1], 3))) for k in (10, 50, 150, 400, 1000, 3000)])

# ------------------------------------------------------------ 採点基準の点
head("採点基準: 項目の点の合計（・で始まる項目に書かれた点を足す）")
for name in ("第1回_6astra", "第2回_fable5.2"):
    t = (MOCK / name / f"SA_{name}_採点基準.tex").read_text(encoding="utf-8")
    for m in re.finditer(r"\\ans\{(\d)\}\\points\{(\d+)\}(.*?)(?=\\ans\{|\\qhead|\\end\{document\})", t, flags=re.S):
        q = len(re.findall(r"\\qhead\{", t[:m.start()]))
        items = re.findall(r"\\item (.*?)(?=\\item|\\end\{itemize\})", m[3], flags=re.S)
        s = 0
        for it in items:
            c = re.search(r"計(\d+)点", it) or re.search(r"[：:](\d+)点", it)
            each = re.search(r"各(\d)点", it)  # 個数は書かれていないので、各n点の項目は目で確かめる
            s += int(c[1]) if c else (4 * int(each[1]) if each else 0)
        if s != int(m[2]):
            print(name, "問", q, "小問", m[1], "見出し", m[2], "項目の合計", s, "<- 目で確かめる")
