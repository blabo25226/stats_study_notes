"""設計書R9で差し替え・追加した題材（演習12問と模試の1大問）の答えの検算。

題材ごとに、設計書に書いた閉じた式を、別の方法（全列挙・数値積分・数式処理・
最小二乗の直接計算・乱数）で確かめる。数値例は、付表の値だけを使う手順でも計算し、
丸めの範囲で合うことを見る。

- 許容幅：厳密な計算は 1e-9、乱数は標準誤差の4倍、付表は各行に書いた幅
- 過去問・教科書の問題文やデータは使わない
実行: python r9_replacement_check.py （NumPy・SciPy・SymPy、種は固定、1分以内）
"""
import itertools
import math
import re
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import optimize, stats

rng = np.random.default_rng(20261224)
ng = 0


def check(name, ok, detail=""):
    global ng
    ng += not ok
    print("OK " if ok else "NG ", name, detail)


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol


def mc(name, x, target):
    """標本平均が理論値から4標準誤差以内か"""
    se = x.std(ddof=1) / math.sqrt(len(x))
    check(name, abs(x.mean() - target) < 4 * se, f"{x.mean():.5f} 理論 {target:.5f} (SE {se:.5f})")


# ---- 付表（数値表のファイルから読む） ----
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").exists())
TXT = (ROOT / "統計検定1級出題表/統計検定1級_付表数値表.md").read_text(encoding="utf-8")


def rows(start, end):
    part = TXT.split(start)[1].split(end)[0] if end else TXT.split(start)[1]
    out = []
    for line in part.splitlines():
        c = [s.strip() for s in line.strip("| ").split("|")]
        if re.match(r"^-?[\d.]+$", c[0]) or c[0] == "∞":
            out.append([float(s) if s != "∞" else math.inf for s in c])
    return out


TQ = {round(r[0] + j / 100, 2): v for r in rows("## 付表1", "## 付表2") for j, v in enumerate(r[1:])}
TT = {int(r[0]): dict(zip((0.10, 0.05, 0.025, 0.01, 0.005), r[1:])) for r in rows("## 付表2", "## 付表3") if r[0] < 1e9}
TF = {
    int(r[0]): dict(zip((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 40, 60, 120, math.inf), r[1:]))
    for r in rows(r"### $\alpha=0.025$", "## 付表5")
}
TF05 = {
    int(r[0]): dict(zip((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 40, 60, 120, math.inf), r[1:]))
    for r in rows(r"### $\alpha=0.05$", r"### $\alpha=0.025$")
}
EXP, L10 = {}, {}
for r in rows("### 指数関数", "### 常用対数"):
    EXP[r[0]], EXP[r[2]] = r[1], r[3]
for r in rows("### 常用対数", None):
    L10[r[0]], L10[r[2]] = r[1], r[3]


def interp(tab, x, step):
    lo = round(math.floor(x / step + 1e-9) * step, 2)
    if near(lo, x):
        return tab[lo]
    hi = round(lo + step, 2)
    return tab[lo] + (x - lo) / step * (tab[hi] - tab[lo])


def tlog(x):
    """付表5の常用対数から自然対数（1未満は10倍して1を引く）"""
    k = 0
    while x < 1:
        x, k = x * 10, k - 1
    return 2.3026 * (interp(L10, x, 0.1) + k)


def texp(x):
    """付表5の指数（負なら逆数、1超は e の整数乗を掛ける）"""
    if x < 0:
        return 1 / texp(-x)
    n = int(x)
    f = x - n
    return EXP[1.0] ** n * (interp(EXP, f, 0.01) if f >= 0.01 else 1 + f)


check("付表の読み取り", (TQ[1.96], TT[14][0.025], TF[15][10], EXP[0.98], L10[0.8])
      == (0.0250, 2.145, 3.060, 2.6645, -0.0969))

# ---- SM-E02 相関係数の3つの推定量（分散は既知） ----
print("-- SM-E02")
x, y, r = sp.symbols("x y rho", real=True)
logf = -sp.log(1 - r**2) / 2 - (x**2 + y**2 - 2 * r * x * y) / (2 * (1 - r**2))
z1, z2 = sp.symbols("z1 z2", real=True)


def normal_mean(expr):
    """X=z1, Y=rho z1+sqrt(1-rho^2) z2 を代入し、標準正規のモーメントで期待値をとる"""
    e = sp.Poly(sp.expand(expr.subs({y: r * z1 + sp.sqrt(1 - r**2) * z2, x: z1})), z1, z2)
    m = lambda k: 0 if k % 2 else sp.factorial2(k - 1) if k else 1
    return sp.simplify(sum(c * m(i) * m(j) for (i, j), c in e.terms()))


check("Var(XY)=1+rho^2", sp.simplify(normal_mean((x * y) ** 2) - r**2 - (1 + r**2)) == 0)
info = normal_mean(-sp.diff(logf, r, 2))
check("情報量 (1+rho^2)/(1-rho^2)^2", sp.simplify(info - (1 + r**2) / (1 - r**2) ** 2) == 0)
A, B = sp.symbols("A B")
score = sp.diff(-sp.log(1 - r**2) / 2 - (B - r * A) / (1 - r**2), r) * (1 - r**2) ** 2
check("尤度方程式", sp.simplify(score - (r * (1 - r**2) + (1 + r**2) * A - 2 * r * B)) == 0)
rho, n, R = 0.6, 400, 20000
u = rng.standard_normal((2, R, n))
X, Y = u[0], rho * u[0] + math.sqrt(1 - rho**2) * u[1]
a, b = (X * Y).mean(1), ((X**2 + Y**2) / 2).mean(1)
rr = ((X - X.mean(1, keepdims=True)) * (Y - Y.mean(1, keepdims=True))).mean(1) / (X.std(1) * Y.std(1))
lo, hi = np.full(R, -1.0), np.full(R, 1.0)
for _ in range(50):  # g(-1)>0>g(1) なので二分法
    m = (lo + hi) / 2
    g = m * (1 - m**2) + (1 + m**2) * a - 2 * m * b
    lo, hi = np.where(g > 0, m, lo), np.where(g > 0, hi, m)
for name, est, v in (("積の平均", a, 1 + rho**2), ("標本相関", rr, (1 - rho**2) ** 2),
                     ("最尤", lo, (1 - rho**2) ** 2 / (1 + rho**2))):
    check(f"n Var({name})", abs(n * est.var() / v - 1) < 0.05, f"{n*est.var():.4f} 理論 {v:.4f}")
print("   効率 rho=0.6: 積の平均", ((1 - .36) / (1 + .36)) ** 2, " 標本相関", 1 / 1.36)

# ---- SM-E08 3群の順位和 ----
print("-- SM-E08")


def kw_dist(sizes):
    N = sum(sizes)
    out = Counter()

    def rec(left, sz, acc):
        if not sz:
            out[Fr(12, N * (N + 1)) * acc - 3 * (N + 1)] += 1
            return
        for c in itertools.combinations(left, sz[0]):
            rec([v for v in left if v not in c], sz[1:], acc + Fr(sum(c) ** 2, sz[0]))

    rec(list(range(1, N + 1)), list(sizes), Fr(0))
    return out


for sizes in ((2, 2, 2), (3, 3, 3), (2, 3, 4), (3, 4), (1, 2, 2, 3)):
    d = kw_dist(sizes)
    tot = sum(d.values())
    check(f"E[H]=k-1 {sizes}", sum(h * c for h, c in d.items()) / tot == len(sizes) - 1)
    if sizes in ((2, 2, 2), (3, 3, 3)):
        h = max(d)
        print("   最大値", float(h), "確率", Fr(d[h], tot), float(Fr(d[h], tot)),
              "近似", math.exp(-h / 2), "付表", round(texp(-float(h) / 2), 4))
d = kw_dist((2, 2, 2))
check("(2,2,2) 最大 32/7, 確率 1/15", max(d) == Fr(32, 7) and Fr(d[max(d)], 90) == Fr(1, 15))
d = kw_dist((3, 3, 3))
check("(3,3,3) 最大 7.2, 確率 1/280", max(d) == Fr(36, 5) and Fr(d[max(d)], 1680) == Fr(1, 280))
check("付表の近似", near(texp(-16 / 7), math.exp(-16 / 7), 2e-4) and near(texp(-3.6), math.exp(-3.6), 2e-4))

# ---- SM-E16 分散比の区間 ----
print("-- SM-E16")
lo_t, hi_t = 2.5 / TF[15][10], 2.5 * TF[10][15]
lo_e, hi_e = 2.5 / stats.f.isf(.025, 10, 15), 2.5 * stats.f.isf(.025, 15, 10)
check("区間（付表と正確な分位点）", near(lo_t, lo_e, .001) and near(hi_t, hi_e, .002), f"[{lo_t:.3f}, {hi_t:.3f}]")
s1 = rng.standard_normal((100000, 11)).var(1, ddof=1) * 3
s2 = rng.standard_normal((100000, 16)).var(1, ddof=1)
q = s1 / s2
mc("正規の被覆", ((q / stats.f.isf(.025, 10, 15) < 3) & (3 < q * stats.f.isf(.025, 15, 10))) * 1.0, .95)
n = 1500
c = stats.f.isf(.025, n - 1, n - 1)
for name, draw, k in (("指数", rng.exponential, 9), ("一様", rng.random, 1.8)):
    v = np.array([[draw(size=(100, n)).var(1, ddof=1) for _ in range(2)] for _ in range(100)])
    q = (v[:, 0] / v[:, 1]).ravel()
    lim = 1 - 2 * stats.norm.sf(1.959964 * math.sqrt(2 / (k - 1)))
    cov = ((q / c < 1) & (1 < q * c)).mean()
    check(f"{name}分布の被覆の極限", abs(cov - lim) < .02, f"n={n} で {cov:.4f} 極限 {lim:.4f}")
print("   付表1: 指数", 1 - 2 * TQ[.98], " 一様", 1 - 2 * TQ[3.10])

# ---- SM-E17 最多カテゴリの選択 ----
print("-- SM-E17")
p = [Fr(4, 10), Fr(3, 10), Fr(3, 10)]
e = [(1, 1, p[0]), (-1, 0, p[1]), (0, -1, p[2])]
m1, m2 = (sum(t[i] * t[2] for t in e) for i in (0, 1))
var = sum(t[0] ** 2 * t[2] for t in e) - m1**2
cov = sum(t[0] * t[1] * t[2] for t in e) - m1 * m2
check("1回当たりの分散 0.69、共分散 0.39", (var, cov) == (Fr(69, 100), Fr(39, 100)))
nmin = math.ceil(1.96**2 * .69 / .01)
check("必要数 266", nmin == 266, f"{1.96**2*.69/.01:.2f}")


def p_correct(n):
    i = np.arange(n + 1)
    tot = 0.0
    for a1 in range(n + 1):  # N1=a1, 残りは Bin(n-a1, 1/2)
        rest = n - a1
        b2 = i[: rest + 1]
        good = (b2 < a1) & (rest - b2 < a1)
        tot += stats.binom.pmf(a1, n, .4) * stats.binom.pmf(b2, rest, .5)[good].sum()
    return tot


exact = p_correct(266)
biv = stats.multivariate_normal([0, 0], [[1, 39 / 69], [39 / 69, 1]]).cdf([.1 * math.sqrt(266 / .69)] * 2)
check("n=266 の正しい選択の確率は0.95以上", exact >= .95, f"全列挙 {exact:.4f}, 2変量正規近似 {biv:.4f}")

# ---- SM-E18 記録の個数 ----
print("-- SM-E18")
cnt, joint = Counter(), Counter()
for perm in itertools.permutations(range(6)):
    rec = tuple(int(perm[i] == max(perm[: i + 1])) for i in range(6))
    cnt[sum(rec)] += 1
    joint[rec] += 1
s = sp.symbols("s")
pg = sp.Poly(sp.expand(sp.prod([s + i for i in range(6)])), s)
check("母関数 prod(s+i-1)/i", all(pg.coeff_monomial(s**k) == cnt[k] for k in range(1, 7)), str(dict(cnt)))
check("更新の有無は独立", all(
    Fr(joint[v], 720) == math.prod(Fr(1, i + 1) if v[i] else Fr(i, i + 1) for i in range(6))
    for v in itertools.product((0, 1), repeat=6)))
mean = Fr(sum(k * c for k, c in cnt.items()), 720)
var = Fr(sum(k * k * c for k, c in cnt.items()), 720) - mean**2
check("平均・分散", mean == sum(Fr(1, i) for i in range(1, 7))
      and var == sum(Fr(1, i) - Fr(1, i * i) for i in range(1, 7)), f"{float(mean):.3f} {float(var):.4f}")
check("P(N>=5)=1/45", Fr(cnt[5] + cnt[6], 720) == Fr(1, 45))

# ---- SM-E20 対応のある2標本の分散比 ----
print("-- SM-E20")
n, w, rs = 16, 2.25, .8
t = TT[14][.025]
T = math.sqrt(14 * (w - 1) ** 2 / (4 * w * (1 - rs**2)))
BB = 1 + 2 * (1 - rs**2) * t * t / 14
half = math.sqrt(BB * BB - 1)
iv = (w * (BB - half), w * (BB + half))
check("数値例", T > t and w < TF[15][15], f"T={T:.3f}, 区間 [{iv[0]:.3f}, {iv[1]:.3f}], F={w}<{TF[15][15]}")
dat = rng.standard_normal((16, 2)) @ np.array([[2.0, .7], [0, 1.1]])
sx, sy = dat.var(0, ddof=1)
rs0 = np.corrcoef(dat.T)[0, 1]
for dl in (.5, 1.7, 6.0):
    U, V = dat[:, 0] + math.sqrt(dl) * dat[:, 1], dat[:, 0] - math.sqrt(dl) * dat[:, 1]
    rd = np.corrcoef(U, V)[0, 1]
    check(f"T^2 の閉じた式 delta={dl}", near(14 * rd**2 / (1 - rd**2),
          14 * (sx / sy - dl) ** 2 / (4 * dl * sx / sy * (1 - rs0**2)), 1e-8))
R = 100000
u = rng.standard_normal((2, R, 16))
X, Y = 1.5 * u[0], .8 * u[0] + .6 * u[1]
sx, sy = X.var(1, ddof=1), Y.var(1, ddof=1)
rs0 = ((X - X.mean(1, keepdims=True)) * (Y - Y.mean(1, keepdims=True))).sum(1) / 15 / np.sqrt(sx * sy)
B0 = 1 + 2 * (1 - rs0**2) * stats.t.isf(.025, 14) ** 2 / 14
h0 = np.sqrt(B0**2 - 1)
mc("区間の被覆", ((sx / sy * (B0 - h0) < 2.25) & (2.25 < sx / sy * (B0 + h0))) * 1.0, .95)

# ---- SM-E21 過分散のスコア型検定 ----
print("-- SM-E21")
lam, zz, k = sp.symbols("lambda z k", positive=True)
f = sp.exp(-lam * zz) * zz**k
check("スコア ((x-l)^2-x)/2", sp.simplify((sp.diff(f, zz, 2) / f).subs(zz, 1) - ((k - lam) ** 2 - k)) == 0)
kk = np.arange(200)
for l in (.7, 2.0, 5.0):
    pm = stats.poisson.pmf(kk, l)
    U = (kk - l) ** 2 - kk
    check(f"平均0・分散2l^2・無相関 l={l}", near((U * pm).sum(), 0, 1e-9) and near((U**2 * pm).sum(), 2 * l * l, 1e-8)
          and near((U * (kk - l) * pm).sum(), 0, 1e-9))
freq = [11, 12, 11, 6, 5, 3, 1, 1]
xs = np.repeat(np.arange(8), freq)
D = ((xs - xs.mean()) ** 2).sum() / xs.mean()
check("数値例 n=50, 平均2, D=75, Z=2.5", (len(xs), xs.mean(), D, (D - 50) / 10) == (50, 2, 75, 2.5), f"P={TQ[2.5]}")
sim = rng.poisson(2, (100000, 200))
Z = (((sim - sim.mean(1, keepdims=True)) ** 2).sum(1) / sim.mean(1) - 200) / 20
check("帰無分布の近似 n=200", abs((Z > 1.645).mean() - .05) < .01, f"P(Z>1.645)={(Z>1.645).mean():.4f}")
nb = lambda q: -stats.nbinom.logpmf(xs, 1 / q[1], 1 / (1 + q[0] * q[1])).sum()
o = optimize.minimize(nb, [2, .25], bounds=[(.1, 9), (1e-4, 5)])
lr = 2 * (stats.poisson.logpmf(xs, 2)).sum() * -1 - 2 * o.fun
print(f"   負の二項の最尤 phi={o.x[1]:.3f}, 尤度比 {lr:.3f}（境界なので5%点は付表3の2.71）")
check("尤度比型も棄却", lr > 2.71)

# ---- SA-E13 層を入れた回帰の係数 ----
print("-- SA-E13")
nk, ek, dk = [100, 100], [Fr(1, 2), Fr(1, 10)], [2, 10]
wk = [a * b * (1 - b) for a, b in zip(nk, ek)]
avg = lambda ww: sum(a * b for a, b in zip(ww, dk)) / sum(ww)
vals = dict(OLS=avg(wk), ATE=avg(nk), ATT=avg([a * b for a, b in zip(nk, ek)]), ATU=avg([a * (1 - b) for a, b in zip(nk, ek)]))
print("  ", {a: f"{b} = {float(b):.3f}" for a, b in vals.items()})
rowsX, ys = [], []
for j in range(2):
    n1 = int(nk[j] * ek[j])
    for i in range(100):
        rowsX.append([j == 0, j == 1, i < n1])
        ys.append(7 * j + dk[j] * (i < n1))
beta, *_ = np.linalg.lstsq(np.array(rowsX, float), np.array(ys, float), rcond=None)
G = np.linalg.inv(np.array(rowsX, float).T @ np.array(rowsX, float))
check("最小二乗と一致、分散 1/34", near(beta[2], float(vals["OLS"])) and near(G[2, 2], 1 / 34), f"{beta[2]:.4f}")
check("ATE型の分散", near(sum((.5) ** 2 / float(v) for v in wk), 17 / 450), f"{17/450:.4f} と {1/34:.4f}")

# ---- SA-E19 事後層化 ----
print("-- SA-E19")
W, S2, M = np.array([.5, .3, .2]), np.array([4., 9, 16]), np.array([10., 15, 25])
n = 100
mu = W @ M
srs = (W @ S2 + W @ (M - mu) ** 2) / n
prop = W @ S2 / n

def post(n):
    """事後層化の分散：2次までの展開と、二項分布での厳密な期待値（n_h>0 の条件つき）"""
    ap = (W @ S2) / n + ((1 - W) * S2).sum() / n**2
    ex = 0
    for a, b in zip(W, S2):
        k0 = np.arange(1, n + 1)
        pm = stats.binom.pmf(k0, n, a)
        ex += a * a * b * (pm / k0).sum() / pm.sum()
    return ap, ex


ps, ex = post(100)
err = [post(k)[1] - post(k)[0] for k in (200, 400, 800)]
check("E[1/n_h] の展開の残差は n^-3 の大きさ", all(abs(err[i] / err[i + 1] / 8 - 1) < .05 for i in (0, 1)),
      f"倍率 {err[0]/err[1]:.2f}, {err[1]/err[2]:.2f}（理論8）")
print(f"   n=100: SRS {srs:.4f}, 比例配分 {prop:.4f}, 事後層化 {ps:.5f}（厳密 {ex:.5f}, 相対誤差 {ps/ex-1:.4f}）")
cond = (W**2 * S2 / np.array([60, 25, 15])).sum()
print(f"   実際の人数(60,25,15)での条件付き分散 {cond:.4f}, 平均 {mu}")
nh = rng.multinomial(n, W, size=200000)
est = ((M + np.sqrt(S2 / np.maximum(nh, 1)) * rng.standard_normal((200000, 3))) * W).sum(1)
check("乱数での分散", abs(est.var() / ps - 1) < .015, f"{est.var():.5f}")

# ---- SA-E20 規模に比例した確率の二段抽出 ----
print("-- SA-E20")
Mi, Yb = np.array([100, 200, 300, 400]), np.array([20., 30, 50, 60])
P = Mi / Mi.sum()
check("真の平均47、等確率の期待値40、偏り -Cov/平均規模", near(P @ Yb, 47) and near(Yb.mean(), 40)
      and near(-((Mi - 250) * (Yb - 40)).mean() / 250, -7))
# 小さい有限母集団で全列挙（集落の大きさ 2,3,4、m=2、k=2）
pop = [[Fr(1), Fr(4)], [Fr(2), Fr(3), Fr(7)], [Fr(0), Fr(5), Fr(6), Fr(9)]]
Mt = 9
Yt = sum(map(sum, pop)) / Mt
one = []  # 1回の抽出で得る集落内の標本平均と確率
for cl in pop:
    cs = list(itertools.combinations(cl, 2))
    one += [(sum(c) / 2, Fr(len(cl), Mt) / len(cs)) for c in cs]
E = V = Ev = Fr(0)
for (a1, p1), (a2, p2) in itertools.product(one, repeat=2):
    m_ = (a1 + a2) / 2
    E += p1 * p2 * m_
    V += p1 * p2 * (m_ - Yt) ** 2
    Ev += p1 * p2 * ((a1 - m_) ** 2 + (a2 - m_) ** 2) / 2
sig = Fr(0)
for cl in pop:
    mb = sum(cl) / len(cl)
    s2_ = sum((v - mb) ** 2 for v in cl) / (len(cl) - 1)
    sig += Fr(len(cl), Mt) * ((mb - Yt) ** 2 + (1 - Fr(2, len(cl))) * s2_ / 2)
check("不偏性・分散の式・分散の不偏推定（全列挙）", E == Yt and V == sig / 2 and Ev == V, f"E={E}, V={V}")
v = np.array([52., 38, 61, 47, 55])
se = math.sqrt(v.var(ddof=1) / 5)
print(f"   平均 {v.mean()}, 分散推定 {se*se:.3f}, SE {se:.3f}, 区間 [{v.mean()-TT[4][.025]*se:.2f}, {v.mean()+TT[4][.025]*se:.2f}]")

# ---- SA-E21 因子得点 ----
print("-- SA-E21")
la = np.array([.9, .7, .5])
ps_ = 1 - la**2
J = (la**2 / ps_).sum()
Sg = np.outer(la, la) + np.diag(ps_)
xv = np.array([1., 0, -1])
bw = np.linalg.solve(Sg, la)
check("条件付き期待値と分散", near(bw @ xv, (la * xv / ps_).sum() / (1 + J)) and near(1 - la @ bw, 1 / (1 + J)),
      f"J={J:.4f}, 得点 {bw@xv:.4f}, 残差分散 {1/(1+J):.4f}")
rel = lambda c: (c @ la) ** 2 / (c @ Sg @ c)
check("合計点の相関の2乗", near(rel(np.ones(3)), 2.1**2 / (2.1**2 + 1.45)) and near(rel(bw), J / (1 + J)),
      f"合計 {rel(np.ones(3)):.4f} < 回帰法 {rel(bw):.4f}")
check("どの重みでも超えない", max(rel(rng.standard_normal(3)) for _ in range(5000)) <= J / (1 + J) + 1e-12)
F = rng.standard_normal(400000)
XX = F[:, None] * la + rng.standard_normal((400000, 3)) * np.sqrt(ps_)
fb = (XX * la / ps_).sum(1) / J
mc("不偏な得点の平均二乗誤差 1/J", (fb - F) ** 2, 1 / J)
mc("回帰法の平均二乗誤差 1/(1+J)", (fb * J / (1 + J) - F) ** 2, 1 / (1 + J))

# ---- SA-E22 群のダミー変数への回帰と線形判別 ----
print("-- SA-E22")
S = np.array([[4., 2], [2, 9]])
d = np.array([3., 1])
a = np.linalg.solve(S, d)
D2, h, N, pp = d @ a, 5, 20, 2
hQ = h * D2 / (N - 2)
b = h * a / (N - 2) / (1 + hQ)
F0 = (N - pp - 1) / pp * hQ
# 共分散が S、平均差が d にちょうどなるデータを作り、最小二乗で直接計算する
raw = []
for g in range(2):
    e_ = rng.standard_normal((10, 2))
    e_ -= e_.mean(0)
    raw.append((e_, g))
Wm = sum(e_.T @ e_ for e_, _ in raw) / 18
Lc, Lt = np.linalg.cholesky(np.linalg.inv(Wm)), np.linalg.cholesky(S)
Xd = np.vstack([e_ @ Lc @ Lt.T + (d if g == 0 else 0) for e_, g in raw])
yy = np.r_[np.ones(10), np.zeros(10)]
Xf = np.c_[np.ones(20), Xd]
co, rss, *_ = np.linalg.lstsq(Xf, yy, rcond=None)
R2 = 1 - rss[0] / 5
check("係数・決定係数・F", np.allclose(co[1:], b) and near(R2, hQ / (1 + hQ)) and near((R2 / 2) / ((1 - R2) / 17), F0),
      f"S^-1 d={a}, D^2={D2}, b={b.round(5)}, R^2={R2:.4f}, F={F0:.3f}")
f17 = interp({15: TF05[15][2], 20: TF05[20][2]}, 15, 5) + .4 * (TF05[20][2] - TF05[15][2])
print(f"   F(2,17)の5%点 付表の補間 {f17:.3f}, 正確 {stats.f.isf(.05,2,17):.3f}")

# ---- 医薬 第3回 枠1 区間ごとの観測とハザード比 ----
print("-- 医薬 第3回 枠1")
tab = [((40, 200), (20, 200)), ((48, 160), (36, 180))]
res = []
for (d0, n0), (d1, n1) in tab:
    p0, p1 = d0 / n0, d1 / n1
    L0, L1 = tlog(1 - p0), tlog(1 - p1)
    th = L1 / L0
    v = p0 / (n0 * (1 - p0) * L0**2) + p1 / (n1 * (1 - p1) * L1**2)
    ex = math.log(1 - p1) / math.log(1 - p0)
    ev = p0 / (n0 * (1 - p0) * math.log(1 - p0) ** 2) + p1 / (n1 * (1 - p1) * math.log(1 - p1) ** 2)
    lt = tlog(th)
    lo, hi = texp(lt - 1.96 * math.sqrt(v)), texp(lt + 1.96 * math.sqrt(v))
    elo, ehi = (math.exp(math.log(ex) + q * 1.959964 * math.sqrt(ev)) for q in (-1, 1))
    RR, OR = p1 / p0, p1 / (1 - p1) / (p0 / (1 - p0))
    check("OR < theta < RR、付表と正確な値", OR < ex < RR and near(th, ex, .002) and near(lo, elo, .003) and near(hi, ehi, .004),
          f"OR {OR:.4f}, theta {th:.4f}（正確 {ex:.4f}）, RR {RR:.4f}, 分散 {v:.5f}, 区間 [{lo:.3f},{hi:.3f}]（正確 [{elo:.3f},{ehi:.3f}]）")
    res.append((lt, v))
    # 二項尤度の数値最大化
    nl = lambda q: -(stats.binom.logpmf(d0, n0, q[0]) + stats.binom.logpmf(d1, n1, 1 - (1 - q[0]) ** q[1]))
    o = optimize.minimize(nl, [.25, .5], bounds=[(.01, .9), (.05, 5)], tol=1e-12)
    check("最尤推定値", near(o.x[1], ex, 1e-3), f"{o.x[1]:.4f}")
(l1, v1), (l2, v2) = res
z = (l2 - l1) / math.sqrt(v1 + v2)
comb = (l1 / v1 + l2 / v2) / (1 / v1 + 1 / v2)
seb = math.sqrt(1 / (1 / v1 + 1 / v2))
print(f"   比例性 z={z:.3f}, 統合 theta={texp(comb):.3f} [{texp(comb-1.96*seb):.3f}, {texp(comb+1.96*seb):.3f}]")
q0, q1 = .8 * .7, .9 * .8
print(f"   全期間: RR {(1-q1)/(1-q0):.3f}, OR {(1-q1)/q1/((1-q0)/q0):.3f}, theta {math.log(q1)/math.log(q0):.3f}")
q0 = np.linspace(.01, .99, 99)[:, None]
for th in (.3, .7, 1.5, 4.0):
    p0, p1 = 1 - q0, 1 - q0**th
    RR, OR = p1 / p0, p1 / (1 - p1) * q0 / p0
    check(f"大小関係 theta={th}", bool(np.all((RR < th) & (th < OR)) if th > 1 else np.all((OR < th) & (th < RR))))
R = 200000
p0, p1 = .2, 1 - .8**.5
a0, a1 = rng.binomial(200, p0, R) / 200, rng.binomial(200, p1, R) / 200
ok = (a0 > 0) & (a1 > 0)
lt = np.log(np.log1p(-a1[ok]) / np.log1p(-a0[ok]))
th_v = p0 / (200 * (1 - p0) * math.log(1 - p0) ** 2) + p1 / (200 * (1 - p1) * math.log(1 - p1) ** 2)
check("対数ハザード比の分散の近似", abs(lt.var() / th_v - 1) < .08, f"{lt.var():.4f} 近似 {th_v:.4f}")

# ---- 補足：本文に書いた細かい主張 ----
print("-- 補足")
check("H のどの値も確率 1/15 以上 (2,2,2)", min(kw_dist((2, 2, 2)).values()) == 6)
check("独立とみなす誤りでは n=173", math.ceil(1.96**2 * (.4 * .6 + .3 * .7) / .01) == 173)
bx = np.linspace(0, 1, 100001)
check("Be(2,2) の棄却法の受容率 2/3", near(1 / stats.beta.pdf(bx, 2, 2).max(), 2 / 3))
q_, t_ = sp.symbols("q theta", positive=True)
check("ハザード比の分散の微分", sp.simplify(sp.diff(sp.log(-sp.log(q_)), q_) - 1 / (q_ * sp.log(q_))) == 0)
ms = np.array([[4., 1], [1, 2]])
U1 = np.array([[1, 1.5], [1, -1.5]]) @ ms @ np.array([[1, 1.5], [1, -1.5]]).T
check("Cov(X+cY, X-cY)=sx^2-c^2 sy^2", near(U1[0, 1], 4 - 2.25 * 2))

print("NGの数:", ng)
raise SystemExit(ng > 0)
