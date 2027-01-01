"""SV3 第1章の本文・解答の数値と恒等式を確かめる。不一致なら非0で終わる。

乱数は使わない（恒等式の検算に使う小さいデータだけは、固定の列を作る）。
mgus2 の値は、R（survival パッケージ）が手元にあるときだけ確かめ、なければ飛ばしたと表示する。
"""
import glob
import itertools
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction as Fr

exp, log = math.exp, math.log


def close(a, b, tol=5e-4):
    assert abs(float(a) - b) <= tol, (float(a), b)


def aj(data, causes=(1, 2)):
    """data: [(時刻, 原因)]、原因0は打ち切り。同時刻はイベントが打ち切りより先。有理数で返す。"""
    times = sorted({t for t, e in data if e})
    S = Fr(1)
    F = {k: Fr(0) for k in causes}
    km = {k: Fr(1) for k in causes}
    rows = []
    for t in times:
        n = sum(1 for u, _ in data if u >= t)
        d = {k: sum(1 for u, e in data if u == t and e == k) for k in causes}
        tot = sum(d.values())
        Sm = S
        for k in causes:
            F[k] += Sm * Fr(d[k], n)
            km[k] *= 1 - Fr(d[k], n)
        S *= 1 - Fr(tot, n)
        rows.append(dict(t=t, n=n, d=d, Sm=Sm, S=S, F=dict(F), km=dict(km)))
    return rows


def var_hat(rows, k):
    """デルタ法の分散推定量（本文の式）。最後の行の時点での値。"""
    Fk = rows[-1]["F"][k]
    V = Fr(0)
    for r in rows:
        n, dk, d = r["n"], r["d"][k], sum(r["d"].values())
        R = Fk - r["F"][k]
        if n > d:
            V += R * R * Fr(d, n * (n - d))
        else:
            assert R == 0
        V += r["Sm"] ** 2 * Fr(dk * (n - dk), n ** 3) - 2 * r["Sm"] * R * Fr(dk, n * n)
    return V


# ---------- 冒頭の5人（表 tab:01-five） ----------
five = [(1, 2), (2, 1), (3, 2), (4, 1), (5, 0)]
r = aj(five)
assert [x["n"] for x in r] == [5, 4, 3, 2]
assert [x["S"] for x in r] == [Fr(4, 5), Fr(3, 5), Fr(2, 5), Fr(1, 5)]
assert [x["F"][1] for x in r] == [0, Fr(1, 5), Fr(1, 5), Fr(2, 5)]
assert r[-1]["F"][2] == Fr(2, 5)
assert r[-1]["km"][1] == Fr(3, 8) and r[-1]["km"][2] == Fr(8, 15)
assert (1 - r[-1]["km"][1]) + (1 - r[-1]["km"][2]) == Fr(131, 120)
assert r[-1]["F"][1] + r[-1]["F"][2] + r[-1]["S"] == 1

# ---------- 定数ハザード ----------
l1, l2, t = 0.1, 0.2, 5
lam = l1 + l2
F1 = l1 / lam * (1 - exp(-lam * t))
F2 = l2 / lam * (1 - exp(-lam * t))
close(F1, 0.2590); close(F2, 0.5179); close(exp(-lam * t), 0.2231)
close(1 - exp(-l1 * t), 0.3935); close(1 - exp(-l2 * t), 0.6321)
close((1 - exp(-l1 * t)) + (1 - exp(-l2 * t)), 1.0256)
# 付表の値による計算
close((1 - 0.3679 * 0.6065) / 3, 0.2590)
close(1 - 0.6065, 0.3935)
# 原因2のハザードを増やすと差が開く（本文の表）
gaps = []
for a2, f1, gap in [(0.0, 0.3935, 0.0), (0.05, 0.3518, 0.0418), (0.2, 0.2590, 0.1345), (0.5, 0.1584, 0.2351)]:
    s = l1 + a2
    v = l1 / s * (1 - exp(-s * t))
    close(v, f1); close(1 - exp(-l1 * t) - v, gap)
    gaps.append(1 - exp(-l1 * t) - v)
assert gaps == sorted(gaps)

# ---------- 離散の反例（式の S(u-) を S(u) にする、e^{-Λ} を使う） ----------
p = {(1, 1): Fr(1, 4), (1, 2): Fr(1, 4), (2, 1): Fr(1, 4), (2, 2): Fr(1, 4)}
Sm = {1: Fr(1), 2: Fr(1, 2)}
S = {1: Fr(1, 2), 2: Fr(0)}
dL = {(t_, k): p[t_, k] / Sm[t_] for (t_, k) in p}
assert sum(Sm[u] * dL[u, 1] for u in (1, 2)) == Fr(1, 2)
assert sum(S[u] * dL[u, 1] for u in (1, 2)) == Fr(1, 8)
assert (1 - dL[1, 1]) * (1 - dL[2, 1]) == Fr(3, 8)          # 1 - S_(1)(2) = 5/8
assert 1 - (1 - dL[1, 1]) * (1 - dL[2, 1]) == Fr(5, 8)
close(exp(-float(dL[1, 1] + dL[1, 2])), 0.6065)             # e^{-Λ(1)} は S(1)=0.5 と違う
# 独立な潜在時間で同時刻が起こる例
a = 0.25
close(1 - (1 - a) ** 2, 7 / 16, 1e-12)
assert a * a > 0
b = 1 - math.sqrt(0.5)
close(b * (1 - b) + b * b / 2, 0.25, 1e-12); close(b + b - b * b, 0.5, 1e-12); close(b, 0.2929)

# ---------- 同時に2つの原因を許すと和の式が壊れる ----------
# T=1 で確率1、原因の集合が {1,2}：F1+F2 = 2 ≠ 1 - S = 1
assert Fr(1) + Fr(1) != 1


# ---------- 打ち切りが競合イベントに依存する反例 ----------
def L_sharp(t_):
    n = 20000
    h = t_ / n

    def g(s):
        y = exp(-0.3 * s) / 3 + 2 * exp(-0.6 * s) / 3
        return 0.1 * exp(-0.3 * s) / y
    return (g(0) + g(t_) + 4 * sum(g((2 * i + 1) * h / 2) for i in range(n)) + 2 * sum(g(i * h) for i in range(1, n))) * h / 6


close(L_sharp(5), log((exp(1.5) + 2) / 3), 1e-9)
close(1 - 3 / (exp(1.5) + 2), 0.5372)
close(1 - 3 / (4.4817 + 2), 0.5372)


# ---------- 分散の例（10人） ----------
ten = [(2, 1), (3, 2), (4, 0), (5, 1), (6, 2), (7, 1), (8, 0), (9, 2), (10, 1), (12, 0)]
rows = [x for x in aj(ten) if x["t"] <= 7]
assert [x["n"] for x in rows] == [10, 9, 7, 6, 5]
assert rows[-1]["F"][1] == Fr(23, 70) and rows[-1]["S"] == Fr(16, 35)
F7 = rows[-1]["F"][1]
V = var_hat(rows, 1)
print("10人の例: F1(7)=", F7, float(F7), " V=", float(V), " SE=", math.sqrt(V),
      " 1-KM1(7)=", float(1 - rows[-1]["km"][1]), " S(7)=", float(rows[-1]["S"]))
for x in rows:
    print("   t=%d n=%d d1=%d d2=%d Sm=%s S=%s F1=%s" % (x["t"], x["n"], x["d"][1], x["d"][2], x["Sm"], x["S"], x["F"][1]))
close(F7, 0.3286, 5e-5)
close(float(V), 0.02439, 5e-6)
close(1 - rows[-1]["km"][1], 0.3829, 5e-5)
close(math.sqrt(V), 0.1562, 5e-5)
# 本文の項ごとの表
want_terms = [(Fr(8, 35), .00058, .00900, -.00457, .00501), (Fr(8, 35), .00073, 0, 0, .00073),
              (Fr(4, 35), .00031, .01120, -.00373, .00777), (Fr(4, 35), .00044, 0, 0, .00044),
              (Fr(0), 0, .01045, 0, .01045)]
for x, (Rw, *w) in zip(rows, want_terms):
    n_, dk_, d_ = x["n"], x["d"][1], sum(x["d"].values())
    R_ = F7 - x["F"][1]
    assert R_ == Rw
    terms = [R_ * R_ * Fr(d_, n_ * (n_ - d_)), x["Sm"] ** 2 * Fr(dk_ * (n_ - dk_), n_ ** 3),
             -2 * x["Sm"] * R_ * Fr(dk_, n_ * n_)]
    for got, want in zip(terms + [sum(terms)], w):
        close(got, want, 5e-6)

# ---------- 打ち切りがなければ V = F(1-F)/n（小さいデータを総当たり） ----------
count = 0
for n in (3, 4, 5):
    for times in itertools.product((1, 2, 3), repeat=n):
        for ev in itertools.product((1, 2), repeat=n):
            data = list(zip(times, ev))
            rr = aj(data)
            for m in range(1, len(rr) + 1):
                sub = rr[:m]
                F = sub[-1]["F"][1]
                assert F == Fr(sum(1 for u, e in data if u <= sub[-1]["t"] and e == 1), n)
                assert var_hat(sub, 1) == F * (1 - F) / n
                count += 1
print("打ち切りなしの恒等式:", count, "件")


# ---------- 漸近分散の式：打ち切りがなければ F(1-F)（定数ハザード、数値積分） ----------
def simpson(f, a_, b_, n=4000):
    h = (b_ - a_) / n
    return (f(a_) + f(b_) + 4 * sum(f(a_ + (2 * i + 1) * h) for i in range(n // 2))
            + 2 * sum(f(a_ + 2 * i * h) for i in range(1, n // 2))) * h / 3


def v_asym(t_, G, breaks):
    S_ = lambda s: exp(-lam * s)
    F1_ = lambda s: l1 / lam * (1 - S_(s))
    F2_ = lambda s: l2 / lam * (1 - S_(s))
    tot = 0.0
    pts = [0] + [x for x in breaks if x < t_] + [t_]
    for u, v in zip(pts, pts[1:]):
        tot += simpson(lambda s: (1 - F2_(s) - F1_(t_)) ** 2 * l1 / (S_(s) * G(s))
                       + (F1_(t_) - F1_(s)) ** 2 * l2 / (S_(s) * G(s)), u, v)
    return tot


close(v_asym(5, lambda s: 1.0, []), F1 * (1 - F1), 1e-9)
vc = v_asym(5, lambda s: 1 - s / 10, [])
print("打ち切り U(0,10) の下の v1(5) =", vc, " 打ち切りなし F(1-F) =", F1 * (1 - F1))
close(vc, 0.2491, 5e-5)

# ---------- 部分分布ハザードの例 ----------
def gamma1(t_, a1, a2):
    s = a1 + a2
    S_ = exp(-s * t_)
    return a1 * S_ / (1 - a1 / s * (1 - S_))


close(gamma1(0, 0.2, 0.3), 0.2, 1e-12)
assert gamma1(60, 0.2, 0.3) < 1e-9
# A: λ=(0.2,0.1), B: λ=(0.2,0.3) の t=5 の累積発生関数
FA = 2 / 3 * (1 - exp(-1.5))
FB = 2 / 5 * (1 - exp(-2.5))
close(FA, 0.5179); close(FB, 0.3672)
close((1 - 0.2231) * 2 / 3, 0.5179); close((1 - 0.0821) * 2 / 5, 0.3672)
# 同じ CIF をもち原因別ハザードが違う群
for s in (0.0, 1.0, 5.0):
    F = 0.5 * (1 - exp(-0.2 * s))
    f = 0.1 * exp(-0.2 * s)
    close(f / (1 - F), 0.2 * exp(-0.2 * s) / (1 + exp(-0.2 * s)), 1e-12)

# ---------- グレイ型の統計量の小さい例 ----------
gA = [(1, 1), (3, 1), (4, 2), (6, 1)]
gB = [(2, 2), (3, 2), (5, 1), (7, 2)]
times1 = sorted({u for u, e in gA + gB if e == 1})
U_g = U_l = Fr(0)
for u in times1:
    R = [sum(1 for s, e in g if not (e == 1 and s < u)) for g in (gA, gB)]
    Y = [sum(1 for s, _ in g if s >= u) for g in (gA, gB)]
    d = [sum(1 for s, e in g if s == u and e == 1) for g in (gA, gB)]
    U_g += d[0] - Fr(R[0], sum(R)) * sum(d)
    U_l += d[0] - Fr(Y[0], sum(Y)) * sum(d)
    print("   グレイ t=%d R=%s Y=%s d=%s" % (u, R, Y, d))
print("グレイ型 U =", U_g, float(U_g), " ログランク U =", U_l, float(U_l))
assert U_g == Fr(281, 210) and U_l == Fr(7, 6)



# ---------- 従属の強さの族（ガンマ・フレイルティ） ----------
def marg(theta, k_rate, t_):
    p_ = k_rate / lam
    if theta == 0:
        return 1 - exp(-k_rate * t_)
    return 1 - (1 - p_ + p_ * exp(theta * lam * t_)) ** (-1 / theta)


table = {0: (0.3935, 0.6321), 0.5: None, 1: (0.5372, None), 2: (0.6308, None), 5: None}
for th in (0, 0.5, 1, 2, 5, 50):
    print("   theta=%s P(U1<=5)=%.4f P(U2<=5)=%.4f" % (th, marg(th, l1, 5), marg(th, l2, 5)))
    # 観測分布が変わらないことを数値積分で確かめる
    if th > 0:
        def dens(s):
            H = (exp(th * lam * s) - 1) / th
            return l1 * exp(th * lam * s) * (1 + th * H) ** (-1 / th - 1)
        if th <= 5:
            close(simpson(dens, 0, 5), F1, 1e-7)
    assert F1 - 1e-12 <= marg(th, l1, 5) <= 1 - exp(-lam * 5) + 1e-12
close(marg(1, l1, 5), 0.5372); close(marg(2, l1, 5), 0.6314)
close(marg(0.5, l1, 5), 0.4690, 5e-4); close(marg(5, l1, 5), 0.7221, 5e-4)
close(marg(0.5, l2, 5), 0.6715, 5e-4); close(marg(1, l2, 5), 0.6989, 5e-4)
assert marg(200, l1, 5) > 0.77

# ---------- 2つの出口（演習 B3）：流れの比 e^{bℓ/σ²} ----------
def flux_ratio(t_, b_, sig, ell):
    x0 = ell / 2
    def p(x):
        s = 0.0
        for n in range(1, 60):
            s += 2 / ell * math.sin(n * math.pi * x0 / ell) * math.sin(n * math.pi * x / ell) * exp(-(n * math.pi * sig / ell) ** 2 * t_ / 2)
        return s * exp(b_ * (x - x0) / sig ** 2 - b_ ** 2 * t_ / (2 * sig ** 2))
    h = 1e-6
    return (-p(ell - h) / h * -1) / (p(h) / h)


close(flux_ratio(0.7, 0.8, 1.1, 2.0), exp(0.8 * 2.0 / 1.21), 1e-4)

# ---------- 演習 A1 ----------
S2 = exp(-1.0)
close(S2, 0.3679); close(0.2 * (1 - S2), 0.1264); close(0.8 * (1 - S2), 0.5057, 5e-4); close(1 - exp(-0.2), 0.1813)
# ---------- 演習 A2 ----------
a2 = [(1, 1), (2, 2), (2, 1), (3, 0), (4, 2), (5, 1), (6, 0)]
ra = aj(a2)
for x in ra:
    print("   A2 t=%d n=%d d=%s Sm=%s S=%s F=%s km1=%s" % (x["t"], x["n"], x["d"], x["Sm"], x["S"], {k: str(v) for k, v in x["F"].items()}, x["km"][1]))
assert ra[-1]["F"][1] == Fr(10, 21) and ra[-1]["F"][2] == Fr(1, 3) and ra[-1]["S"] == Fr(4, 21)
assert 1 - ra[-1]["km"][1] == Fr(9, 14)
# ---------- 演習 A3 ----------
q = {(1, 1): Fr(2, 10), (1, 2): Fr(1, 10), (2, 1): Fr(1, 10), (2, 2): Fr(2, 10), (3, 1): Fr(1, 10), (3, 2): Fr(3, 10)}
assert sum(q.values()) == 1
Sm3 = {1: Fr(1), 2: Fr(7, 10), 3: Fr(4, 10)}
h1 = {u: q[u, 1] / Sm3[u] for u in (1, 2, 3)}
assert h1 == {1: Fr(1, 5), 2: Fr(1, 7), 3: Fr(1, 4)}
S1 = Fr(1)
for u in (1, 2, 3):
    S1 *= 1 - h1[u]
assert S1 == Fr(18, 35) and 1 - S1 == Fr(17, 35) and sum(q[u, 1] for u in (1, 2, 3)) == Fr(2, 5)
# ---------- 演習 B1 ----------
# λ1=0.1 一定、λ2 は [0,a] で 0、その後 0.2
a_, t_ = 2.0, 5.0
F1b = (1 - exp(-0.1 * a_)) + exp(-0.1 * a_) / 3 * (1 - exp(-0.3 * (t_ - a_)))
num = simpson(lambda s: 0.1 * exp(-0.1 * s), 0, a_) + simpson(lambda s: 0.1 * exp(-0.1 * a_ - 0.3 * (s - a_)), a_, t_)
close(F1b, num, 1e-9)
# ---------- 演習 B2（IPCW） ----------
S_c, G = Fr(1), Fr(1)
tot = Fr(0)
n = len(a2)
for u in sorted({u for u, _ in a2}):
    Y = sum(1 for s, _ in a2 if s >= u)
    d = sum(1 for s, e in a2 if s == u and e)
    d1 = sum(1 for s, e in a2 if s == u and e == 1)
    c = sum(1 for s, e in a2 if s == u and not e)
    tot += Fr(d1, n) / G if d1 else 0
    if c:
        G *= 1 - Fr(c, Y - d)
assert tot == Fr(10, 21)
# ---------- 演習 B4（グンベル型） ----------
aa, bb, cc = 0.1, 0.2, 0.02
assert 0 <= cc <= aa * bb + 1e-15
obs = simpson(lambda s: (aa + cc * s) * exp(-(aa + bb) * s - cc * s * s), 0, 5)
ind = simpson(lambda s: (aa + cc * s) * exp(-(aa * s + cc * s * s / 2)) * exp(-(bb * s + cc * s * s / 2)), 0, 5)
close(obs, ind, 1e-10)
# ---------- 演習 B5 ----------
close(0.5 * (1 - exp(-0.2 * 5)), 0.3161, 5e-4)
# ---------- 演習 C3 ----------
pp = 0.5
for s in (0.3, 1.0, 2.5):
    y = (1 - pp) * exp(-s) + pp * exp(-2 * s)
    Sx = 1 / ((1 - pp) * exp(s) + pp)
    Gx = (1 - pp + pp * exp(-s)) ** 2
    close(Sx * Gx, y, 1e-12)
close(2 / (math.e + 1), 0.5379); close(exp(-1), 0.3679)

# ---------- 演習 C3 の補足：共通の跳びがあっても (I) をみたす模型で観測分布を作れる ----------
obs = {(1, 1): Fr(3, 20), (1, 2): Fr(1, 10), (1, 0): Fr(1, 5), (2, 1): Fr(1, 4), (2, 2): Fr(1, 20), (2, 0): Fr(3, 20),
       (3, 0): Fr(1, 10)}
assert sum(obs.values()) == 1
Sp = Gp = Fr(1)
for s in (1, 2, 3):
    y = sum(v for (u, _), v in obs.items() if u >= s)
    a_ev = obs.get((s, 1), 0) + obs.get((s, 2), 0)
    b_c = obs.get((s, 0), 0)
    assert Sp * Gp == y
    for k in (1, 2):
        assert Sp * Gp * (obs.get((s, k), 0) / y) == obs.get((s, k), 0)
    hc = b_c / (y - a_ev) if y > a_ev else Fr(0)
    assert Gp * Sp * (1 - a_ev / y) * hc == b_c
    Sp *= 1 - a_ev / y
    Gp *= 1 - hc
assert Sp * Gp == 0


# ---------- 演習 D1：θ→∞ の極限と近づき方 ----------
def p_dep(theta, pieces):
    """pieces: [(長さ, λ1, λ2)]。P(U1<=t)。指数は対数で扱う。"""
    L, terms = 0.0, []
    for h, a1, a2 in pieces:
        s = a1 + a2
        if a1 > 0:
            terms.append(theta * (L + s * h) + log(a1 / s / theta) + log(-math.expm1(-theta * s * h)))
        L += s * h
    m = max(terms)
    lh = m + log(sum(exp(x - m) for x in terms))
    z = log(theta) + lh
    return 1 - exp(-(z + math.log1p(exp(-z))) / theta)


close(p_dep(1e5, [(2, 0.1, 0.2), (3, 0, 0.2)]), 1 - exp(-0.6), 1e-3)   # 極限は F(s*)、s*=2
gap = (1 - exp(-1.5)) - p_dep(1e3, [(5, 0.1, 0.2)])
close(gap * 1e3, exp(-1.5) * log(3), 2e-3)

# ---------- 例題（連続と跳びの混合） ----------
F1m = (1 - exp(-0.5)) + 0.6 * (exp(-0.5) - exp(-1))
F2m, Sm_ = 0.4 * exp(-0.5), 0.6 * exp(-1)
close(F1m + F2m + Sm_, 1.0, 1e-12); close(F1m, 0.537); close(F2m, 0.243); close(Sm_, 0.221)
close(0.4 * 0.6 * exp(-0.5), 0.146); close(1 - exp(-1), 0.632)

# ---------- mgus2 ----------
rs = os.environ.get("RSCRIPT") or shutil.which("Rscript")
if not rs:
    cand = sorted(glob.glob(os.path.join(os.environ.get("ProgramFiles", ""), "R", "*", "bin", "Rscript.exe")))
    rs = cand[-1] if cand else None
if rs:
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "m.csv").replace("\\", "/")
        code = ('suppressMessages(library(survival)); m<-survival::mgus2; '
                't<-ifelse(m$pstat==0,m$futime,m$ptime); e<-ifelse(m$pstat==0,2*m$death,1); '
                f'write.csv(data.frame(t=t,e=e),"{csv}",row.names=FALSE)')
        subprocess.run([rs, "-e", code], check=True, capture_output=True)
        with open(csv, encoding="utf-8") as fh:
            next(fh)
            md = [(float(a1), int(a2_)) for a1, a2_ in (line.strip().split(",") for line in fh)]
    assert len(md) == 1384
    d1n = sum(1 for _, e in md if e == 1)
    d2n = sum(1 for _, e in md if e == 2)
    print("mgus2: n=1384, 進行", d1n, " 進行前の死亡", d2n)
    ev = sorted({u for u, e in md if e})
    S, F, km = 1.0, {1: 0.0, 2: 0.0}, 1.0
    res, targets = {}, [120, 240, 360]
    for u in ev + [float("inf")]:
        while targets and u > targets[0]:
            res[targets.pop(0)] = (F[1], F[2], 1 - km)
        if u == float("inf"):
            break
        nn = sum(1 for s, _ in md if s >= u)
        d1 = sum(1 for s, e in md if s == u and e == 1)
        d2 = sum(1 for s, e in md if s == u and e == 2)
        F[1] += S * d1 / nn
        F[2] += S * d2 / nn
        S *= 1 - (d1 + d2) / nn
        km *= 1 - d1 / nn
    for m_, want in {120: (0.0637, 0.5318, 0.0952), 240: (0.0998, 0.7240, 0.2096), 360: (0.1340, 0.7842, 0.4248)}.items():
        print("   %d か月: F1=%.4f F2=%.4f 1-KM1=%.4f" % ((m_,) + res[m_]))
        for got, w in zip(res[m_], want):
            close(got, w)
    assert d1n == 115
else:
    print("Rscript がないので mgus2 の確認は飛ばした")

print("check_ch01: すべて一致")
