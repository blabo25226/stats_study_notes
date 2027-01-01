"""第5章（分子モーター）の数値・反例・恒等式の検算。不一致なら非0で終わる。

本文の閉じた式は、傾けた行列の固有値（大偏差の生成関数）、打ち切った連鎖の定常解、差分法、
直接の和など別の方法でも同じ値になることを確かめる。図と表の数値は原稿 parts/ch05.tex から読み取る。
"""
import math
import pathlib
import re

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.stats import poisson

TEX = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch05.tex").read_text(encoding="utf-8")
rng = np.random.default_rng(5)
KT, D8 = 4.14, 8.0


def close(a, b, tol=1e-6, rel=True):
    scale = max(abs(b), 1e-300) if rel else 1.0
    assert abs(a - b) <= tol * scale, (a, b)


# ---------- 別の方法：傾けた行列の最大固有値 lambda(s) の1階、2階の微分 ----------
def cumulants(n, channels, h=1e-4):
    """channels: (from, to, rate, weight)。(速度, 分散の速度) を返す。"""
    def lam(s):
        M = np.zeros((n, n))
        for a, b, w, c in channels:
            M[a, b] += w * math.exp(s * c)
            M[a, a] -= w
        ev = np.linalg.eigvals(M)
        return ev[np.argmax(ev.real)].real
    return (lam(h) - lam(-h)) / (2 * h), (lam(h) - 2 * lam(0) + lam(-h)) / h**2


def poisson_eq(n, channels):
    """定理5.9の式をそのまま連立1次方程式で解く。"""
    Q = np.zeros((n, n))
    a = np.zeros(n)
    for x, y, w, c in channels:
        Q[x, y] += w
        Q[x, x] -= w
        a[x] += w * c
    A = np.vstack([Q.T, np.ones(n)])
    pi = np.linalg.lstsq(A, np.r_[np.zeros(n), 1], rcond=None)[0]
    v = pi @ a
    h = np.linalg.lstsq(Q, v - a, rcond=None)[0]
    assert np.allclose(Q @ h, v - a)
    s2 = sum(pi[x] * w * (c + h[y] - h[x]) ** 2 for x, y, w, c in channels)
    return v, s2


def U(lo=0.3, hi=5.0):
    return float(rng.uniform(lo, hi))


# 定理5.9：乱数で作った連鎖（自己ループと並行する経路を含む）
for _ in range(30):
    n = int(rng.integers(2, 5))
    ch = [(i, (i + 1) % n, U(), float(rng.integers(-2, 3))) for i in range(n)]
    ch += [(int(rng.integers(n)), int(rng.integers(n)), U(), float(rng.integers(-2, 3))) for _ in range(3)]
    v1, s1 = poisson_eq(n, ch)
    v2, s2 = cumulants(n, ch)
    close(v1, v2, 1e-5, rel=False)
    close(s1, s2, 1e-4, rel=False)

# 定理5.1：和の公式と、2つのポアソン分布の畳み込み、平均と分散、系5.2
kp, km, t = 3.0, 1.2, 1.7
ns = np.arange(-40, 41)
j = np.arange(0, 80)
pmf = np.array([np.sum(poisson.pmf(n + j[j >= -n], kp * t) * poisson.pmf(j[j >= -n], km * t)) for n in ns])
full = np.convolve(poisson.pmf(j, kp * t), poisson.pmf(j, km * t)[::-1])[79 - 40:79 + 41]
assert np.allclose(pmf, full)
close(pmf.sum(), 1, 1e-9)
close((ns * pmf).sum(), (kp - km) * t, 1e-8)
close((ns**2 * pmf).sum() - (ns * pmf).sum() ** 2, (kp + km) * t, 1e-8)
for n in range(1, 8):
    close(pmf[40 + n] / pmf[40 - n], (kp / km) ** n, 1e-8)

# 例題5.1
close(8 * 95, 760)
close(64 * 105 / 2, 3360)
assert round(math.sqrt(2 * 3360)) == 82

# 反例5.3：率 k, 3k を交互に。分散は平均の率の1状態模型の 5/4 倍
k = 1.3
v, s2 = cumulants(2, [(0, 1, k, 1), (1, 0, 3 * k, 1)])
close(v, 1.5 * k, 1e-6)
close(s2 / v, 1.25, 1e-5)

# 命題5.5、反例5.6
def vel(f, th, m=20.0):
    return math.exp(-th * f) - math.exp(-m + (1 - th) * f)


for th in (0, 0.3, 1):
    xs = [vel(f, th) for f in np.linspace(-3, 25, 400)]
    assert all(a > b for a, b in zip(xs, xs[1:]))
for f in (21.0, 25.0):
    close(vel(f, 2), math.exp(-f) * (math.exp(-f) - math.exp(-20)), 1e-9)
    assert vel(f, 2) < 0
g = np.linspace(20.01, 30, 2000)
back = np.array([-vel(f, 2) for f in g])
assert 0 < back.argmax() < len(g) - 1  # 増えてから減る

# 図5.4の座標を原稿から読み取る
block = TEX[: TEX.index("\\label{fig:05-vF}")]
block = block[block.rindex("\\begin{axis}"):]
lines = [ln for ln in block.splitlines() if "coordinates {" in ln]
assert len(lines) == 3
for th, ln in zip((0, 0.5, 1), lines):
    pts = [(float(a), float(b)) for a, b in re.findall(r"\(([-\d.]+),([-\d.]+)\)", ln)]
    assert len(pts) == 22 and [p[0] for p in pts] == [0.5 * i for i in range(22)]
    for F, y in pts:
        close(y, vel(F * D8 / KT, th), 5.1e-5, rel=False)
close(20 * KT / D8, 10.35, 1e-9)

# 本文の力と仕事
close(20 * KT, 82.8)
close(6 * 8 / KT, 11.59, 1e-3)
assert round(100 * 48 / 82.8) == 58
close(20 * KT / (2 * math.pi / 3), 39.5, 2e-3)

# 定理5.8：空回りのある模型の定常解を行列で解き、v の零点を二分法で
from scipy.optimize import brentq

for _ in range(50):
    ap, am, qp, s0 = U(), U(), U(), U()
    m, th = float(rng.uniform(0.5, 6)), float(rng.uniform(-1, 2))

    def channels(f):
        splus = s0 * math.exp(-th * f)
        sminus = ap * splus * math.exp(-(m - f)) / am
        qm = ap * qp * math.exp(-m) / am
        return [(0, 1, ap, 0), (1, 0, am, 0), (1, 0, splus, 1), (0, 1, sminus, -1), (1, 0, qp, 0), (0, 1, qm, 0)]

    fs = brentq(lambda f: poisson_eq(2, channels(f))[0], -2, m + 2, xtol=1e-13)
    u = qp / am
    close(math.exp(fs), (math.exp(m) + u) / (1 + u), 1e-8)
    assert 0 < fs < m
    # ATP の分解（結合-離脱の正味）。重みを付け替えて同じ模型を解く
    ch = channels(fs)
    atp = [(0, 1, ch[0][2], 1), (1, 0, ch[1][2], -1)] + [(a, b, w, 0) for a, b, w, _ in ch[2:]]
    jatp = poisson_eq(2, atp)[0]
    assert jatp > 0
    p0 = (am + ch[2][2] + qp) / sum(c[2] for c in ch)
    close(jatp, p0 * (qp * ap / am) * (1 - math.exp(-m)) / (1 + u), 1e-8)

# 例題5.2、演習5.8
m, u = 20, math.exp(10)
fs = math.log((math.exp(m) + u) / (1 + u))
close(fs, 10.0, 1e-4)
close(10 * KT / 8, 5.175)
assert round(math.exp(10)) == 22026

# 定理5.10：不可逆 n 段
for _ in range(20):
    n = int(rng.integers(2, 7))
    ks = [U() for _ in range(n)]
    v, s2 = cumulants(n, [(i, (i + 1) % n, ks[i], 1 if i == n - 1 else 0) for i in range(n)])
    tau = np.array([1 / x for x in ks])
    close(v, 1 / tau.sum(), 1e-5)
    close(s2 / v, (tau**2).sum() / tau.sum() ** 2, 1e-4)
    assert s2 / v >= 1 / n - 1e-4

# 命題5.11 と演習5.5
for km1 in (0.0, 0.7, 5.0):
    k2 = 2.0
    a = km1 + k2
    for w in (0.01, a, 3.0, 100.0):
        v, s2 = cumulants(2, [(0, 1, w, 0), (1, 0, km1, 0), (1, 0, k2, 1)])
        S = w + km1 + k2
        close(v, w * k2 / S, 1e-6)
        close(s2 / v, 1 - 2 * w * k2 / S**2, 1e-4)
        assert 1 - 2 * w * k2 / S**2 >= 1 - k2 / (2 * a) - 1e-12

# 停止のある歩み（式 eq:05-pause）
for _ in range(10):
    k, a, b = U(), U(), U()
    v, s2 = cumulants(2, [(0, 0, k, 1), (0, 1, a, 0), (1, 0, b, 0)])
    close(v, k * b / (a + b), 1e-5)
    close(s2 / v, 1 + 2 * k * a / (a + b) ** 2, 1e-4)

# 命題5.12（1サイクルの下限）と演習5.10
def unicycle(n, wp, wm):
    ch = []
    for i in range(n * 2):  # 2周ぶんの輪にする（n=1でも行き元と行き先が違う）
        ch.append((i, (i + 1) % (2 * n), wp[i % n], 1 / n))
        ch.append(((i + 1) % (2 * n), i, wm[i % n], -1 / n))
    return poisson_eq(2 * n, ch)


for _ in range(3000):
    n = int(rng.integers(1, 6))
    wp = 10 ** rng.uniform(-1.5, 1.5, n)
    wm = 10 ** rng.uniform(-1.5, 1.5, n)
    A = float(np.log(wp / wm).sum())
    if A <= 0.05:
        continue
    v, s2 = unicycle(n, wp, wm)
    assert v > 0 and s2 / v >= 2 / A - 1e-9, (n, A, s2 / v)
for _ in range(2000):
    a, b, a2, b2 = 10 ** rng.uniform(-2, 2, 4)
    if a * b <= a2 * b2 * 1.01:
        continue
    ch = [(0, 1, a, 0), (1, 0, a2, 0), (1, 0, b, 1), (0, 1, b2, -1)]
    v, s2 = poisson_eq(2, ch)
    S = a + b + a2 + b2
    close(v, (a * b - a2 * b2) / S, 1e-7)
    close(s2, (a * b + a2 * b2 - 2 * v**2) / S, 1e-7)
    A = math.log(a * b / (a2 * b2))
    assert s2 / v >= 0.5 / math.tanh(A / 4) - 1e-9
    assert 0.5 / math.tanh(A / 4) >= max(0.5, 2 / A)

# 表5.2
rows = re.findall(r"^(\S.*?) & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ \\\\$",
                  TEX[TEX.index("\\label{tab:05-tur}"):TEX.index("\\label{sec:05-ratchet}")], re.M)
assert len(rows) == 3
for F, A, r, low, ratio in rows:
    A = float(A)
    close(float(r), 1 / math.tanh(A / 2), 5e-4)
    close(float(low), 2 / A, 3e-3)
    close(float(ratio), (A / 2) / math.tanh(A / 2), 1e-2)
close(20 - 6 * 8 / KT, 8.41, 1e-3)
close(18 * KT / 8, 9.315, 1e-4)


# 重合ラチェット：格子の模型を打ち切った連鎖の定常解と比べる
def lattice(f, bm, w, u, N=200):
    bp = bm * math.exp(-f)
    assert bp + u < bm + w
    Q = np.zeros((N, N))
    for j in range(N - 1):
        Q[j, j + 1] += bp + u
        Q[j + 1, j] += bm + w
    np.fill_diagonal(Q, -Q.sum(axis=1))
    A = np.vstack([Q.T, np.ones(N)])
    p = np.linalg.lstsq(A, np.r_[np.zeros(N), 1], rcond=None)[0]
    return w * p[1:].sum() - u, bp - bm * p[1:].sum()


for f, bm, w, u in [(0.3, 10, 2, 1), (1.0, 3, 1, 0), (math.log(2), 50, 2, 1), (math.log(1.5), 20, 2, 1)]:
    v1, v2 = lattice(f, bm, w, u)
    vth = (w * math.exp(-f) - u) / (1 + w / bm)
    close(v1, vth, 1e-8, rel=False)
    close(v2, vth, 1e-8, rel=False)
close((2 * 2 / 3 - 1) / 1.1, 0.303, 1e-3)  # 演習5.11(3)、u=1
close(2 / 3 * 20, 13.33, 1e-3)


# 連続の模型：隙間の定常密度を差分法で解く（d=1, k_BT=1）
def ratchet(f, K, koff, D, m=200, full=False):
    h = 1.0 / m
    L = max(12, 40 / f)
    n = int(L / h)
    up = D / h**2 * math.exp(-f * h / 2)
    down = D / h**2 * math.exp(f * h / 2)
    r, c, val = [], [], []

    def add(i, j, w):
        r.extend([i, i])
        c.extend([i, j])
        val.extend([-w, w])

    for i in range(n):
        if i + 1 < n:
            add(i, i + 1, up)
        if i > 0:
            add(i, i - 1, down)
        if i >= m:
            add(i, i - m, K)
        if i + m < n and koff > 0:
            add(i, i + m, koff)
    Q = sp.csr_matrix((val, (r, c)), shape=(n, n))
    A = Q.T.tolil()
    A[0, :] = 1
    b = np.zeros(n)
    b[0] = 1
    p = spsolve(A.tocsc(), b)
    return (p, h, n) if full else p[m:].sum()


tab = TEX[TEX.index("\\label{tab:05-ratchet}"):]
tab = tab[: tab.index("\\end{table}")]
rows = re.findall(r"^\$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ & \$([\d.]+)\$ \\\\$", tab, re.M)
assert len(rows) == 3
for eps, *cells in rows:
    for f, cell in zip((0.3, 1.0, 3.0), cells):
        close(float(cell), ratchet(f, 1.0, 0.0, 1 / float(eps)) / math.exp(-f), 5.1e-4, rel=False)
# 失速の力は拡散の速さによらない
for D in (0.3, 1.0, 20.0):
    f = math.log(5.0)
    P = ratchet(f, 5.0, 1.0, D)
    close(5.0 * P - 1.0, 0.0, 1e-4, rel=False)
    # ほかの力では 0 でなく、力を増すと v は減る
    assert 5.0 * ratchet(0.5 * f, 5.0, 1.0, D) - 1.0 > 0 > 5.0 * ratchet(1.3 * f, 5.0, 1.0, D) - 1.0

# 命題の恒等式 (eq:05-hine)：D∫p psi'^2 + u∫pi (e^a-e^b)(a-b) = v Delta / d（d=1, k_BT=1）
for D in (0.3, 2.0):
    for f in (0.5, 2.5):
        K, koff, m = 5.0, 1.0, 400
        prob, h, n = ratchet(f, K, koff, D, m=m, full=True)
        y = h * np.arange(n)
        ok = prob > 1e-12
        psi = np.log(prob[ok] / h) + f * y[ok]
        dens = prob[ok] / h
        dpsi = np.diff(psi) / h
        t1 = D * np.sum((dens[1:] + dens[:-1]) / 2 * dpsi**2) * h
        Delta = math.log(K / koff) - f
        a = psi[m:] + Delta
        b = psi[: a.size]
        t2 = koff * np.sum(np.exp(-f * y[ok][: a.size]) * (np.exp(a) - np.exp(b)) * (a - b)) * h
        v = K * prob[m:].sum() - koff
        assert v * Delta >= 0
        close(t1 + t2, v * Delta, 2e-2)

# 反例 (i)：n 段階の可逆なサイクル
for n, pf, qb in [(5, 1.02, 1.0), (3, 2.0, 0.5)]:
    ch = []
    for i in range(n):
        ch += [(i, (i + 1) % n, pf, 1 if i == n - 1 else 0), ((i + 1) % n, i, qb, -1 if i == n - 1 else 0)]
    v, s2 = cumulants(n, ch)
    close(s2 / v, 1 / math.tanh(math.log(pf / qb) / 2) / n, 1e-3)
close(1 / math.tanh(math.log(1.02) / 2) / 5, 20.2, 1e-2)

# 演習 B4
m, u = 16, math.exp(8)
close(math.log((math.exp(m) + u) / (1 + u)), 8.0, 1e-9)
close(8 * KT / 8, 4.14)

# 演習 D1：J = (K-C) g(x) から m が一意に決まる
for _ in range(20):
    al, ga, m, f = U(), U(), float(rng.uniform(0.5, 5)), float(rng.uniform(-2, 4))
    K, C = al + ga, al * math.exp(-m) + ga
    J = al * (1 - math.exp(f - m))
    x = brentq(lambda x: (K - C) * (1 - math.exp(f) * x) / (1 - x) - J, 1e-9, 1 - 1e-9, xtol=1e-14)
    close(x, math.exp(-m), 1e-6)

# 例題5.3、演習の数値
close(KT * 2.303 / 2.7, 3.5, 1e-2)
close(math.log(10), 2.303, 1e-3)
close(20 * KT / 8, 10.35)
close(5.175 * 8 / KT, 10.0)
close(64 * 120 / 2, 3840)
assert round(math.sqrt(3840)) == 62
tau = np.array([0.01, 0.005, 0.005])
close((tau**2).sum() / tau.sum() ** 2, 0.375)
close(0.375 * 400 * 8 / 2, 600)
close(KT * math.log(100) / 2.7, 7.1, 1e-2)
close(16 + 2.07 * 8 / KT, 20.0)
close((6.21 - 2.07) * 8 / KT, 8.0)

print("check_ch05: all passed")
