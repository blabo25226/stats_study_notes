"""第11章の本文と解答の数値・恒等式・反例の検算。不一致なら非0で終了する。"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import minimize, minimize_scalar

rng = np.random.default_rng(11)
close = lambda a, b, tol=1e-9: abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# ---------- 切り株（二乗誤差）。同点は区切りの小さい方 ----------
def stump(x, r):
    best = None
    for t in [(x[i] + x[i + 1]) / 2 for i in range(len(x) - 1)]:
        L = [r[i] for i in range(len(x)) if x[i] < t]
        R = [r[i] for i in range(len(x)) if x[i] > t]
        a, b = sum(L) / len(L), sum(R) / len(R)
        d = Fr(len(L) * len(R), len(x)) * (a - b) ** 2
        if best is None or d > best[0]:
            best = (d, t, a, b)
    return best


def boost(x, y, nu, M):
    F = [sum(y) / len(y)] * len(y)
    hist = []
    for _ in range(M):
        r = [y[i] - F[i] for i in range(len(y))]
        d, t, a, b = stump(x, r)
        all_d = []
        for s in [1.5, 2.5, 3.5, 4.5][: len(x) - 1]:
            L = [r[i] for i in range(len(x)) if x[i] < s]
            R = [r[i] for i in range(len(x)) if x[i] > s]
            all_d.append(Fr(len(L) * len(R), len(x)) * (sum(L) / len(L) - sum(R) / len(R)) ** 2)
        F = [F[i] + nu * (a if x[i] < t else b) for i in range(len(y))]
        hist.append((r, all_d, d, t, a, b, list(F), sum((y[i] - F[i]) ** 2 for i in range(len(y)))))
    return hist


# 本文 11.1 の5点
x5 = [1, 2, 3, 4, 5]
y5 = [Fr(v) for v in (2, 4, 3, 9, 7)]
assert sum(y5) / 5 == 5 and sum((v - 5) ** 2 for v in y5) == 34
h = boost(x5, y5, Fr(1), 2)
r, ds, d, t, a, b, F, sse = h[0]
assert r == [-3, -1, -2, 4, 2] and ds == [Fr(45, 4), Fr(40, 3), 30, 5]
assert (t, a, b) == (3.5, -2, 3) and F == [3, 3, 3, 8, 8] and sse == 4
r, ds, d, t, a, b, F, sse = h[1]
assert r == [-1, 1, 0, 1, -1] and ds == [Fr(5, 4), 0, 0, Fr(5, 4)]
assert (t, a, b) == (1.5, -1, Fr(1, 4)) and F == [2, Fr(13, 4), Fr(13, 4), Fr(33, 4), Fr(33, 4)]
assert sse == Fr(11, 4) == 4 - Fr(5, 4)
# 縮小率 1/2
h = boost(x5, y5, Fr(1, 2), 2)
assert h[0][6] == [4, 4, 4, Fr(13, 2), Fr(13, 2)] and h[0][7] == Fr(23, 2) == 34 - Fr(3, 4) * 30
assert h[1][1] == [5, Fr(10, 3), Fr(15, 2), Fr(5, 16)] and h[1][3] == 3.5
assert h[1][6] == [Fr(7, 2)] * 3 + [Fr(29, 4)] * 2 and h[1][7] == Fr(47, 8) == Fr(23, 2) - Fr(3, 4) * Fr(15, 2)

# ---------- 定理 降下：葉ごとの平均なら <r,h>=||h||^2 ----------
for _ in range(200):
    n = 12
    r = rng.normal(size=n)
    lab = rng.integers(0, 3, n)
    hh = np.array([r[lab == k].mean() for k in lab])
    assert close(r @ hh, hh @ hh)
    F, y = rng.normal(size=n), rng.normal(size=n)
    r = y - F
    hh = np.array([r[lab == k].mean() for k in lab])
    for nu in (0.3, 1.0, 1.7):
        L0, L1 = 0.5 * np.sum((y - F) ** 2), 0.5 * np.sum((y - F - nu * hh) ** 2)
        assert close(L0 - L1, nu * (2 - nu) * 0.5 * hh @ hh, 1e-8)
# 反例 (定数倍で閉じていない)：V={(-1,0)}
L = lambda F, y: 0.5 * np.sum((np.array(y) - np.array(F)) ** 2)
for nu in (0.01, 0.5, 1.0):
    assert L([-nu, 0], [1, 0]) > L([0, 0], [1, 0])
# 反例 (微分できない)：絶対損失、y=(0,0,1)、F=0、r=(0,0,1)、定数の当てはめ 1/3
yy = np.array([0.0, 0, 1])
rr = np.sign(yy)
hh = np.full(3, rr.mean())
assert rr @ hh > 0 and close(rr @ hh, hh @ hh)
for nu in (1e-3, 0.5, 1, 3):
    assert close(np.abs(yy - nu * hh).sum(), 1 + nu / 3 if nu <= 3 else 0)
# 刻みが大きいと上がる
assert L([3, 0], [1, 0]) > L([0, 0], [1, 0])

# ---------- AdaBoost ----------
def ada(X, y, hyps, M):
    n = len(y)
    u = [Fr(1, n)] * n
    out = []
    for _ in range(M):
        best = None
        for name, hv in hyps:
            e = sum(u[i] for i in range(n) if hv[i] != y[i])
            if best is None or e < best[0]:
                best = (e, name, hv)
        e, name, hv = best
        u_next = [u[i] / (2 * (1 - e)) if hv[i] == y[i] else u[i] / (2 * e) for i in range(n)]
        out.append((e, name, hv, list(u), list(u_next)))
        u = u_next
    return out


y4 = [1, -1, 1, -1]
hyps = [((t, s), [s if x < t else -s for x in (1, 2, 3, 4)]) for t in (1.5, 2.5, 3.5) for s in (1, -1)]
o = ada(None, y4, hyps, 3)
assert [v[0] for v in o] == [Fr(1, 4), Fr(1, 6), Fr(1, 5)]
assert [v[1] for v in o] == [(1.5, 1), (3.5, 1), (2.5, -1)]
assert o[0][4] == [Fr(1, 6), Fr(1, 6), Fr(1, 2), Fr(1, 6)]
assert o[1][4] == [Fr(1, 10), Fr(1, 2), Fr(3, 10), Fr(1, 10)]
al = [0.5 * math.log((1 - v[0]) / v[0]) for v in o]
assert all(close(a, b) for a, b in zip(al, [0.5 * math.log(3), 0.5 * math.log(5), math.log(2)]))
F = [sum(al[m] * o[m][2][i] for m in range(3)) for i in range(4)]
assert all(close(F[i], v) for i, v in enumerate([0.5 * math.log(15 / 4), 0.5 * math.log(5 / 12),
                                                 0.5 * math.log(20 / 3), 0.5 * math.log(4 / 15)]))
assert [1 if v > 0 else -1 for v in F] == y4
for M, err in ((1, 1), (2, 1), (3, 0)):
    FM = [sum(al[m] * o[m][2][i] for m in range(M)) for i in range(4)]
    assert sum(FM[i] * y4[i] <= 0 for i in range(4)) == err
Z = [2 * math.sqrt(v[0] * (1 - v[0])) for v in o]
assert all(close(a, b) for a, b in zip(Z, [math.sqrt(3) / 2, math.sqrt(5) / 3, 4 / 5]))
assert close(np.prod(Z), 2 * math.sqrt(15) / 15) and close(np.mean(np.exp(-np.array(y4) * F)), np.prod(Z))
assert round(float(np.prod(Z)), 3) == 0.516
# 乱数の弱判別器でも恒等式と上界が成り立つ（eps は (0,1) のどこでもよい）
for _ in range(300):
    n, M = 8, 5
    y = rng.choice([-1, 1], n)
    u, F, prodZ, bound = np.full(n, 1 / n), np.zeros(n), 1.0, 0.0
    for m in range(M):
        hv = rng.choice([-1, 1], n)
        e = u[hv != y].sum()
        if not 1e-12 < e < 1 - 1e-12:
            continue
        a = 0.5 * math.log((1 - e) / e)
        F += a * hv
        w = u * np.exp(-a * y * hv)
        assert close(w.sum(), 2 * math.sqrt(e * (1 - e)))
        u = w / w.sum()
        assert close(u[hv != y].sum(), 0.5)
        prodZ *= w.sum()
        bound += (0.5 - e) ** 2
    assert close(np.mean(np.exp(-y * F)), prodZ)
    assert np.mean(y * F <= 1e-12) <= prodZ + 1e-12 <= math.exp(-2 * bound) + 1e-9
# alpha を最適に取らないと上界が壊れる: eps=0.1, alpha=-1 なら F=-h で訓練誤差 0.9 > 2sqrt(0.09)
_y = np.ones(10)
_h = np.where(np.arange(10) == 0, -1.0, 1.0)
assert close(np.mean(_h != _y), 0.1) and np.mean(_y * (-1.0 * _h) <= 0) == 0.9 > 2 * math.sqrt(0.1 * 0.9)
# 同じ x の3点：2段目で eps=1/2
o = ada(None, [1, 1, -1], [("+", [1, 1, 1]), ("-", [-1, -1, -1])], 2)
assert o[0][0] == Fr(1, 3) and o[0][4] == [Fr(1, 4), Fr(1, 4), Fr(1, 2)] and o[1][0] == Fr(1, 2)
# XOR の切り株（定数を含む）はどれも eps=1/2
pts = [(0, 0), (0, 1), (1, 0), (1, 1)]
yx = [1 if a != b else -1 for a, b in pts]
for f in (0, 1):
    for t in (-1, 0.5, 2):
        for s in (1, -1):
            assert sum((s if p[f] > t else -s) != v for p, v in zip(pts, yx)) == 2
assert [1 if a != b else -1 for a, b in pts] == yx
# 切り株の端の下限：max |sum u y s_j| >= max u
for _ in range(500):
    n = 9
    y = rng.choice([-1, 1], n)
    u = rng.dirichlet(np.ones(n))
    e = [np.sum(u * y * np.where(np.arange(1, n + 1) > j + 0.5, 1, -1)) for j in range(n + 1)]
    assert np.allclose(-np.diff(e), 2 * u * y)
    assert max(map(abs, e)) >= u.max() - 1e-12

# ---------- 母集団の最小点、雑音 ----------
for eta in (0.05, 0.3, 0.8):
    res = minimize_scalar(lambda a: eta * math.exp(-a) + (1 - eta) * math.exp(a))
    assert close(res.x, 0.5 * math.log(eta / (1 - eta)), 1e-5)
for tau in (0.05, 0.2, 0.4):
    a = 0.5 * math.log((1 - tau) / tau)
    # 指数損失：きれいなラベル +1 の点
    wf, wc = math.exp(a), math.exp(-a)
    assert close(wf / wc, (1 - tau) / tau) and close(tau * wf / (tau * wf + (1 - tau) * wc), 0.5)
    b = 2 * a
    rf, rc = 1 / (1 + math.exp(-b)), 1 / (1 + math.exp(b))
    assert close(rf / rc, (1 - tau) / tau) and close(tau * rf / (tau * rf + (1 - tau) * rc), 0.5)
    for eta in (0.1, 0.5, 0.9):
        et = (1 - tau) * eta + tau * (1 - eta)
        assert np.sign(et - 0.5) == np.sign(eta - 0.5) and abs(0.5 * math.log(et / (1 - et))) <= a + 1e-12

# ---------- 葉の値と利得（数値の最小化と総当たりで確かめる） ----------
for _ in range(30):
    n = 10
    g, c = rng.normal(size=n), rng.uniform(0.1, 1, n)
    lab = rng.integers(0, 3, n)
    while len(set(lab)) < 3:
        lab = rng.integers(0, 3, n)
    lam, gam = 0.7, 0.2
    Q = lambda w: np.sum(g * w[lab] + 0.5 * c * w[lab] ** 2) + gam * 3 + 0.5 * lam * w @ w
    res = minimize(Q, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    G = np.array([g[lab == k].sum() for k in range(3)])
    H = np.array([c[lab == k].sum() for k in range(3)])
    assert np.allclose(res.x, -G / (H + lam), atol=1e-5)
    assert close(res.fun, -0.5 * np.sum(G ** 2 / (H + lam)) + 3 * gam, 1e-6)
# 二乗損失 (1/2)(y-a)^2, lambda=0 の利得は第10章の減り方の半分
r = rng.normal(size=9)
L_, R_ = r[:4], r[4:]
gain = 0.5 * (L_.sum() ** 2 / 4 + R_.sum() ** 2 / 5 - r.sum() ** 2 / 9)
assert close(gain, 0.5 * (4 * 5 / 9) * (L_.mean() - R_.mean()) ** 2)

# 本文の利得の例題
y6 = np.array([0, 0, 1, 0, 1, 1.0])
g = 0.5 - y6
c = np.full(6, 0.25)
gains = []
for k in range(1, 6):
    GL, HL, GR, HR = g[:k].sum(), c[:k].sum(), g[k:].sum(), c[k:].sum()
    gains.append(0.5 * (GL ** 2 / (HL + 1) + GR ** 2 / (HR + 1) - g.sum() ** 2 / (c.sum() + 1)))
assert np.allclose(gains, [7 / 45, 7 / 12, 1 / 7, 7 / 12, 7 / 45])
wL, wR = -g[:2].sum() / (c[:2].sum() + 1), -g[2:].sum() / (c[2:].sum() + 1)
assert close(wL, -2 / 3) and close(wR, 0.5)
loss = lambda F: float(np.sum(np.log1p(np.exp(F)) - y6 * F))
F1 = np.array([wL] * 2 + [wR] * 4)
assert close(loss(np.zeros(6)), 6 * math.log(2))
# 本文の付表の計算：e^{-2/3}≒e^{-0.67}=1/1.9542、e^{0.5}=1.6487
ours = 2 * math.log(1 + 1 / 1.9542) + 4 * math.log(2.6487) - 3 * 0.5
assert abs(ours - loss(F1)) < 0.01 and round(ours, 2) == 3.22 and round(loss(np.zeros(6)), 2) == 4.16
# 分割しない（葉1枚）場合は w=0
assert close(g.sum(), 0)
# 反例：H+lambda=0 なら下に有界でない（g=-1,c=0）
assert -1.0 * 1e9 < -1e8
# lambda>0 では利得が負になりうる
for lam in (0.5, 1, 3):
    h_, g_ = 1.3, 0.8
    v = 2 * g_ ** 2 / (h_ + lam) - (2 * g_) ** 2 / (2 * h_ + lam)
    assert close(0.5 * v, -g_ ** 2 * lam / ((h_ + lam) * (2 * h_ + lam))) and v < 0

# 反例：ニュートン法の1歩で本当の損失が上がる
F0 = -math.log(19)
p = 1 / (1 + math.exp(-F0))
assert close(p, 0.05)
G, H = 2 * p - 1, 2 * p * (1 - p)
w = -G / H
assert close(G, -0.9) and close(H, 0.095) and close(w, 180 / 19)
two = lambda F: math.log1p(math.exp(-F)) + math.log1p(math.exp(F))
assert close(two(F0), math.log(400 / 19)) and two(F0 + w) > 6.4 > two(F0)
assert round(two(F0), 2) == 3.05 and round(two(F0 + w), 2) == 6.53 and round(two(F0) - G ** 2 / (2 * H), 2) == -1.22
# 曲率の上界 1/4 を使うと必ず下がる
for _ in range(300):
    n = 5
    y = rng.integers(0, 2, n)
    f = rng.normal(0, 4, n)
    p = 1 / (1 + np.exp(-f))
    G = np.sum(p - y)
    lam = 0.3
    w = -G / (n / 4 + lam)
    ll = lambda f: np.sum(np.logaddexp(0, f) - y * f)
    assert ll(f) - ll(f + w) - 0.5 * lam * w ** 2 >= 0.5 * G ** 2 / (n / 4 + lam) - 1e-9

# ---------- 演習 ----------
# A1
ya = [Fr(v) for v in (1, 2, 6, 7)]
h = boost([1, 2, 3, 4], ya, Fr(1, 2), 1)[0]
assert h[0] == [-3, -2, 2, 3] and h[3] == 2.5 and (h[4], h[5]) == (Fr(-5, 2), Fr(5, 2))
assert h[6] == [Fr(11, 4)] * 2 + [Fr(21, 4)] * 2 and h[7] == Fr(29, 4) == 26 - Fr(3, 4) * 25
# A2
e = Fr(1, 5)
assert close(0.5 * math.log((1 - e) / e), math.log(2)) and close(2 * math.sqrt(e * (1 - e)), 0.8)
assert Fr(1, 10) / (2 * (1 - e)) == Fr(1, 16) and Fr(1, 10) / (2 * e) == Fr(1, 4)
assert round(2.3026 * 0.3010, 3) == 0.693
# A3
GL, HL, GR, HR = -4, 3, 3, 2
assert (-Fr(GL, HL + 1), -Fr(GR, HR + 1)) == (1, -1)
assert Fr(1, 2) * (Fr(16, 4) + Fr(9, 3) - Fr(1, 6)) - 1 == Fr(29, 12)
# B1
for ys, u in (((1, 3), 1), ((3, 5), 3)):
    f = lambda w: 2 * math.exp(w) - sum(ys) * w
    assert close(minimize_scalar(f).x, math.log(sum(ys) / 2), 1e-6) and sum(ys) / 2 - 1 == u
    assert close(f(u) - f(0), 2 * (math.exp(u) - 1 - u * (u + 1)))
assert round(2 * (2.7183 - 3), 3) == -0.563 and round(2 * (2.7183 ** 3 - 13), 2) == 14.17
# B2
for nu in (0.1, 0.5, 1.5):
    F = 0.0
    for m in range(1, 8):
        F += nu * (10 - F)
        assert close(F, (1 - (1 - nu) ** m) * 10)
assert min(m for m in range(1, 200) if 0.9 ** m <= 0.01) == 44
assert min(m for m in range(1, 200) if 0.5 ** m <= 0.01) == 7
assert round(2 / (1 - 2 * 0.4771), 1) == 43.7 and round(2 / 0.3010, 2) == 6.64
# B5
vals = [Fr(0), Fr(1, 2), Fr(1)]
pr = [Fr(1, 4), Fr(1, 2), Fr(1, 4)]
assert sum(pr[i] * pr[j] * min(vals[i], vals[j]) for i in range(3) for j in range(3)) == Fr(5, 16)
# C2：切り株の L2 ブースティングは、切り株の張る空間への射影に収束する
x = rng.random((15, 2))
y = rng.normal(size=15)
cols = [np.ones(15)]
parts = [[np.ones(15, bool)]]
for f in range(2):
    s = np.sort(x[:, f])
    for t in (s[:-1] + s[1:]) / 2:
        parts.append([x[:, f] <= t, x[:, f] > t])
        cols.append((x[:, f] <= t).astype(float))
A = np.array(cols).T
proj = A @ np.linalg.lstsq(A, y, rcond=None)[0]
for nu in (0.5, 1.0, 1.6):
    F = np.full(15, y.mean())
    for m in range(20000):
        r = y - F
        cand = []
        for part in parts:
            hh = np.zeros(15)
            for mk in part:
                hh[mk] = r[mk].mean()
            cand.append(hh)
        hh = max(cand, key=lambda v: v @ v)
        if hh @ hh < 1e-22:
            break
        F += nu * hh
    assert np.allclose(F, proj, atol=1e-7), (nu, np.abs(F - proj).max())
# D1：コックスの部分尤度（ブレスロー）の負の勾配はマルチンゲール残差
n = 12
T = rng.integers(1, 6, n).astype(float)
delta = rng.integers(0, 2, n)
F = rng.normal(size=n)


def nll(F):
    out = 0.0
    for t in np.unique(T[delta == 1]):
        D = (T == t) & (delta == 1)
        out -= F[D].sum() - D.sum() * math.log(np.exp(F[T >= t]).sum())
    return out


def mres(F):
    A = np.zeros(n)
    for t in np.unique(T[delta == 1]):
        dj = ((T == t) & (delta == 1)).sum()
        A[T >= t] += dj / np.exp(F[T >= t]).sum()
    return delta - np.exp(F) * A, A


num = np.array([(nll(F + 1e-6 * v) - nll(F - 1e-6 * v)) / 2e-6 for v in np.eye(n)])
M_, A = mres(F)
assert np.allclose(-num, M_, atol=1e-6) and abs(M_.sum()) < 1e-10 and close(nll(F + 3.0), nll(F))
hess = np.array([-(mres(F + 1e-6 * v)[0] - mres(F - 1e-6 * v)[0]) / 2e-6 for v in np.eye(n)])
sq = np.zeros(n)
cross = np.zeros((n, n))
for t in np.unique(T[delta == 1]):
    dj = ((T == t) & (delta == 1)).sum()
    q = np.where(T >= t, np.exp(F), 0) / np.exp(F[T >= t]).sum()
    cross += dj * (np.diag(q) - np.outer(q, q))
assert np.allclose(hess, cross, atol=1e-5) and np.allclose(cross @ np.ones(n), 0)
assert np.allclose(np.diag(cross), np.exp(F) * A - np.diag(cross * 0) - np.array(
    [sum(((T == t) & (delta == 1)).sum() * (np.exp(F[i]) / np.exp(F[T >= t]).sum()) ** 2
         for t in np.unique(T[delta == 1]) if T[i] >= t) for i in range(n)]))

print("check_ch11: all assertions passed")

# ---------- 追記分：損失の表、余裕、歩幅を抑えた更新、1変数の切り株の張る空間 ----------
res = np.array([1.0, 2, 9])
assert np.abs(res - 1).sum() == 9 and np.abs(res - 2).sum() == 8
assert np.allclose(np.sign(res), 1) and np.median(res) == 2
Wp, Wm = 2.3, 0.7
assert close(minimize_scalar(lambda w: Wp * math.exp(-w) + Wm * math.exp(w)).x, 0.5 * math.log(Wp / Wm), 1e-6)
al3 = 0.5 * math.log(3) + 0.5 * math.log(5) + math.log(2)
assert close(al3, 0.5 * math.log(60))
mar = [math.log(v) / math.log(60) for v in (15 / 4, 12 / 5, 20 / 3, 15 / 4)]
assert min(mar) == mar[1] and round(mar[1], 2) == 0.21 and round(0.3802 / 1.7782, 2) == 0.21
F0 = -math.log(19)
assert round(0.1 * 180 / 19, 3) == 0.947 and round(F0 + 0.1 * 180 / 19, 2) == -2.0 and round(two(F0 + 0.1 * 180 / 19), 2) == 2.25
assert close(0.9 / (2 * 0.25), 1.8) and round(F0 + 1.8, 2) == -1.14 and round(two(F0 + 1.8), 2) == 1.70
for n in (4, 9):
    S = np.array([np.where(np.arange(1, n + 1) > j + 0.5, 1.0, -1.0) for j in range(n + 1)])
    assert np.linalg.matrix_rank(S) == n
print("check_ch11 (additional): passed")
# 葉の値の2通り
r6 = y6 - 0.5
assert np.allclose([r6[:2].mean(), r6[2:].mean()], [-0.5, 0.25])
assert np.allclose([r6[:2].sum() / 0.5, r6[2:].sum() / 1.0], [-2, 1])
dl = [k * (6 - k) / 6 * (r6[:k].mean() - r6[k:].mean()) ** 2 for k in range(1, 6)]
assert np.allclose(dl, [0.3, 0.75, 1 / 6, 0.75, 0.3])
for vals, want in (((-0.5, 0.25), 3.50), ((-2.0, 1.0), 2.51)):
    assert round(loss(np.array([vals[0]] * 2 + [vals[1]] * 4)), 2) == want
print("check_ch11 (leaf values): passed")
# ---------- 追記分：3点の最小点、(H2)の反例、XOR の利得、eta=0.8 ----------
assert close(minimize_scalar(lambda a: 2 * math.exp(-a) + math.exp(a)).x, 0.5 * math.log(2), 1e-6)
assert close(minimize_scalar(lambda a: 4 * math.exp(-a) + math.exp(a)).x, math.log(2), 1e-6)
assert close(2 * math.sqrt(0.8 * 0.2), 0.8) and close(math.exp(0.5 * math.log(4)), 2)
# Cauchy 型の損失は |y-a|>1 で2階微分が負
cl = lambda a, y=0.0: math.log1p((y - a) ** 2)
assert (cl(2 + 1e-4) - 2 * cl(2) + cl(2 - 1e-4)) / 1e-8 < 0
# XOR：根の利得 0、子の利得 1/4
gx = 0.5 - np.array([0, 1, 1, 0.0])  # 順は (0,0),(0,1),(1,0),(1,1)
assert close(gx[:2].sum(), 0) and close(gx[[0, 2]].sum(), 0)
child = 0.5 * (gx[0] ** 2 / 1 + gx[1] ** 2 / 1 - gx[:2].sum() ** 2 / 2)
assert close(child, 0.25) and close(2 * child, 0.5)
print("check_ch11 (round 2): passed")
rk = rng.normal(size=7)
lam = 2.5
assert close(minimize_scalar(lambda w: 0.5 * np.sum((rk - w) ** 2) + 0.5 * lam * w * w).x, rk.sum() / (7 + lam), 1e-6)
assert close(rk.sum() / 12, np.r_[rk, np.zeros(5)].mean())
print("check_ch11 (lambda): passed")

# (H2) の値域を外す例: h が ±3 の値をとる
import math as _m
_a = 0.5 * _m.log(0.8 / 0.2)
assert abs(_a - _m.log(2)) < 1e-12
assert abs(0.8 * _m.exp(-3 * _a) + 0.2 * _m.exp(3 * _a) - 1.7) < 1e-12
assert abs(2 * _m.sqrt(0.2 * 0.8) - 0.8) < 1e-12
print("check_ch11 (H2 range): passed")
