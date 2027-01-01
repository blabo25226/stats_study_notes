"""第18章の本文・例題・演習解答の数値と恒等式の検算。不一致なら非0で終了する。

本文の式をそのまま写さず、共分散行列の行列計算、全列挙（有理数）、ガウス求積、
別の積分計算で同じ値が出ることを確かめる。
"""
from fractions import Fraction as F
from itertools import product

import numpy as np

rng = np.random.default_rng(1818)


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


# ---------- 定義と単回帰の減衰（18.1, 18.2） ----------
for _ in range(200):
    sx, su, se = rng.uniform(0.2, 3, 3)
    beta = rng.uniform(-3, 3)
    # 基礎の独立な成分 (X,U,e) から (W,Y) の共分散を作る
    S = np.diag([sx**2, su**2, se**2])
    W = np.array([1.0, 1, 0]); Y = np.array([beta, 0, 1]); X = np.array([1.0, 0, 0])
    lam = sx**2 / (sx**2 + su**2)
    slope = (W @ S @ Y) / (W @ S @ W)
    close(slope, lam * beta)
    r = Y - slope * W
    close(r @ S @ r, se**2 + beta**2 * (1 - lam) * sx**2, 1e-8)
    corr = lambda a, b: (a @ S @ b) / np.sqrt((a @ S @ a) * (b @ S @ b))
    close(corr(W, Y), np.sqrt(lam) * corr(X, Y))
# U = -X/2（独立性だけを外す）: 傾きは 2 倍、lambda の式は 4/5
S = np.diag([1.0, 1.0])  # (X, e)
W = np.array([0.5, 0]); Y = np.array([1.0, 1]); U = np.array([-0.5, 0])
close((W @ S @ Y) / (W @ S @ W), 2.0)
close(1 / (1 + U @ S @ U), 0.8)

# ---------- 定理18.1（正規方程式を行列で解く） ----------
for _ in range(500):
    gz = rng.uniform(-2, 2); sz, sr, su, se = rng.uniform(0.2, 3, 4)
    bx, bz = rng.uniform(-3, 3, 2)
    S = np.diag([sz**2, sr**2, su**2, se**2])  # (Z,R,U,e)
    Z = np.array([1.0, 0, 0, 0]); X = np.array([gz, 1.0, 0, 0])
    W = X + np.array([0, 0, 1.0, 0]); Y = bx * X + bz * Z + np.array([0, 0, 0, 1.0])
    A = np.stack([W, Z])
    coef = np.linalg.solve(A @ S @ A.T, A @ S @ Y)
    lam = sr**2 / (sr**2 + su**2)
    assert np.allclose(coef, [lam * bx, bz + (1 - lam) * gz * bx])
    # Z をベクトル（2次元）にしても同じ
# E[X|Z] が1次でない例（離散の全列挙）: 最良線形予測の傾きと残差分散で同じ式が出る
atoms = []
for z, r, u in product([-1, 0, 2], [-1, 1], [-1, 1]):
    x = z * z + r * (1 + abs(z))  # E[X|Z]=Z^2、Var(X|Z) は一定でない
    atoms.append((F(1, 12), F(x), F(z), F(x + u), F(2 * x + 3 * z)))


def E(f):
    return sum(a[0] * f(*a[1:]) for a in atoms)


def cov(i, j):
    return E(lambda *v: v[i] * v[j]) - E(lambda *v: v[i]) * E(lambda *v: v[j])


X_, Z_, W_, Y_ = 0, 1, 2, 3
gam = cov(X_, Z_) / cov(Z_, Z_)
s2r = cov(X_, X_) - gam**2 * cov(Z_, Z_)
lam = s2r / (s2r + 1)
det = cov(W_, W_) * cov(Z_, Z_) - cov(W_, Z_) ** 2
bw = (cov(Z_, Z_) * cov(W_, Y_) - cov(W_, Z_) * cov(Z_, Y_)) / det
bzz = (cov(W_, W_) * cov(Z_, Y_) - cov(W_, Z_) * cov(W_, Y_)) / det
assert bw == 2 * lam and bzz == 3 + (1 - lam) * gam * 2
# 反例 U=Z（Cov(U,Z)=0 だけを外す、gamma_z=0）
S = np.diag([1.0, 1.0, 1.0])  # (Z,R,e)
Z = np.array([1.0, 0, 0]); X = np.array([0, 1.0, 0]); W = X + Z
bx, bz = 1.7, 0.4
Y = bx * X + bz * Z + np.array([0, 0, 1.0])
A = np.stack([W, Z])
assert np.allclose(np.linalg.solve(A @ S @ A.T, A @ S @ Y), [bx, bz - bx])
# 残差交絡の数値例: lambda=1/2, gamma=0.8, beta_x=2, beta_z=0
close(0.5 * 2, 1.0); close((1 - 0.5) * 0.8 * 2, 0.8); close(0.8 * 2, 1.6)
# 説明用の図: x∈{-2..2}, u=±2, y=x のときの傾き 1/3
pts = [(x + u, x) for x in range(-2, 3) for u in (-2, 2)]
w = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float)
close(np.polyfit(w, y, 1)[0], 1 / 3)
# 例題18.1（血圧）
lam = F(225, 225 + 100)
assert lam == F(9, 13) and F(13, 100) * lam == F(9, 100)

# 例題（年齢の係数）
s2 = 225 - F(1, 2) ** 2 * 100
lam = F(s2) / (s2 + 100)
assert s2 == 200 and lam == F(2, 3)
assert lam * F(12, 100) == F(8, 100) and F(3, 100) + (1 - lam) * F(1, 2) * F(12, 100) == F(5, 100)
assert round(float(130 + F(9, 13) * 30), 1) == 150.8

# ---------- バークソン誤差（18.1） ----------
gh, gw = np.polynomial.hermite_e.hermegauss(80)
gw = gw / gw.sum()
Phi_nodes, Phi_w = np.polynomial.legendre.leggauss(200)


def Phi(t):
    from math import erf, sqrt
    return np.vectorize(lambda s: 0.5 * (1 + erf(s / sqrt(2))))(t)


for a, b, s, w0 in [(0.2, 1.0, 1.0, -1.0), (-1.0, 2.0, 0.5, 0.7), (0.5, -1.5, 2.0, 1.3)]:
    lhs = float(gw @ Phi(a + b * (w0 + s * gh)))
    close(lhs, float(Phi(a + b * w0) if False else Phi((a + b * w0) / np.sqrt(1 + (b * s) ** 2))), 1e-7)
    close(float(gw @ np.exp(a + b * (w0 + s * gh))) / np.exp(a + b * w0), np.exp(b * b * s * s / 2), 1e-6 * np.exp(b * b * s * s / 2))
# 一様な U（演習）: E e^{beta U} = sinh(beta c)/(beta c)
for beta, c in [(0.7, 1.0), (-2.0, 0.5)]:
    t = c * Phi_nodes
    close(float(Phi_w @ np.exp(beta * t)) / 2, np.sinh(beta * c) / (beta * c))
# 2次回帰と不均一な分散の反例（全列挙）: W∈{0,1,2}, U=±sqrt(cW)
c, b0, b1, b2 = 0.5, 1.0, 2.0, 3.0
for w0 in (0, 1, 2):
    ey = np.mean([b0 + b1 * (w0 + e * np.sqrt(c * w0)) + b2 * (w0 + e * np.sqrt(c * w0)) ** 2 for e in (-1, 1)])
    close(ey, b0 + (b1 + b2 * c) * w0 + b2 * w0**2)
# ロジスティック: U~N(0,1), W~N(0,1), E[Y|X]=expit(X) を W にロジスティックで当てはめた極限
expit = lambda t: 1 / (1 + np.exp(-t))


def fit_logistic(D, q, wts):
    beta = np.zeros(D.shape[1])
    for _ in range(50):
        p = expit(D @ beta)
        step = np.linalg.solve((D * (wts * p * (1 - p))[:, None]).T @ D, D.T @ (wts * (q - p)))
        beta += step
    assert np.abs(step).max() < 1e-10
    return beta


q = np.array([gw @ expit(t + gh) for t in gh])
coef = fit_logistic(np.stack([np.ones_like(gh), gh], 1), q, gw)
print("Berkson logistic limit slope", coef)
close(coef[0], 0.0, 1e-8)
assert 0.83 < coef[1] < 0.87

# ---------- 回帰較正 ----------
# 有限標本の恒等式: X* を使う回帰は (W,Z) の回帰の線形変換
n = 40
Z = rng.standard_normal(n); W = 0.6 * Z + rng.standard_normal(n); Y = W - Z + rng.standard_normal(n)
ls = lambda cols: np.linalg.lstsq(np.stack([np.ones(n), *cols], 1), Y, rcond=None)[0]
a0, g = np.linalg.lstsq(np.stack([np.ones(n), Z], 1), W, rcond=None)[0]
lh = 0.63
Xs = a0 + g * Z + lh * (W - a0 - g * Z)
naive, rc = ls([W, Z]), ls([Xs, Z])
close(rc[1], naive[1] / lh, 1e-10)
close(rc[2], naive[2] - naive[1] * (1 - lh) * g / lh, 1e-10)
# ロジスティックの回帰較正の極限（数値実験と同じ設定）を2次元の求積で
g40, w40 = np.polynomial.hermite_e.hermegauss(40); w40 = w40 / w40.sum()
rows, qs, ws = [], [], []
for (z, wz), (v, wv) in product(zip(g40, w40), zip(g40, w40)):
    m = 0.8 * z + np.sqrt(0.5) * v
    rows.append((1, m, z)); ws.append(wz * wv)
    qs.append(w40 @ expit(-1 + m + 0.5 * z + np.sqrt(0.5) * g40))
lim = fit_logistic(np.array(rows), np.array(qs), np.array(ws))
print("regression calibration logistic limit", lim)
assert 0.90 < lim[1] < 0.93 and 0.45 < lim[2] < 0.47
# 2回測定の例題18.2: 差 (8,-6,6,-8,0)
d = [8, -6, 6, -8, 0]
su2 = F(sum(v * v for v in d), 2 * len(d))
assert su2 == 20 and 1 - su2 / 80 == F(3, 4) and F(3, 10) / F(3, 4) == F(2, 5)

# ---------- SIMEX ----------
for _ in range(200):
    lamv = F(int(rng.integers(1, 99)), 100); a = F(int(rng.integers(1, 30)), 10)
    cc = 1 / (1 - lamv)
    f = lambda z: a / (cc + z)
    # 3点を通る2次式の z=-1 の値を連立方程式で
    M = np.array([[1, z, z * z] for z in (0, 1, 2)], float)
    co = np.linalg.solve(M, [float(f(0)), float(f(1)), float(f(2))])
    P = float(co @ [1, -1, 1])
    err = 6 * a / ((cc - 1) * cc * (cc + 1) * (cc + 2))
    close(float(f(-1)) - P, float(err), 1e-7 * max(1, float(f(-1))))
    assert f(0) < 3 * f(0) - 3 * f(1) + f(2) < f(-1)
f = lambda z: F(1, 2 + z)
assert [f(0), f(1), f(2)] == [F(1, 2), F(1, 3), F(1, 4)] and 3 * f(0) - 3 * f(1) + f(2) == F(3, 4)
P = lambda z: F(1, 2) - F(5, 24) * z + F(1, 24) * z * z
assert [P(0), P(1), P(2), P(-1)] == [F(1, 2), F(1, 3), F(1, 4), F(3, 4)]

# ---------- 識別できない例と範囲 ----------
def cov_yw(beta, sx2, su2, se2):
    return np.array([[beta**2 * sx2 + se2, beta * sx2], [beta * sx2, sx2 + su2]])


assert np.allclose(cov_yw(0.5, 2, 0, 1.5), cov_yw(1, 1, 1, 1))
assert np.allclose(cov_yw(0.5, 2, 0, 1.5), [[2, 1], [1, 2]])
vy, c_, vw = 2.0, 1.0, 2.0
for beta in np.linspace(c_ / vw, vy / c_, 51):
    sx2 = c_ / beta; su2 = vw - sx2; se2 = vy - beta**2 * sx2
    assert su2 >= -1e-12 and se2 >= -1e-12
    assert np.allclose(cov_yw(beta, sx2, su2, se2), [[vy, c_], [c_, vw]])

# ---------- 誤分類 ----------
def misc_exposure(p, se, sp, r0, r1):
    """(A,A*,Y) の全列挙で観測される群の間のリスク差を出す。"""
    P = {}
    for a, s, y in product((0, 1), repeat=3):
        pa = p if a else 1 - p
        ps = (se if s else 1 - se) if a else ((1 - sp) if s else sp)
        r = r1 if a else r0
        P[a, s, y] = pa * ps * (r if y else 1 - r)
    risk = lambda s: sum(P[a, s, 1] for a in (0, 1)) / sum(P[a, s, y] for a in (0, 1) for y in (0, 1))
    q = sum(P[a, 1, y] for a in (0, 1) for y in (0, 1))
    return risk(1) - risk(0), q


grid = [F(i, 10) for i in range(11)]
for p, se, sp in product(grid[1:-1], grid, grid):
    q = p * se + (1 - p) * (1 - sp)
    if q in (0, 1):
        continue
    rd, q2 = misc_exposure(p, se, sp, F(1, 10), F(3, 10))
    kappa = p * (1 - p) * (se + sp - 1) / (q * (1 - q))
    assert q2 == q and rd == kappa * F(1, 5) and abs(kappa) <= 1
    assert (abs(kappa) == 1) == ((se, sp) in ((1, 1), (0, 0)))
# 結果の誤分類
obs = lambda p, se, sp: p * se + (1 - p) * (1 - sp)
se, sp = F(8, 10), F(9, 10)
q = [obs(F(x, 10), se, sp) for x in (1, 2, 4)]
assert q == [F(17, 100), F(24, 100), F(38, 100)]
assert q[1] / q[0] == F(24, 17) and q[2] / q[1] == F(19, 12)
OR = lambda a, b: (b / (1 - b)) / (a / (1 - a))
assert OR(F(1, 10), F(2, 10)) == F(9, 4) and OR(F(2, 10), F(4, 10)) == F(8, 3)
print("obs OR", float(OR(q[0], q[1])), float(OR(q[1], q[2])))
assert round(float(OR(q[0], q[1])), 3) == 1.542 and round(float(OR(q[1], q[2])), 3) == 1.941
# 例題18.3
rd, qq = misc_exposure(F(1, 5), F(4, 5), F(9, 10), F(1, 10), F(3, 10))
assert qq == F(6, 25) and round(float(rd), 4) == 0.1228 and round(float(rd / F(1, 5)), 4) == 0.6140
assert (se + sp - 1) * F(1, 5) == F(7, 50)
# 3水準の反例（全列挙）
r = [F(1, 10), F(12, 100), F(3, 10)]
T = [[1, 0, 0], [0, 1, 0], [0, F(1, 4), F(3, 4)]]  # T[a][a*]
J = {(a, s): F(1, 3) * T[a][s] for a in range(3) for s in range(3)}
risk = [sum(J[a, s] * r[a] for a in range(3)) / sum(J[a, s] for a in range(3)) for s in range(3)]
assert risk == [F(1, 10), F(156, 1000), F(3, 10)]
# 有限標本の反例
assert F(3, 10) - F(1, 10) == F(1, 5)
assert F(3, 9) - F(1, 11) == F(8, 33) and F(8, 33) > F(1, 5)
# 相関した誤り（全列挙）
pi, p, rr = F(1, 20), F(3, 10), F(1, 10)
joint = {}
for a, y, both in product((0, 1), repeat=3):
    pr = (p if a else 1 - p) * (rr if y else 1 - rr) * (pi if both else 1 - pi)
    k = (1, 1) if both else (a, y)
    joint[k] = joint.get(k, 0) + pr
rdobs = joint[1, 1] / (joint[1, 0] + joint[1, 1]) - joint[0, 1] / (joint[0, 0] + joint[0, 1])
assert rdobs == pi * (1 - rr) / (pi + (1 - pi) * p) and rdobs > 0
# それぞれは非差異的
for a in (0, 1):
    vals = []
    for y in (0, 1):
        vals.append(pi + (1 - pi) * a)
    assert vals[0] == vals[1]
# 連続量を切る
rx = [F(1, 10), F(2, 10), F(4, 10)]
res = {}
for y in (0, 1):
    num = den = 0
    for x, u in product((1, 2), (-1, 0, 1)):
        pr = F(1, 3) * F(1, 3) * (rx[x] if y else 1 - rx[x])
        den += pr
        num += pr * (x + u >= 1)
    res[y] = num / den
assert res == {1: F(8, 9), 0: F(17, 21)}
# ロジスティックで結果の感度だけが1未満: ロジットの傾きを数値微分で
se_, al, be = 0.8, -0.5, 1.2
for x in (-1.0, 0.0, 2.0):
    lg = lambda t: np.log(se_ * expit(al + be * t) / (1 - se_ * expit(al + be * t)))
    h = 1e-5
    pr = expit(al + be * x)
    close((lg(x + h) - lg(x - h)) / (2 * h), be * (1 - pr) / (1 - se_ * pr), 1e-7)

# ---------- 積分観測（共分散 min(s,t) の区間積分を有理数で） ----------
def cbar(j, k, D):
    """区間 j, k（1始まり）の区間平均の共分散 / sigma^2。min(s,t) の二重積分を直接。"""
    if j == k:
        a, b = (j - 1) * D, j * D
        # 2∫_a^b ∫_a^t s ds dt = ∫_a^b (t^2 - a^2) dt
        return ((b**3 - a**3) / 3 - a * a * (b - a)) / D**2
    j, k = min(j, k), max(j, k)
    return (F(j) - F(1, 2)) * D


D = F(3, 7)
for k in (1, 2, 5):
    var = cbar(k + 1, k + 1, D) - 2 * cbar(k, k + 1, D) + cbar(k, k, D)
    nxt = cbar(k + 1, k + 2, D) - cbar(k + 1, k + 1, D) - cbar(k, k + 2, D) + cbar(k, k + 1, D)
    far = cbar(k + 1, k + 3, D) - cbar(k + 1, k + 2, D) - cbar(k, k + 3, D) + cbar(k, k + 2, D)
    assert var == F(2, 3) * D and nxt == D / 6 and far == 0
    # U_k = Xbar_k - X_{k D} との共分散
    t = k * D
    cov_bar_end = (k - 1) * D + D / 2  # E[Xbar_k X_{kD}] = 区間の s の平均
    assert cov_bar_end - t == -D / 2
    assert cbar(k, k, D) - cov_bar_end == -D / 6

# ---------- 演習の数値 ----------
lam = F(16, 25)
assert lam * F(1, 2) == F(32, 100) and 21 + F(1, 4) * (1 - lam) * 16 == F(2244, 100)
assert F(1, 2) * 4 / 5 == F(2, 5) and F(8, 10) * F(2, 5) == F(32, 100)  # sqrt(lam)=0.8
lam = F(3, 4)
assert lam * -2 == F(-3, 2) and 1 + (1 - lam) * F(1, 2) * -2 == F(3, 4) and 1 + (1 - lam) * F(-1, 2) * -2 == F(5, 4)
J = F(7, 10)
assert (F(17, 100) - F(1, 10)) / J == F(1, 10) and (F(31, 100) - F(1, 10)) / J == F(3, 10)
su2 = F(20000, 2 * 500)
lam = 1 - su2 / 80
assert su2 == 20 and lam == F(3, 4) and F(6, 10) / lam == F(4, 5)
assert F(3, 2) - (1 - lam) * 4 * F(4, 5) == F(7, 10) and F(60, 70) == F(6, 7)
# B2: 2x2 表からの復元
p = (F(41, 100) - F(1, 5)) / F(7, 10)
assert p == F(3, 10)
q = F(41, 100)
kappa = p * (1 - p) * F(7, 10) / (q * (1 - q))
rdobs = F(950, 4100) - F(650, 5900)
assert rdobs / kappa == F(1, 5)
ppv, fo = p * F(9, 10) / q, p * F(1, 10) / (1 - q)
assert F(650, 5900) - fo * F(1, 5) == F(1, 10)
print("B2", float(kappa), float(rdobs))
# 結果の誤差: e=-epsilon は Ee=0, Cov(e,X)=0 だが残差分散が 0 になる（Cov(e,eps)=0 が要る）
S = np.diag([1.0, 2.0])  # (X, eps)
Xv, ev = np.array([1.0, 0]), np.array([0, 1.0])
Yp = 0.7 * Xv + ev - ev
sl = (Xv @ S @ Yp) / (Xv @ S @ Xv)
close(sl, 0.7); close((Yp - sl * Xv) @ S @ (Yp - sl * Xv), 0.0)
# 感度 < 1: 2値の X は傾きが縮むだけ、3点ではロジットが1直線に乗らない
g = lambda x: np.log(0.8 * expit(-0.5 + 1.2 * x) / (1 - 0.8 * expit(-0.5 + 1.2 * x)))
assert 0 < g(1) - g(0) < 1.2 and (g(2) - g(1)) < (g(1) - g(0)) - 1e-3
# 回帰較正: E[X|W] が非線形で eps が無相関なだけだと、m の係数がずれる（X ベルヌーイ、U 正規）
pm, bxv = 0.5, 1.0
nodes, wts = np.polynomial.hermite_e.hermegauss(100); wts = wts / wts.sum()
Xa = np.repeat([0.0, 1.0], 100); Ua = np.tile(nodes, 2); Pa = np.tile(wts, 2) * pm
Wa = Xa + Ua
ma = expit(Wa - 0.5)  # N(0,1) の誤差のもとでの E[X|W]
D3 = np.stack([np.ones_like(Wa), Xa, Ua], 1)
proj = D3 @ np.linalg.solve((D3 * Pa[:, None]).T @ D3, (D3 * Pa[:, None]).T @ ma)
eps = ma - proj
assert max(abs((D3 * Pa[:, None]).T @ eps)) < 1e-10
mc = ma - Pa @ ma
slope_m = (Pa @ (mc * (bxv * Xa + eps))) / (Pa @ mc**2)
close(slope_m, bxv + (Pa @ eps**2) / (Pa @ mc**2), 1e-6)
assert Pa @ eps**2 > 1e-6
# 定数ドリフト: 平均を引かない積率を使ったときの偏り
for s2, su2, nu, Dl in [(F(1), F(1, 100), F(2), F(1, 10)), (F(3), F(1, 5), F(-1, 2), F(2))]:
    V, C = F(2, 3) * s2 * Dl + 2 * su2, s2 * Dl / 6 - su2
    m2, m11 = V + (nu * Dl) ** 2, C + (nu * Dl) ** 2
    assert (m2 + 2 * m11) / Dl - s2 == 3 * nu**2 * Dl
    assert (m2 - 4 * m11) / 6 - su2 == -(nu * Dl) ** 2 / 2
# 演習 B4（SIMEX）
bs = [F(3, 5), F(9, 20), F(9, 25)]
assert 3 * bs[0] - 3 * bs[1] + bs[2] == F(81, 100)
inv = [1 / b for b in bs]
assert inv[1] - inv[0] == inv[2] - inv[1] == F(5, 9) and 1 / (inv[0] - F(5, 9)) == F(9, 10)
cc = inv[0] / F(5, 9)
assert cc == 3 and (1 - 1 / cc) * F(9, 10) == bs[0]
assert F(9, 10) * (1 - F(6) / (cc * (cc + 1) * (cc + 2))) == F(81, 100)
# 演習 C2（プロビットの回帰較正）
lam = F(9, 12); v_ = lam * 3
assert lam == F(3, 4) and v_ == F(9, 4) and (1 - lam) ** 2 * 9 + lam**2 * 3 == v_
assert 1 - F(2, 5) ** 2 * v_ == F(16, 25) and 1 + F(1, 2) ** 2 * v_ == F(5, 4) ** 2
assert F(1, 2) / F(5, 4) == F(2, 5) and F(-1) / F(5, 4) == F(-4, 5)
mu_, a_, b_ = 0.7, -1.0, 0.5
for w0 in (-2.0, 0.3, 4.0):
    m0 = mu_ + 0.75 * (w0 - mu_)
    close(float(gw @ Phi(a_ + b_ * (m0 + 1.5 * gh))), float(Phi((a_ + b_ * m0) / 1.25)), 1e-7)
# 演習 C3（バークソンと古典的の2つの読み方が同じ共分散を与える）
def cov_zwy(coef_x, coef_z, var_eps, classical):
    # 独立成分 (Z, V か R, U, eps)。Var Z は 1.7
    Sg = np.diag([1.7, 3.0 if classical else 4.0, 1.0, var_eps])
    Zc = np.array([1.0, 0, 0, 0]); base = np.array([0.5, 1.0, 0, 0]); Uc = np.array([0, 0, 1.0, 0])
    Xc, Wc = (base, base + Uc) if classical else (base + Uc, base)
    Yc = coef_x * Xc + coef_z * Zc + np.array([0, 0, 0, 1.0])
    M = np.stack([Zc, Wc, Yc])
    return M @ Sg @ M.T


assert np.allclose(cov_zwy(0.6, 0.3, 1.64, False), cov_zwy(0.8, 0.2, 1.52, True))
lam = F(3, 4)
assert F(3, 5) / lam == F(4, 5) and F(3, 10) - F(3, 5) * (1 - lam) * F(1, 2) / lam == F(1, 5)
assert 2 - F(9, 25) == F(164, 100) and 2 - (1 - lam) * F(16, 25) * 3 == F(152, 100)
# D1: 2つの積率から解き戻す
for s2D, su2 in [(F(3, 10), F(1, 100)), (F(2), F(5))]:
    V, C = F(2, 3) * s2D + 2 * su2, s2D / 6 - su2
    assert V + 2 * C == s2D and (V - 4 * C) / 6 == su2 and -C == su2 - s2D / 6
print("ALL PASS")
