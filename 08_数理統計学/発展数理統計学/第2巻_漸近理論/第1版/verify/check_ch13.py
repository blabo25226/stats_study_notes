"""第13章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。"""
import math
import sys

import numpy as np

log, sqrt = math.log, math.sqrt
fails = []


def eq(name, got, want, tol):
    if not abs(got - want) <= tol:
        fails.append(f"{name}: got {got!r}, want {want!r}")


def Phi(x):
    return 0.5 * (1 + math.erf(x / sqrt(2)))


def phi(x):
    return math.exp(-x * x / 2) / sqrt(2 * math.pi)


def chi2_sf(df, x):
    if df == 1:
        return 2 * (1 - Phi(sqrt(x))) if x > 0 else 1.0
    if df == 2:
        return math.exp(-x / 2) if x > 0 else 1.0
    raise ValueError(df)


def lr_bin(n, x, p0):
    p = x / n
    return 2 * n * (p * log(p / p0) + (1 - p) * log((1 - p) / (1 - p0)))


# 図13.1
ll = lambda p: 8 * log(p) + 2 * log(1 - p)
eq("fig l(.5)", ll(0.5), -6.931, 5e-4)
eq("fig l(.8)", ll(0.8), -5.004, 5e-4)
eq("fig slope", 8 / 0.5 - 2 / 0.5, 12, 1e-12)

# 図13.2 と補題13.x（射影）
I = np.array([[1, 0.6], [0.6, 1]])
z = np.array([2.0, 1.0])
G = np.array([[0.0], [1.0]])
pz = G @ np.linalg.solve(G.T @ I @ G, G.T @ I @ z)
eq("proj h2", pz[1], 2.2, 1e-12)
eq("proj d2", (z - pz) @ I @ (z - pz), 4 * 0.64, 1e-12)
w = np.linalg.eigvalsh(I)
eq("ellipse small", sqrt(2.56 / w[1]), 1.265, 1e-3)
eq("ellipse large", sqrt(2.56 / w[0]), 2.530, 1e-3)

# 射影の公式 (a)(b)(c) を固定した行列で
A = np.array([[2, 1, 0, 1], [0, 3, 1, 0], [1, 0, 2, 1], [0, 1, 0, 2]], float)
I4 = A.T @ A
C = np.array([[1, 2, 0, -1], [0, 1, 1, 1]], float)
T = np.linalg.svd(C)[2][2:].T
v = np.array([0.3, -1.2, 0.7, 2.0])
proj = T @ np.linalg.solve(T.T @ I4 @ T, T.T @ I4 @ v)
d2 = (v - proj) @ I4 @ (v - proj)
eq("lemma b", d2, (C @ v) @ np.linalg.solve(C @ np.linalg.solve(I4, C.T), C @ v), 1e-9)
T0 = np.eye(4)[:, 2:]
pr0 = T0 @ np.linalg.solve(T0.T @ I4 @ T0, T0.T @ I4 @ v)
I112 = I4[:2, :2] - I4[:2, 2:] @ np.linalg.solve(I4[2:, 2:], I4[2:, :2])
eq("lemma c", (v - pr0) @ I4 @ (v - pr0), v[:2] @ I112 @ v[:2], 1e-9)

# 例題13.1（ベルヌーイ）
eq("bern log1.2", 2.3026 * 0.0792, 0.1824, 5e-5)
eq("bern log0.8", 2.3026 * (-0.0969), -0.2231, 5e-5)
eq("bern LR table", 2 * (60 * 0.1824 - 40 * 0.2231), 4.04, 5e-3)
eq("bern LR exact", lr_bin(100, 60, 0.5), 4.03, 5e-3)

# 反例13.x（交わる直線）、境界
eq("cross", chi2_sf(1, 3.84) ** 2, 0.0025, 1e-4)
eq("boundary level", 0.5 * chi2_sf(1, 3.84), 0.025, 2e-4)

# 例（一様分布）：P(LR>t) = (e^{-t/2n})^n = e^{-t/2}
for n in (1, 5, 40):
    for t in (0.5, 3.0, 8.0):
        eq("unif", math.exp(-t / (2 * n)) ** n, chi2_sf(2, t), 1e-12)

# 例題（攪乱母数）
S = np.array([[1, 0.8], [0.8, 1]])
J = np.linalg.inv(S)
eq("nuis I11", J[0, 0], 1 / 0.36, 1e-12)
eq("nuis I112", J[0, 0] - J[0, 1] ** 2 / J[1, 1], 1.0, 1e-12)
eq("nuis power unknown", Phi(2 - 1.96) + Phi(-2 - 1.96), 0.516, 5e-4)
eq("nuis power known", Phi(sqrt(4 / 0.36) - 1.96) + Phi(-sqrt(4 / 0.36) - 1.96), 0.915, 1e-3)
eq("nuis table", Phi(1.37), 0.915, 5e-4)

# 反例（I が退化）：W = 9 n xbar^2
for xb in (0.2, -0.4):
    th = math.copysign(abs(xb) ** (1 / 3), xb)
    eq("singular W", 10 * 9 * th**4 * th**2, 9 * 10 * xb**2, 1e-12)

# 例（母数変換）
n, p = 100, 0.85
o = p / (1 - p)
beta = log(o)
eq("W p", n * 0.35**2 / (p * (1 - p)), 96.1, 0.05)
eq("o", o, 5.667, 5e-4)
eq("W odds", n * (o - 1) ** 2 * (1 - p) ** 3 / p, 8.65, 5e-3)
eq("beta", 2.3026 * 0.7533, 1.7345, 5e-5)
eq("W logit", n * beta**2 * p * (1 - p), 38.4, 0.05)
eq("score", n * 0.35**2 / 0.25, 49.0, 1e-9)
eq("LR 85", lr_bin(100, 85, 0.5), 54.1, 0.05)

# 固定した対立仮説
p, p0 = 0.9, 0.5
vals = [
    2 * (p * log(p / p0) + (1 - p) * log((1 - p) / (1 - p0))),
    (p - p0) ** 2 / (p * (1 - p)),
    (p - p0) ** 2 / (p0 * (1 - p0)),
    p * (1 - p) * log(9) ** 2,
]
for nm, g, want, tol in zip("LWSB", vals, (0.736, 1.78, 0.64, 0.434), (5e-4, 5e-3, 1e-12, 6e-4)):
    eq("fixed " + nm, g, want, tol)

# ハウク・ドナー
for x, wv, lv in ((85, 38.4, 54.1), (92, 43.9, 82.9), (99, 20.9, 127.4)):
    t = x / 100
    eq(f"HD W {x}", 100 * t * (1 - t) * log(t / (1 - t)) ** 2, wv, 0.05)
    eq(f"HD LR {x}", lr_bin(100, x, 0.5), lv, 0.05)
eq("HD limit", 200 * log(2), 138.6, 0.05)
eq("HD beta99", 2.3026 * 1.9956, 4.595, 5e-4)
eq("HD LR99 table", 2 * (99 * 0.6832 - 3.912), 127.4, 0.05)
ws = [100 * (x / 100) * (1 - x / 100) * log(x / (100 - x)) ** 2 for x in range(50, 100)]
if not (max(ws) > ws[-1] and ws.index(max(ws)) < len(ws) - 1):
    fails.append("HD: W not non-monotone")

# ピアソン = スコア（多項分布、固定した数値）
prob = np.array([0.1, 0.2, 0.3, 0.4])
pi = np.array([0.15, 0.15, 0.4, 0.3])
Im = np.diag(1 / prob[:3]) + 1 / prob[3]
U = Im @ (pi[:3] - prob[:3])
eq("pearson", U @ np.linalg.solve(Im, U), np.sum((pi - prob) ** 2 / prob), 1e-12)

# チェルノフ・レーマンの例（正規、4階級）
f1, f0 = phi(1), phi(0)
eq("phi1 table", 0.3989 / 1.6487, 0.2420, 1e-4)
pj = np.array([Phi(-1), Phi(0) - Phi(-1), Phi(1) - Phi(0), 1 - Phi(1)])
dp = np.array([-f1, f1 - f0, f0 - f1, f1])
B = (dp / np.sqrt(pj))[:, None]
Jg = (B.T @ B).item()
eq("Jg", Jg, 0.882, 5e-4)
eq("lambda", 1 - Jg, 0.118, 5e-4)
e = np.sqrt(pj)
Sig = np.eye(4) - np.outer(e, e) - B @ B.T
for k, (g, want) in enumerate(zip(np.linalg.eigvalsh(Sig), (0, 1 - Jg, 1, 1))):
    eq(f"Sigma eig {k}", g, want, 1e-9)
# P(chi2_2 + lam Z^2 > 5.99) を台形則で
zz = np.linspace(-10, 10, 200001)
val = np.where(5.99 - (1 - Jg) * zz**2 > 0, np.exp(-(5.99 - (1 - Jg) * zz**2) / 2), 1.0)
tail = float(np.sum(val * np.exp(-zz**2 / 2)) * (zz[1] - zz[0]) / sqrt(2 * math.pi))
eq("CL tail", tail, 0.053, 5e-4)
eq("two bins", 1 - 4 * f0**2, 0.363, 5e-4)
eq("two bins 2/pi", 4 * f0**2, 2 / math.pi, 1e-12)

# 分散未知の回帰
eq("log2", log(2), 0.693, 5e-4)
for kappa in (0.1, 0.5, 0.9):
    if not -log(1 - kappa) > kappa:
        fails.append("reg inequality")

# 演習 A1--A4
n, xb = 50, 2.6
eq("A1 W", n * (xb - 2) ** 2 / xb, 6.92, 5e-3)
eq("A1 S", n * (xb - 2) ** 2 / 2, 9.0, 1e-9)
eq("A1 LR exact", 2 * n * (xb * log(xb / 2) - (xb - 2)), 8.21, 5e-3)
eq("A1 LR table", 100 * (2.6 * 0.2623 - 0.6), 8.20, 5e-3)
eq("A2 Wl", 100 * 0.2**2 / 0.8**2, 6.25, 1e-9)
eq("A2 Wm", 100 * 0.25**2 / 1.25**2, 4.0, 1e-9)
eq("A2 LR table", 200 * (0.25 - 0.2231), 5.38, 5e-3)
eq("A2 LR exact", 200 * (0.25 - log(1.25)), 5.38, 1e-2)
Sg = np.array([[4, 2], [2, 2]], float)
eq("A3 inv11", np.linalg.inv(Sg)[0, 0], 0.5, 1e-12)
eq("A3 diff", np.array([1, -1]) @ Sg @ np.array([1, -1]), 2, 1e-12)
for r, c in ((2, 2), (3, 4), (5, 3)):
    a = np.full(r, 1 / r)
    b = np.full(c, 1 / c)
    Da = np.vstack([np.eye(r - 1), -np.ones(r - 1)])
    Db = np.vstack([np.eye(c - 1), -np.ones(c - 1)])
    Gm = np.hstack([np.kron(Da, b[:, None]), np.kron(a[:, None], Db)])
    if np.linalg.matrix_rank(Gm) != r + c - 2:
        fails.append("A4 rank")

# B1
n, xb, yb = 20, 3.0, 4.2
l0 = (xb + yb) / 2
eq("B1 W", n * (xb - yb) ** 2 / (xb + yb), 4.0, 1e-9)
eq("B1 S", n * ((xb - l0) ** 2 + (yb - l0) ** 2) / l0, 4.0, 1e-9)
eq("B1 LR exact", 2 * n * (xb * log(xb / l0) + yb * log(yb / l0)), 4.02, 5e-3)
eq("B1 LR table", 40 * (-0.5472 + 0.6468), 3.98, 5e-3)
eq("B1 t1", 2.3026 * (0.6990 - 0.7782), -0.1824, 5e-5)
eq("B1 t2", 2.3026 * (0.8451 - 0.7782), 0.1540, 5e-5)

# B2
obs, exp = np.array([30, 40, 30.0]), np.array([25, 50, 25.0])
eq("B2 X2", float(np.sum((obs - exp) ** 2 / exp)), 4.0, 1e-9)
eq("B2 LR exact", float(2 * np.sum(obs * np.log(obs / exp))), 4.03, 5e-3)

# B3
n, vh = 40, 1.5
eq("B3 LR", n * (vh - 1 - log(vh)), 3.78, 5e-3)
eq("B3 W", n * (vh - 1) ** 2 / (2 * vh**2), 2.22, 5e-3)
eq("B3 S", n * (vh - 1) ** 2 / 2, 5.0, 1e-9)
sh = sqrt(vh)
eq("B3 Ws", 2 * n * (sh - 1) ** 2 / sh**2, 2.69, 5e-3)

# B4
eq("B4 z", Phi(0.8416), 0.8, 1e-4)
if math.ceil((1.96 + 0.8416) ** 2 / 0.04) != 197:
    fails.append("B4 n")

# B6
eq("B6 LR", 2 * (2 * log(2) - 1), 0.772, 1e-3)

# C1
n, x1, x2 = 10, 2.0, 1.0
Wa = n * (x1 * x2 - 1) ** 2 / (x1**2 + x2**2)
Wb = n * (x1 - 1 / x2) ** 2 / (1 + x2**-4)
eq("C1 Wa", Wa, 2, 1e-12)
eq("C1 Wb", Wb, 5, 1e-12)

# C2
lam = 1 - log(2) ** 2
eq("C2 lam", lam, 0.520, 5e-4)
eq("C2 p exact", chi2_sf(1, 3.84 / lam), 0.0066, 2e-4)
eq("C2 z", sqrt(3.84 / lam), 2.72, 5e-3)

# C3
eq("C3 limit", 2 * log(2) - 1, 0.386, 5e-4)

# C4：U_n の第2成分が 0、第1成分が I11.2 Z1
I2 = np.array([[2.0, 0.7], [0.7, 1.5]])
z = np.array([0.9, -0.4])
G = np.array([[0.0], [1.0]])
res = z - G @ np.linalg.solve(G.T @ I2 @ G, G.T @ I2 @ z)
u = I2 @ res
eq("C4 u2", u[1], 0, 1e-12)
eq("C4 u1", u[0], (2.0 - 0.7**2 / 1.5) * z[0], 1e-12)
eq("C4 var", np.linalg.inv(I2)[0, 0], 1 / (2.0 - 0.7**2 / 1.5), 1e-12)

# 例題（分散未知の正規平均）
u = 4 / 9
eq("t W", 10 * u, 4.44, 5e-3)
eq("t S", 10 * u / (1 + u), 40 / 13, 1e-12)
eq("t LR exact", 10 * log(1 + u), 3.68, 5e-3)
eq("t LR table", 2.3026 * (1.1139 - 0.9542), 0.3677, 5e-5)
for uu in (0.0, 0.01, 0.5, 3.0, 100.0):
    if not uu / (1 + uu) <= log(1 + uu) <= uu:
        fails.append("t order")

# 度数からの推定：E - ee' - P_B は階数 k-1-s の射影（ハーディ・ワインベルグ型）
th = 0.3
pj = np.array([th**2, 2 * th * (1 - th), (1 - th) ** 2])
dpj = np.array([2 * th, 2 - 4 * th, -2 * (1 - th)])
B = (dpj / np.sqrt(pj))[:, None]
e = np.sqrt(pj)
R = np.eye(3) - np.outer(e, e) - B @ np.linalg.solve(B.T @ B, B.T)
eq("grouped proj", float(np.abs(R @ R - R).max()), 0, 1e-12)
eq("grouped rank", float(np.trace(R)), 1, 1e-12)

# 非心カイ二乗（自由度2、非心度4）の上側確率：(Z1+2)^2+Z2^2 > 5.9915
_z = np.linspace(-12, 12, 4801)
_w = np.exp(-_z**2 / 2) / sqrt(2 * math.pi) * (_z[1] - _z[0])
_c = 5.991465
_p = 0.0
for zz_, ww_ in zip(_z, _w):
    rest = _c - zz_**2
    if rest <= 0:
        _p += ww_
    else:
        r_ = sqrt(rest)
        _p += ww_ * (1 - Phi(r_ - 2) + Phi(-r_ - 2))
eq("noncentral r=2", _p, 0.42, 5e-3)

# 系13.10の後の段落：I12 != 0 でも I21 h1 = 0 の向きでは非心度が下がらない
_I = np.array([[1, 0, 0.5], [0, 1, 0], [0.5, 0, 1]])
_I112 = _I[:2, :2] - _I[:2, 2:] @ np.linalg.solve(_I[2:, 2:], _I[2:, :2])
_h = np.array([0.0, 1.0])
eq("I12 counterexample", _h @ _I112 @ _h, _h @ _I[:2, :2] @ _h, 1e-12)
eq("I12 counterexample pd", float(np.linalg.eigvalsh(_I).min() > 0), 1.0, 0)
# 命題13.13の後：R∘κ のまま母数を替えると期待情報量のワルドは変わらない（p=0.85、ロジット母数）
_p, _n = 0.85, 100
_J = _p * (1 - _p)
_Ip = 1 / (_p * (1 - _p))
eq("Wald invariance under R∘κ", _n * (_p - 0.5) ** 2 / (_J * (1 / (_J * _Ip * _J)) * _J),
   _n * (_p - 0.5) ** 2 * _Ip, 1e-9)

# §13.3 の冒頭の例：平均 (θ(1-θ), θ^2) は θ=0 での微分が (1,0)、θ=1 でのスコア第1成分の平均は 0
_mean = lambda t: np.array([t * (1 - t), t * t])
eq("score direction", float(np.abs((_mean(1e-6) - _mean(-1e-6)) / 2e-6 - np.array([1, 0])).max()), 0.0, 1e-6)
eq("mean at 1, first component", float(_mean(1.0)[0]), 0.0, 1e-15)
# 定理13.19の後：(H4) を外した例（2次元の正規位置、第1座標の符号で2階級）
_B = np.array([[-phi(0), 0.0], [phi(0), 0.0]]) / sqrt(0.5)
_mu = np.linalg.eigvalsh(_B.T @ _B)
eq("rank B", float(np.linalg.matrix_rank(_B)), 1.0, 0)
eq("mu", float(_mu[-1]), 2 / math.pi, 1e-12)
_e = np.array([sqrt(0.5), sqrt(0.5)])
_cov = np.sort(np.linalg.eigvalsh(np.eye(2) - np.outer(_e, _e) - _B @ _B.T))
eq("residual eig 0", float(_cov[0]), 0.0, 1e-12)
eq("residual eig 1-mu", float(_cov[1]), 1 - 2 / math.pi, 1e-12)
# 約束の確認：演習13.7でワルドに帰無仮説側の情報量を使うと値が変わる（定義の標準は全体側）
eq("Wald at theta_hat", 40 * 0.5 ** 2 / (2 * 1.5 ** 2), 2.2222, 1e-3)

if fails:
    print(len(fails), "NG")
    print("\n".join(fails))
    sys.exit(1)
print("check_ch13: all OK")


# 演習13.B1: 片方の群が全部0のときの LR, W, S
import math as _m
for _n, _y in ((5, 0.4), (20, 3.0)):
    _x, _l0 = 0.0, _y / 2
    _lr = 2 * _n * (_y * _m.log(_y / _l0))
    assert abs(_lr - 2 * _n * _y * _m.log(2)) < 1e-9
    assert abs(_n * (_x - _y) ** 2 / (_x + _y) - _n * _y) < 1e-9
    assert abs(_n * ((_x - _l0) ** 2 + (_y - _l0) ** 2) / _l0 - _n * _y) < 1e-9
