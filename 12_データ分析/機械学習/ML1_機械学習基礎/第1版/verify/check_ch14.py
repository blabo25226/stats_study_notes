"""第14章の数値と恒等式の検算。本文の式を、厳密な有理数の計算、数値積分、総当たり、乱数の行列など
別の方法でも確かめる。不一致なら非0で終わる。"""
import itertools
from fractions import Fraction as F

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

rng = np.random.default_rng(14)


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def R(n, p, r2, s2=1):
    if p <= n - 2:
        return F(s2) * p / (n - p - 1)
    if p >= n + 2:
        return F(r2) * (1 - F(n, p)) + F(s2) * n / (p - n - 1)
    return None


# ---------- 冒頭の表 ----------
for p, v in zip([10, 20, 30, 38, 42, 46, 50, 82, 200], [0.34, 1.05, 3.33, 38, 40.2, 8.65, 5.44, 3.54, 4.25]):
    assert abs(float(R(40, p, 5)) - v) < 0.051 and (abs(float(R(40, p, 5)) - v) < 0.0051 or v in (38, 40.2)), (p, v, float(R(40, p, 5)))

# ---------- 命題14.2, 14.3（最小ノルムと勾配降下） ----------
X = rng.standard_normal((4, 7))
y = rng.standard_normal(4)
b = np.linalg.pinv(X) @ y
np.testing.assert_allclose(b, X.T @ np.linalg.solve(X @ X.T, y))
# 数値の最小化：制約 Xb=y のもとでノルム最小
res = minimize(lambda z: z @ z, np.zeros(7), jac=lambda z: 2 * z,
               constraints={"type": "eq", "fun": lambda z: X @ z - y, "jac": lambda z: X}, method="SLSQP",
               options={"ftol": 1e-14, "maxiter": 500})
np.testing.assert_allclose(res.x, b, atol=1e-6)
# 階数落ちの行列でも X^+y に収束
for Xd in (X, rng.standard_normal((6, 2)) @ rng.standard_normal((2, 5))):
    yd = rng.standard_normal(Xd.shape[0])
    eta = 1.9 / np.linalg.svd(Xd, compute_uv=False)[0] ** 2
    z = np.zeros(Xd.shape[1])
    for _ in range(200000):
        g = Xd.T @ (yd - Xd @ z)
        z = z + eta * g
        if np.linalg.norm(g) < 1e-12:
            break
    np.testing.assert_allclose(z, np.linalg.pinv(Xd) @ yd, atol=1e-7)


def gd(X, y, b0, eta, k):
    X = np.array(X, float)
    z = np.array(b0, float)
    out = [z]
    for _ in range(k):
        z = z + eta * X.T @ (np.atleast_1d(y) - X @ z)
        out.append(z)
    return out


o = gd([[1, 2]], 5, [0, 0], 0.1, 60)
np.testing.assert_allclose(o[3], (1 - 0.5 ** 3) * np.array([1, 2]))
np.testing.assert_allclose(o[-1], [1, 2])
np.testing.assert_allclose(gd([[1, 2]], 5, [2, -1], 0.1, 60)[-1], [3, 1])
o = gd([[1, 2]], 5, [0, 0], 0.4, 4)
np.testing.assert_allclose(o[1], [2, 4])
np.testing.assert_allclose(o[2], [0, 0], atol=1e-12)
assert [float(np.array(v) @ [2, -1]) for v in ([5, 0], [1, 2], [-995, 500])] == [10, 0, -2490]
np.testing.assert_allclose(np.linalg.pinv(np.array([[1.0], [1.0]])) @ [0, 2], [1])

# 演習 A2
np.testing.assert_allclose(np.linalg.pinv(np.array([[1.0, 2, 2]])) @ [9], [1, 2, 2])
np.testing.assert_allclose(gd([[1, 2, 2]], 9, [0, 0, 0], 1 / 9, 3)[1], [1, 2, 2])
o = gd([[1, 2, 2]], 9, [0, 0, 0], 2 / 9, 2)
np.testing.assert_allclose(o[1], [2, 4, 4])
np.testing.assert_allclose(o[2], 0, atol=1e-12)
np.testing.assert_allclose(gd([[1, 2, 2]], 9, [0, 1, -1], 1 / 9, 5)[-1], [1, 3, 1])

# ---------- 補題14.4：逆の対角成分と E[1/chi2] ----------
G = rng.standard_normal((7, 4))
Gi = np.linalg.inv(G.T @ G)
for j in range(4):
    Gm = np.delete(G, j, 1)
    res_ = G[:, j] - Gm @ np.linalg.lstsq(Gm, G[:, j], rcond=None)[0]
    close(Gi[j, j], 1 / (res_ @ res_))
for nu in (3, 4, 7, 12):
    close(quad(lambda t: chi2.pdf(t, nu) / t, 0, np.inf)[0], 1 / (nu - 2), 1e-7)
for nu in (1, 2):  # 下端を小さくすると発散
    v = [quad(lambda t: chi2.pdf(t, nu) / t, e, np.inf, limit=500)[0] for e in (1e-2, 1e-4, 1e-6)]
    assert v[2] - v[1] > 0.9 * (v[1] - v[0]) > 0


# ---------- 定理14.6 の分解と乱数の確認 ----------
for n, p in ((5, 9), (9, 5)):
    X = rng.standard_normal((n, p))
    beta, eps = rng.standard_normal(p), rng.standard_normal(n)
    Xp = np.linalg.pinv(X)
    P = Xp @ X
    close(np.sum((Xp @ (X @ beta + eps) - beta) ** 2),
          np.sum(((np.eye(p) - P) @ beta) ** 2) + np.sum((Xp @ eps) ** 2))
    close(np.trace(Xp @ Xp.T), np.trace(np.linalg.inv(X.T @ X if p <= n else X @ X.T)))


def mc(n, p, beta, reps, design=None, noise=None):
    X = rng.standard_normal((reps, n, p)) if design is None else design
    eps = rng.standard_normal((reps, n)) if noise is None else noise
    bh = (np.linalg.pinv(X) @ (X @ beta + eps)[..., None])[..., 0]
    return bh


def agree(v, th, k=4.5):
    se = v.std(ddof=1) / np.sqrt(len(v))
    assert abs(v.mean() - th) <= k * se, (v.mean(), th, se)


# 具体例 n=1, p=3 と E P = (n/p) I
beta = np.array([1.0, -2.0, 0.5])
r2 = beta @ beta
bh = mc(1, 3, beta, 400000)
# n=1,p=3 は誤差の分散が無限大なので、中央値ではなく緩い幅で平均を見る
assert abs(((bh - beta) ** 2).sum(1).mean() - (2 / 3 * r2 + 1)) < 0.08
X = rng.standard_normal((40000, 3, 8))
EP = (np.linalg.pinv(X) @ X).mean(0)
np.testing.assert_allclose(EP, 3 / 8 * np.eye(8), atol=0.01)

# 反例 14.7（正規性）：総当たり（J を全部、ε は2点 ±σ）で厳密に
s = 1.3
tot = 0.0
for J0 in range(3):
    for e in (-s, s):
        x = np.zeros(3)
        x[J0] = np.sqrt(3)
        bh1 = x * (x @ beta + e) / (x @ x)
        tot += np.sum((bh1 - beta) ** 2) / 6
close(tot, 2 / 3 * r2 + s ** 2 / 3)
assert abs(tot - (2 / 3 * r2 + s ** 2)) > 0.5
# 反例 14.8（等方性）：Σ=4I
n, p = 6, 14
beta = rng.standard_normal(p)
beta *= 2 / np.linalg.norm(beta)
bh = mc(n, p, beta, 40000, design=2 * rng.standard_normal((40000, n, p)))
agree(4 * ((bh - beta) ** 2).sum(1), 4 * 4 * (1 - n / p) + n / (p - n - 1))
# 反例 14.9（雑音が x に依存）
gam = np.array([0.7])
X = rng.standard_normal((100, 10, 1))
bh = mc(10, 1, np.array([1.0]), 100, design=X, noise=X @ gam)
np.testing.assert_allclose(((bh - 1) ** 2).sum(1), 0.49)
# 反例 14.10（β を X の後で選ぶ）
X = rng.standard_normal((4, 9))
v = np.linalg.svd(X)[2][-1]
np.testing.assert_allclose(np.linalg.pinv(X) @ (X @ (2 * v)), 0, atol=1e-10)

# ---------- 命題14.11：曲線の形 ----------
p_, r_, s_, n_ = sp.symbols("p r s n", positive=True)
h = r_ ** 2 * (1 - n_ / p_) + s_ ** 2 * n_ / (p_ - n_ - 1)
ps = r_ * (n_ + 1) / (r_ - s_)
assert sp.simplify(sp.diff(h, p_) - n_ * (r_ ** 2 / p_ ** 2 - s_ ** 2 / (p_ - n_ - 1) ** 2)) == 0
q = s_ / r_
assert sp.simplify(h.subs(p_, ps) - r_ ** 2 * (1 + 2 * n_ * q - n_ * q ** 2) / (n_ + 1)) == 0
assert sp.simplify(h - r_ ** 2 - n_ * ((s_ ** 2 - r_ ** 2) * p_ + r_ ** 2 * (n_ + 1)) / (p_ * (p_ - n_ - 1))) == 0
pstar = 41 * np.sqrt(5) / (np.sqrt(5) - 1)
mn = minimize_scalar(lambda x: 5 * (1 - 40 / x) + 40 / (x - 41), bounds=(42, 1000), method="bounded")
close(mn.x, pstar, 1e-4)
assert abs(pstar - 74.2) < 0.05 and abs(mn.fun - 3.51) < 0.005
assert abs(float(R(40, 74, 5)) - 3.509) < 0.0005
assert min(range(42, 2000), key=lambda p: R(40, p, 5)) in (74, 75)
# p>n 側は p=1 に勝たない（r>σ, n>=3）：総当たり
for n in range(3, 60, 4):
    for r2 in (1.01, 1.5, 5, 100):
        assert min(R(n, p, r2) for p in range(n + 2, n + 600)) >= R(n, 1, r2)
assert R(40, 10 ** 5, F(1, 100)) < R(40, 1, F(1, 100))

# 最小特異値の中央値（本文の数値）
for p, v, tol in ((10, 3.6, 0.1), (39, 0.19, 0.01), (40, 0.09, 0.005), (41, 0.18, 0.01), (200, 8.1, 0.06)):
    med = np.median(np.linalg.svd(rng.standard_normal((4000, 40, p)), compute_uv=False)[:, -1])
    assert abs(med - v) <= tol, (p, med)


# ---------- 設定B ----------
def prof(kind):
    D = 400
    w = np.ones(D) if kind == "equal" else 1 / np.arange(1, D + 1) ** 2
    return 5 * w / w.sum()


def B(b2, p, n=40):
    rho2, tail = b2[:p].sum(), b2[p:].sum()
    s2 = 1 + tail
    if p == 0:
        return b2.sum()
    if p <= n - 2:
        return tail + s2 * p / (n - p - 1)
    if p >= n + 2:
        return tail + rho2 * (1 - n / p) + s2 * n / (p - n - 1)
    return np.inf


for kind, vals in (("equal", [5.81, 6.90, 23.4, 28.4, 9.35, 4.61]), ("decay", [0.77, 0.72, 3.73, 5.72, 3.58, 4.61])):
    for p, v in zip([5, 10, 30, 50, 82, 400], vals):
        assert abs(B(prof(kind), p) - v) < (0.051 if v > 20 else 0.0051), (kind, p, B(prof(kind), p))
eq = [B(prof("equal"), p) for p in range(0, 39)]
assert all(x < y for x, y in zip(eq, eq[1:])) and B(prof("equal"), 400) < 5
de = {p: B(prof("decay"), p) for p in range(0, 401)}
assert min(de, key=de.get) in range(6, 14) and min(de[p] for p in range(42, 401)) > min(de[p] for p in range(39))
print("setting B decay: best p", min(de, key=de.get), "min over p>n", min(de[p] for p in range(42, 401)))

# 14.1節：減衰する係数は p=8 まで下がり、p=38 まで上がり、p>=42 でもう一度下がる
assert all(de[p] > de[p + 1] for p in range(8)) and all(de[p] < de[p + 1] for p in range(8, 38))
assert round(de[0], 2) == 5 and round(de[8], 1) == 0.7 and de[42] > de[43] > de[50]
# 演習14-B3(3)：p<=10 の式と、p=1..100 の最小が p=10
b3 = np.r_[np.full(10, 0.4), np.zeros(90)]
for p in range(11):
    close(B(b3, p), (156 - 14.6 * p) / (39 - p))
assert min(range(1, 101), key=lambda p: B(b3, p)) == 10
# 反例（等方性を外す）：b^ = g^/2（g は係数 2b の標準の場合の解）
n_, p_, r2_, s2_ = sp.symbols("n p r2 s2", positive=True)
iso = (4 * r2_ * (1 - n_ / p_) + s2_ * n_ / (p_ - n_ - 1)) / 4
assert sp.simplify(iso - (r2_ * (1 - n_ / p_) + s2_ * n_ / (4 * (p_ - n_ - 1)))) == 0

# ---------- 定理14.13（Ridge） ----------
lam, a, d, s2 = sp.symbols("lam a d s2", positive=True)
hl = (lam ** 2 * a + s2 * d) / (d + lam) ** 2
assert sp.simplify(sp.diff(hl, lam) - 2 * d * (lam * a - s2) / (d + lam) ** 3) == 0
assert sp.simplify(hl.subs(lam, s2 / a) - s2 / (d + s2 / a)) == 0
# 固定した β（偏った向き）でも λ* が最良：同じ乱数で比べる
n, p, r2 = 12, 12, 3.0
beta = np.zeros(p)
beta[0] = np.sqrt(r2)
X = rng.standard_normal((100000, n, p))
y = X @ beta + rng.standard_normal((100000, n))
Xt = X.transpose(0, 2, 1)
G = Xt @ X


def ridge_err(l):
    return ((np.linalg.solve(G + l * np.eye(p), Xt @ y[..., None])[..., 0] - beta) ** 2).sum(1)


ls = p / r2
es = ridge_err(ls)
for l in (ls / 2, ls * 2):
    d_ = es - ridge_err(l)
    assert d_.mean() < -3 * d_.std() / np.sqrt(len(d_))
ev = np.linalg.eigvalsh(G)
agree(es - (1 / (ev + ls)).sum(1), 0.0)
assert es.mean() <= r2
# 本文の n=40 の値
for p, v in ((38, 1.7), (40, 1.8), (42, 1.9)):
    sv = np.linalg.svd(rng.standard_normal((20000, 40, p)), compute_uv=False) ** 2
    lv = p / 5
    val = ((1 / (sv + lv)).sum(1) + max(p - 40, 0) / lv).mean()
    assert abs(val - v) < 0.05, (p, val)
# 反例 14.14：Σ=diag(1,0) では σ²/r² が 2σ²/r² より良い
x = rng.standard_normal((200000, 5))
r = 1.0
yy = x * r + rng.standard_normal((200000, 5))
sxx, sxy = (x * x).sum(1), (x * yy).sum(1)
d_ = (sxy / (sxx + 1) - r) ** 2 - (sxy / (sxx + 2) - r) ** 2
assert d_.mean() < -4 * d_.std() / np.sqrt(len(d_))


# ---------- 命題14.15（n を増やす） ----------
def Rn(n, p=50, r2=5):
    return R(n, p, r2)


for n in range(1, 48):
    diff = Rn(n + 1) - Rn(n)
    assert diff == -F(5, 50) + F(49, (48 - n) * (49 - n))
    assert (diff > 0) == ((48 - n) * (49 - n) < 490) == (27 <= n <= 47)
assert Rn(27) == F(5 * 23, 50) + F(27, 22) and abs(float(Rn(27)) - 3.53) < 0.005
assert Rn(35) == 4 and abs(float(Rn(47)) - 23.8) < 0.05 and abs(float(Rn(48)) - 48.2) < 1e-12
assert all(Rn(n) is None for n in (49, 50, 51)) and Rn(52) == 50
assert all(Rn(n + 1) < Rn(n) for n in range(52, 300))
assert 1 + Rn(28) == F(68, 15) and 1 + Rn(35) == 5

# ---------- 偏り・分散 ----------
n, p = 6, 15
beta = rng.standard_normal(p)
r2 = beta @ beta
bh = mc(n, p, beta, 100000)
np.testing.assert_allclose(bh.mean(0), n / p * beta, atol=0.015)
agree(((bh - n / p * beta) ** 2).sum(1), r2 * n / p * (1 - n / p) + n / (p - n - 1))
close(r2 * (1 - n / p) ** 2 + r2 * n / p * (1 - n / p) + n / (p - n - 1), r2 * (1 - n / p) + n / (p - n - 1))

# ---------- 演習 ----------
assert [R(40, p, 4) for p in (20, 30, 60, 90)] == [F(20, 19), F(10, 3), F(196, 57), F(1340, 441)]
assert F(4) * (1 - F(40, 41)) == F(4, 41)
# B1
assert min(range(42, 3000), key=lambda p: R(40, p, 4)) == 82 and R(40, 82, 4) == F(124, 41)
for p in range(42, 300):
    assert R(40, p + 1, 1) < R(40, p, 1) and R(40, p, 1) - 1 == F(40 * 41, p * (p - 41)) > 0
# B2: n=1 の直接計算（p=5、乱数）
p = 5
beta = rng.standard_normal(p)
bh = mc(1, p, beta, 400000)
u_err = ((bh - beta) ** 2).sum(1)
assert abs(u_err.mean() - ((beta @ beta) * (1 - 1 / p) + 1 / (p - 2))) < 0.03
# B3
b2 = np.r_[np.full(10, 0.4), np.zeros(90)]
close(B(b2, 5), 83 / 34)
close(B(b2, 10), 10 / 29)
close(B(b2, 100), 908 / 295)
assert min(range(42, 101), key=lambda p: B(b2, p)) == 82
close(B(b2, 82), 124 / 41)
# C2
n, p, r2 = 40, 82, F(4)
m = r2 * F(n, p) + F(n, p - n - 1)
qq = r2 * F(n, p)
assert qq / m == F(2, 3) and r2 - qq ** 2 / m == F(332, 123)
mc_c = minimize_scalar(lambda c: c * c * float(m) - 2 * c * float(qq) + 4)
close(mc_c.x, 2 / 3, 1e-6)
# 平方完成と最良の線形推定量（数値の最小化）
X = rng.standard_normal((3, 6))
a_, s2_ = 0.7, 1.4


def obj(v):
    A = v.reshape(6, 3)
    return a_ * np.sum((A @ X - np.eye(6)) ** 2) + s2_ * np.sum(A ** 2)


res = minimize(obj, np.zeros(18), method="BFGS", options={"gtol": 1e-10})
np.testing.assert_allclose(res.x.reshape(6, 3), X.T @ np.linalg.inv(X @ X.T + s2_ / a_ * np.eye(3)), atol=1e-5)
# σ²=0 の場合の p=n+1
close(float(F(5) * (1 - F(49, 50))), 0.1)

print("ch14 checks passed")
