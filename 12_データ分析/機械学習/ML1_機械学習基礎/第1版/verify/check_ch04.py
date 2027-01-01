"""ML1 第4章の数値・反例・恒等式の検算。不一致があれば assert で止まる（非0で終了）。

本文の式を別の方法（数値最小化、総当たり、数値積分、有限差分、scikit-learn）で確かめる。
"""
import itertools
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, optimize, stats

import sim_ch04

print("numpy", np.__version__, "scipy", scipy.__version__)
rng = np.random.default_rng(20261226)
close = lambda a, b, tol=1e-6: np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol)
Lam = lambda t: 1 / (1 + np.exp(-t))
logit = lambda p: np.log(p / (1 - p))

phi_log = lambda m: np.logaddexp(0, -m)
phi_hin = lambda m: np.maximum(0, 1 - m)
phi_exp = lambda m: np.exp(-m)
phi_sqh = lambda m: np.maximum(0, 1 - m) ** 2
phi_kink = lambda m: np.maximum.reduce([1 - 2 * m, 1 - m / 2, 0 * m])
C = lambda phi, e, a: e * phi(a) + (1 - e) * phi(-a)
ent = lambda e: -sum(p * np.log(p) for p in (e, 1 - e) if p > 0)
Hs = {phi_log: ent, phi_exp: lambda e: 2 * np.sqrt(e * (1 - e)),
      phi_hin: lambda e: 2 * min(e, 1 - e), phi_sqh: lambda e: 4 * e * (1 - e)}

# 定理（母集団の最小点）: 格子の総当たりと比べる
grid = np.linspace(-12, 12, 240001)
for e in [0.0, 0.05, 0.3, 0.5, 0.6, 0.8, 0.99, 1.0]:
    for phi, H in Hs.items():
        v = C(phi, e, grid)
        assert close(v.min(), H(e), 2e-5), (e, v.min(), H(e))
    if 0 < e < 1:
        assert close(grid[C(phi_log, e, grid).argmin()], logit(e), 1e-3)
        assert close(grid[C(phi_exp, e, grid).argmin()], logit(e) / 2, 1e-3)
    mins = grid[C(phi_hin, e, grid) <= 2 * min(e, 1 - e) + 1e-12]
    want = {0.0: (-12, -1), 0.5: (-1, 1), 1.0: (1, 12)}.get(e, (1, 1) if e > .5 else (-1, -1))
    assert close([mins.min(), mins.max()], want, 1e-3), (e, mins.min(), mins.max())
    if 0 < e < 1:
        a = grid[C(phi_sqh, e, grid).argmin()]
        assert close(a, 2 * e - 1, 1e-3)

# 底2の損失は 0-1 損失以上、自然対数は m=0 で下回る
m = np.linspace(-20, 20, 40001)
for f in (lambda t: phi_log(t) / np.log(2), phi_hin, phi_exp):
    assert np.all(f(m) >= (m <= 0) - 1e-12)
assert phi_log(0.0) < 1

# classification-calibrated の条件と反例
def Hminus_minus_H(phi, e):
    v = C(phi, e, grid)
    return v[grid * (2 * e - 1) <= 0].min() - v.min()


for e in [0.0, 0.1, 0.45, 0.55, 0.9, 1.0]:
    for phi in (phi_log, phi_hin, phi_exp, phi_sqh):
        assert Hminus_minus_H(phi, e) > 1e-4, (e, phi)
    assert close(Hminus_minus_H(lambda t: t ** 2, e), 0)
    assert close(Hminus_minus_H(lambda t: (t ** 2 - 1) ** 2 * np.exp(-t), e), 0)
v = C(phi_kink, 0.6, grid)
assert close(grid[v.argmin()], 0) and np.sum(v <= v.min() + 1e-12) == 1
# 演習 C3: 最小点の全体
g2 = np.linspace(-6, 6, 120001)
for e, want in [(0, (-6, -2)), (.1, (-2, -2)), (.2, (-2, 0)), (.5, (0, 0)), (.7, (0, 0)),
                (.8, (0, 2)), (.9, (2, 2)), (1, (2, 6))]:
    v = C(phi_kink, e, g2)
    mins = g2[v <= v.min() + 1e-10]
    assert close([mins.min(), mins.max()], want, 1e-3), (e, mins.min(), mins.max())

# 超過リスクの不等式: 乱数の離散分布で総当たり
def excess(eta, w, f, c, phi):
    z1 = np.sum(w * np.abs(2 * eta - 1) * (c != (eta > .5)))
    zphi = np.sum(w * (C(phi, eta, f) - np.array([Hs[phi](e) for e in eta])))
    return z1, zphi


worst = {"hin": -9, "log": -9, "exp": -9, "sqh": -9}
for it in range(20000):
    k = rng.integers(1, 5)
    eta = rng.choice([0, 1, .5, rng.random(), rng.random()], size=k)
    w = rng.dirichlet(np.ones(k))
    f = rng.choice([0.0, 1.0, -1.0], size=k) if it % 4 == 0 else rng.normal(0, rng.choice([.01, .3, 3]), size=k)
    c = np.where(f > 0, 1, np.where(f < 0, 0, rng.integers(0, 2, size=k)))
    for key, phi, psi in [("hin", phi_hin, lambda d: d), ("log", phi_log, lambda d: np.sqrt(2 * d)),
                          ("exp", phi_exp, lambda d: np.sqrt(2 * d)), ("sqh", phi_sqh, np.sqrt)]:
        a, b = excess(eta, w, f, c, phi)
        worst[key] = max(worst[key], a - psi(max(b, 0)))
assert max(worst.values()) <= 1e-9, worst
# 定数 sqrt2 は改良できない（eta=1/2+d, f=0, c=0）
d = 1e-4
a, b = excess(np.array([.5 + d]), np.array([1.0]), np.array([0.0]), np.array([0]), phi_log)
assert close(a / np.sqrt(b), np.sqrt(2), 1e-4)
# 底2の定数
for _ in range(1000):
    e, f = rng.random(), rng.normal()
    a, b = excess(np.array([e]), np.array([1.0]), np.array([f]), np.array([int(f > 0)]), phi_log)
    assert a <= np.sqrt(2 * np.log(2) * b / np.log(2)) + 1e-9
# ピンスカー
for e in np.linspace(0, 1, 201):
    q = np.linspace(1e-6, 1 - 1e-6, 2001)
    kl = -ent(e) - e * np.log(q) - (1 - e) * np.log(1 - q)
    assert np.all(kl - 2 * (e - q) ** 2 >= -1e-12)
# 例題（3つの超過リスク）
assert close(ent(.8), .5004, 5e-5) and close(np.log(2) - ent(.8), .1927, 1e-4)

# 負の対数尤度 = ロジスティック損失の和
X = rng.normal(size=(30, 2)); th = rng.normal(size=3); y = rng.integers(0, 2, 30)
A = np.c_[np.ones(30), X]; p = Lam(A @ th)
assert close(-np.sum(stats.bernoulli.logpmf(y, p)), np.sum(phi_log((2 * y - 1) * (A @ th))))

# 制限したクラスの反例
for phi in (phi_log, phi_hin, phi_exp):
    g = lambda b: .6 * phi(b) + .4 * phi(-10 * b)
    bb = np.linspace(-3, 3, 600001)
    assert bb[g(bb).argmin()] < -1e-3
assert close((.6 * phi_log(1e-6) + .4 * phi_log(-1e-5) - np.log(2)) / 1e-6, 1.7, 1e-3)

# 正規モデル: ベイズの定理を直接計算して比べる
mu0, mu1 = np.array([0., 1.]), np.array([1., -1.])
S = np.array([[2., .5], [.5, 1.]]); pi = .3; Si = np.linalg.inv(S)
beta = Si @ (mu1 - mu0); b0 = logit(pi) - .5 * (mu1 @ Si @ mu1 - mu0 @ Si @ mu0)
for x in rng.normal(size=(20, 2)):
    lo = np.log(pi * stats.multivariate_normal.pdf(x, mu1, S) / ((1 - pi) * stats.multivariate_normal.pdf(x, mu0, S)))
    assert close(lo, b0 + x @ beta, 1e-8)
# 演習 A2
b0a = logit(.2) - 2
assert close(b0a, -3.386, 1e-3) and close(-b0a / 2, 1.693, 1e-3)

# 漸近相対効率: 数値積分と、エフロンの表の値
def A_of(D):
    f = lambda x: .5 * (stats.norm.pdf(x, D / 2) + stats.norm.pdf(x, -D / 2)) * Lam(D * x) * (1 - Lam(D * x))
    return integrate.quad(f, -30, 30, epsabs=1e-13)[0]


table = {0.5: 1.000, 1: .995, 1.5: .968, 2: .899, 2.5: .786, 3: .641, 3.5: .486, 4: .343}
for D, v in table.items():
    are = (D ** 2 + 4) * A_of(D)
    assert abs(are - v) < 1.0e-3 and are < 1, (D, are, v)
    # 影響関数の内積の恒等式 E[psi_L psi_R] = E[psi_L^2]
    A_, c = A_of(D), D / 2 + 2 / D
    tot = 0; var = 0
    for lab, mu in ((1, D / 2), (0, -D / 2)):
        Z = 2 * lab - 1
        pL = lambda x: x - c * Z
        pR = lambda x: -(lab - Lam(D * x)) / (A_ * D)
        tot += .5 * integrate.quad(lambda x: stats.norm.pdf(x, mu) * pL(x) * pR(x), -30, 30)[0]
        var += .5 * integrate.quad(lambda x: stats.norm.pdf(x, mu) * pL(x) ** 2, -30, 30)[0]
    assert close(tot, var, 1e-7) and close(var, 1 + 4 / D ** 2, 1e-7)
assert close(A_of(2), .1124, 5e-5)

# 指数分布の例題
s2 = (1 + 1 / 9) / 2; bL = (1 - 1 / 3) / s2; bL0 = -bL * (1 + 1 / 3) / 2
assert close([s2, bL, bL0, -bL0 / bL], [5 / 9, 6 / 5, -4 / 5, 2 / 3])
assert close([Lam(-.8), Lam(-np.log(3) + 4), Lam(1.6)], [.310, .948, .832], 6e-4)
assert close(np.log(3) / 2, .549, 5e-4)


# 罰則つきロジスティック回帰
def J(th, A, y, lam):
    return phi_log((2 * y - 1) * (A @ th)).sum() + lam / 2 * th[1:] @ th[1:]


def fit(A, y, lam, th0=None):
    D = np.diag([0.] + [1.] * (A.shape[1] - 1))
    res = optimize.minimize(J, np.zeros(A.shape[1]) if th0 is None else th0, args=(A, y, lam),
                            jac=lambda t, *a: A.T @ (Lam(A @ t) - y) + lam * D @ t,
                            hess=lambda t, *a: (A.T * (Lam(A @ t) * (1 - Lam(A @ t)))) @ A + lam * D,
                            method="trust-exact", options={"gtol": 1e-10})
    return res.x


try:
    import sklearn
    from sklearn.linear_model import LogisticRegression
    X = rng.normal(size=(60, 3)); y = (rng.random(60) < Lam(X @ [1, -1, .5])).astype(int)
    A = np.c_[np.ones(60), X]
    for lam in (.5, 4.0):
        m_ = LogisticRegression(C=1 / lam, tol=1e-12, max_iter=10000).fit(X, y)
        assert close(np.r_[m_.intercept_, m_.coef_[0]], fit(A, y, lam), 1e-4)
    print("sklearn", sklearn.__version__, ": C=1/lambda で一致")
except ImportError:
    print("sklearn なし: 照合を省略")

# 存在定理の必要性（片方の区分だけ）: 目的関数は切片を増やすと 0 に近づく
A1 = np.c_[np.ones(3), [1., 2., 3.]]
assert J(np.array([50., 0]), A1, np.ones(3), 1.0) < 1e-20

# 演習 B4 と C2
A = np.c_[np.ones(4), [1., 2., 4., 5.]]; y = np.array([0, 0, 1, 1])
for t in (1, 10, 100):
    assert J(t * np.array([-3., 1.]), A, y, 0) < J(.5 * t * np.array([-3., 1.]), A, y, 0)
prev = 0
for lam in (10, 1, .1, .01, .001):
    th = fit(A, y, lam)
    assert close(th[0], -3 * th[1], 1e-6)
    assert close(np.sum(y - Lam(A @ th)), 0, 1e-7)
    assert np.abs(th[1]) <= np.sqrt(2 * 4 * np.log(2) / lam) and th[1] > prev
    prev = th[1]


# ニュートン法の1歩（有限差分で勾配とヘッセ行列を作る）
def newton_fd(A, y, lam, h=1e-4):
    k = A.shape[1]; E = np.eye(k) * h
    g = np.array([(J(E[i], A, y, lam) - J(-E[i], A, y, lam)) / (2 * h) for i in range(k)])
    Hm = np.array([[(J(E[i] + E[j], A, y, lam) - J(E[i] - E[j], A, y, lam) - J(-E[i] + E[j], A, y, lam)
                     + J(-E[i] - E[j], A, y, lam)) / (4 * h * h) for j in range(k)] for i in range(k)])
    return -np.linalg.solve(Hm, g)


A = np.c_[np.ones(5), [-2., -1, 0, 1, 2]]; y = np.array([0, 0, 1, 0, 1])
assert close(newton_fd(A, y, 0), [-.4, .8], 1e-5) and close(newton_fd(A, y, 1.5), [-.4, .5], 1e-5)
A = np.c_[np.ones(5), [-1., -1, 0, 1, 1]]; y = np.array([0, 1, 0, 1, 1])
assert close(newton_fd(A, y, .5), [.4, 2 / 3], 1e-5)   # 演習 A3（(1/4)beta^2 は lambda=1/2）
b = 3.0; seq = []
for _ in range(2):
    p = Lam(b); b = b - (p - .5) / (p * (1 - p)); seq.append(b)
assert close(seq[0], 3 - np.sinh(3)) and close(seq[0], -7.02, 5e-3) and 500 < seq[1] < 600


# ソフトマックス
def softmax_obj(v, X, y, lam):
    P = v.reshape(3, -1); s = P[:, 0] + X[:, None] * P[:, 1]
    return -(s[np.arange(len(y)), y] - scipy.special.logsumexp(s, axis=1)).sum() + lam / 2 * np.sum(P[:, 1:] ** 2)


X = rng.normal(size=40); y = rng.integers(0, 3, 40)
res = optimize.minimize(softmax_obj, np.r_[0, 1, 0, 2, 0, 3.], args=(X, y, 2.0), method="BFGS", options={"gtol": 1e-8})
assert close(res.x.reshape(3, 2)[:, 1].sum(), 0, 1e-5)
# K=2 は2値の lambda/2
y2 = (rng.random(40) < Lam(X)).astype(int)
def two(v):
    s = np.c_[v[0] + v[1] * X, v[2] + v[3] * X]
    return -(s[np.arange(40), y2] - scipy.special.logsumexp(s, axis=1)).sum() + (v[1] ** 2 + v[3] ** 2)  # lambda=2
r2 = optimize.minimize(two, np.zeros(4), method="BFGS", options={"gtol": 1e-9}).x
assert close([r2[2] - r2[0], r2[3] - r2[1]], fit(np.c_[np.ones(40), X], y2, 1.0), 1e-4)
# 演習 B5
par = np.array([[1, 2.], [0, -1], [-1, 2]])
new = par - [0, par[:, 1].mean()]
x = np.linspace(-3, 3, 7)
prob = lambda P: scipy.special.softmax(P[:, 0] + x[:, None] * P[:, 1], axis=1)
assert close(prob(par), prob(new)) and close(prob(par), prob(par - par[0]))
assert close(new[:, 1], [1, -2, 1]) and close([np.sum(par[:, 1] ** 2) / 2, np.sum(new[:, 1] ** 2) / 2], [4.5, 3])

# 演習 A1, B1, B3, C3(2)
assert close([logit(.8), logit(.8) / 2, ent(.8), 2 * np.sqrt(.16)], [1.3862, .6931, .5004, .8], 1e-4)
a, b = excess(np.array([.7, .4]), np.array([.5, .5]), np.array([-.5, -2.]), np.array([0, 0]), phi_hin)
assert close([a, b], [.2, .5])
bP = 3 / 2.5
assert close([bP, -bP * 2.5], [1.2, -3]) and close(3 / np.log(4), 2.164, 1e-3)
xs = np.arange(0, 40)
assert np.all((xs * np.log(4) - 3 > 0) == (1.2 * xs - 3 > 0))
for k in range(6):
    true = stats.poisson.pmf(k, 4) / (stats.poisson.pmf(k, 4) + stats.poisson.pmf(k, 1))
    assert close(true, Lam(k * np.log(4) - 3))
assert close([Lam(5 * np.log(4) - 3), Lam(3)], [.981, .953], 6e-4)
assert close(2 * .7 - 1, .4)
# 例題の1歩の標本：すべての z_i(b0+b x_i)>=0 となる単位ベクトルはない（最尤推定量がある）
xq = np.array([-2., -1, 0, 1, 2]); zq = np.array([-1., -1, 1, -1, 1])
t = np.linspace(0, 2 * np.pi, 200001)
gq = np.max(-zq[:, None] * (np.cos(t) + xq[:, None] * np.sin(t)), axis=0)
assert gq.min() > 0.1
# 判定がスコアの符号に合わない反例（eta=1, f=1, c=0）：ヒンジの超過0、誤りの超過1
assert max(0, 1 - 1) == 0 and np.sqrt(2 * np.log1p(np.exp(-1))) < 1
assert close(np.log(4) - np.log(5), -.2231, 5e-5)
# 例題（3つの超過リスク）の固定設定と両方の不等式
one = (np.array([.8]), np.array([1.0]), np.array([0.0]), np.array([0]))
a_h, b_h = excess(*one, phi_hin)
a_l, b_l = excess(*one, phi_log)
assert close([a_h, b_h, a_l], [.6, .6, .6]) and close(b_l, .1927447570, 1e-9)
assert a_h <= b_h + 1e-12 and a_l <= np.sqrt(2 * b_l)
assert f"{np.sqrt(2 * .1927):.4f}" == "0.6208" and f"{np.sqrt(2 * b_l):.4f}" == "0.6209"

# 反例（ニュートン法）: h(t)=sinh t-2t は t>=3 で増加し h(3)>0、絶対値は毎回 h(3) 以上増える
h = lambda t: np.sinh(t) - 2 * t
tt = np.linspace(3, 30, 10001)
assert h(3) > 0 and np.all(np.diff(h(tt)) > 0) and np.all(np.cosh(tt) - 2 > 0)
prev_b = 3.0
for bn in seq:
    assert bn * prev_b < 0 and abs(bn) >= abs(prev_b) + h(3) - 1e-9
    prev_b = bn

# liblinear は切片にも罰則をかけるので、本文の目的関数と一致しない
try:
    from sklearn.linear_model import LogisticRegression
    X0, y0 = np.zeros((3, 1)), np.array([1, 0, 0])
    for solver, want in (("lbfgs", -np.log(2)), ("liblinear", -.2865)):
        m_ = LogisticRegression(C=1.0, solver=solver, tol=1e-12, max_iter=10000).fit(X0, y0)
        assert close(m_.intercept_[0], want, 1e-3), (solver, m_.intercept_)
except ImportError:
    print("sklearn なし: liblinear の確認を省略")

# n-2 で割る流儀: 群1が 0,2、群0が 0 の3点で境界が動く量
bnd = [.5 - 2 / df * np.log(2) / 1.0 for df in (3, 1)]
assert close(bnd[0] - bnd[1], (2 - 2 / 3) * np.log(2)) and close(bnd[0] - bnd[1], .924, 5e-4)

# エフロンの A0 と本章の V_Delta の関係（割合が等しいとき A0 = 4 V）
for D, A0 in ((2, .450), (2.5, .307), (3, .197), (4, .069)):
    v = integrate.quad(lambda x: np.exp(-D * D / 8) * stats.norm.pdf(x) / np.cosh(D * x / 2), -30, 30)[0]
    assert close(v, 4 * A_of(D), 1e-8) and close(v, A0, 6e-4)

# 表と数値実験の出力の照合: 表を読み、理論値の全部と、シード101・Delta=2 の欄を実験の関数で再計算する
tex = (Path(__file__).resolve().parent.parent / "parts" / "ch04.tex").read_text(encoding="utf-8")
table_block = tex[tex.index(r"\label{tab:04-sim}"):]
table_block = table_block[:table_block.index(r"\bottomrule")]
rows = {int(l.split("&")[0]): [c.strip(" \\") for c in l.split("&")[1:]]
        for l in table_block.splitlines() if l[:1] in "23"}
assert sorted(rows) == [2, 3] and all(len(r) == 4 for r in rows.values())
for D, cells in rows.items():
    assert cells[0] == f"{sim_ch04.theory(D):.3f}"
ratio, se = sim_ch04.normal_job((2.0, 101))[:2]
assert rows[2][1] == f"{ratio:.3f} ({se:.4f})", (rows[2][1], ratio, se)
print("check_ch04: すべて合格")
