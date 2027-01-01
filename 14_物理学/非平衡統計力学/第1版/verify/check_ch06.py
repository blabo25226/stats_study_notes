"""第6章の本文と解答の数値、恒等式、反例の確認。本文の式の写しではなく、別の方法
（行列指数関数、数値微分、傾けた行列の固有値、数値最適化、常微分方程式の数値解、乱数で作った行列）
で同じ値が出ることを確かめる。"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import minimize, minimize_scalar

rng = np.random.default_rng(606)
kB, e = 1.380649e-23, 1.602176634e-19


def close(a, b, tol=1e-8):
    assert np.allclose(a, b, atol=tol, rtol=tol), (a, b)


def lyap(M, a):
    """M C + C M^T = a の解。"""
    return solve_continuous_lyapunov(M, a)


def sym(A):
    return (A + A.T) / 2


# ---- 例題 6.1（空気の区画）
n = 1.0e5 / (kB * 300)
close(n, 2.41e25, 5e-3)
close(n * 1e-18, 2.4e7, 2e-2)
close(1 / np.sqrt(n * 1e-18), 2e-4, 5e-2)
close(1e-6 / 6.8e-8, 14.7, 1e-2)

# ---- 収支の式：1次元の場で、保存則を数値微分して恒等式を確かめる
x, t = sp.symbols("x t")
T = 300 + 5 * sp.sin(x) * sp.cos(t)
mu = sp.cos(2 * x) / 3
Ju, Jn = sp.sin(3 * x), sp.cos(x)
dtu, dtn = -sp.diff(Ju, x), -sp.diff(Jn, x)
lhs = dtu / T - mu / T * dtn + sp.diff((Ju - mu * Jn) / T, x)
rhs = Ju * sp.diff(1 / T, x) + Jn * sp.diff(-mu / T, x)
for xv in (0.3, 1.7):
    close(float((lhs - rhs).subs({x: xv, t: 0.4})), 0, 1e-12)
# 熱の流れへの取り替え
Tx = sp.Function("T")(x)
mx = sp.Function("m")(x)
A = sp.Matrix([[1, -mx], [0, 1]])
X = sp.Matrix([sp.diff(1 / Tx, x), sp.diff(-mx / Tx, x)])
Xp = A.inv().T * X
assert sp.simplify(Xp[0] - sp.diff(1 / Tx, x)) == 0
assert sp.simplify(Xp[1] + sp.diff(mx, x) / Tx) == 0

# ---- 定理 6.psd と反例
for _ in range(200):
    L = rng.normal(size=(2, 2))
    a, b, c, d = L.ravel()
    th = np.linspace(0, np.pi, 20001)
    v = np.array([np.cos(th), np.sin(th)])
    mn = np.einsum("ik,ij,jk->k", v, L, v).min()
    cond = a >= 0 and d >= 0 and 4 * a * d >= (b + c) ** 2
    if abs(mn) > 1e-6:
        assert cond == (mn >= 0)
L, Am = np.array([[2.0, 1], [1, 2]]), np.diag([1.0, 2])
close(Am @ L, [[2, 1], [2, 4]])
N_ = np.array([[0.0, 1], [-1, 0]])
Lp = np.linalg.inv(np.eye(2) + N_)
close(Lp, 0.5 * np.array([[1, -1], [1, 1]]))
for _ in range(5):
    Xv = rng.normal(size=2)
    J = Xv
    close(J @ (Xv + N_ @ J), J @ Xv)
    close(Lp @ (Xv + N_ @ J), J)

# ---- 相反関係 (イ)：乱数で作った可逆な系と、反例
for _ in range(20):
    B = rng.normal(size=(3, 3))
    C = B @ B.T + np.eye(3)
    S = rng.normal(size=(3, 3))
    D = S @ S.T + 0.1 * np.eye(3)
    M = D @ np.linalg.inv(C)          # M C = D は対称
    a = M @ C + C @ M.T
    close(lyap(M, a), C, 1e-7)
    for s in (0.3, 2.0):
        Ct = expm(-M * s) @ C
        close(Ct, Ct.T, 1e-7)
        assert np.linalg.eigvalsh(sym(C - expm(-M * s) @ C @ expm(-M.T * s))).min() > -1e-9
    close(M @ C, a / 2, 1e-7)
    assert np.linalg.eigvalsh(sym(M @ C)).min() > 0
M = np.array([[2.0, 1], [1, 2]])
close(expm(-M), expm(-M).T)
c = 0.7
M = np.array([[1, c], [-c, 1]])
close(lyap(M, 2 * np.eye(2)), np.eye(2))
Ct = expm(-M * 0.8)
R = np.array([[np.cos(0.56), -np.sin(0.56)], [np.sin(0.56), np.cos(0.56)]])
close(Ct, np.exp(-0.8) * R)
assert not np.allclose(Ct, Ct.T)
M = np.diag([1.0, 2])
close(M @ np.linalg.inv(np.array([[2.0, 1], [1, 2]])), np.array([[2, -1], [-2, 4]]) / 3)

# ---- 振動子（k_B=1）
k, m, ga, Tt = 2.0, 0.5, 0.8, 1.7
M = np.array([[0, -1], [k / m, ga / m]])
a = np.diag([0, 2 * ga * Tt / m**2])
C = lyap(M, a)
close(C, np.diag([Tt / k, Tt / m]))
g = np.diag([k / Tt, m / Tt])
Lm = M @ np.linalg.inv(g)
close(Lm, [[0, -Tt / m], [Tt / m, ga * Tt / m**2]])
E = np.diag([1.0, -1])
for s in (0.2, 1.5):
    Ct = expm(-M * s) @ C
    close(Ct, E @ Ct.T @ E)
Xv = -g @ np.array([0.4, -0.9])
close(Xv @ Lm @ Xv, ga * 0.9**2 / Tt)

# ---- 磁場の中の荷電ブラウン粒子（演習 C1、k_B=1）
q, B, m, ga, Tt = 1.3, 0.9, 0.7, 0.5, 2.0


def Mb(B):
    return np.array([[ga, -q * B], [q * B, ga]]) / m


# 運動方程式 m dv/dt = q v x B - gamma v を外積から作って行列と比べる
for v in np.eye(2):
    f = q * np.cross([v[0], v[1], 0], [0, 0, B])[:2] - ga * v
    close(f / m, -Mb(B) @ v)
a = 2 * ga * Tt / m**2 * np.eye(2)
C = lyap(Mb(B), a)
close(C, Tt / m * np.eye(2))
LB = Mb(B) @ C
close(LB, Tt / m**2 * np.array([[ga, -q * B], [q * B, ga]]))
close(LB, (Mb(-B) @ C).T)
assert not np.allclose(Mb(B) @ C, C @ Mb(B).T)
close(expm(-Mb(B) * 0.6) @ C, (expm(-Mb(-B) * 0.6) @ C).T)
# 一定の電場：数値積分の定常値とドルーデの式
Ev = np.array([0.4, -1.1])
sol = solve_ivp(lambda s, v: -Mb(B) @ v + q * Ev / m, (0, 80), [0, 0], rtol=1e-11, atol=1e-13)
tau = m / ga
h = q * B * tau / m
drude = q * tau / m / (1 + h**2) * np.array([[1, h], [-h, 1]]) @ Ev
close(sol.y[:, -1], drude, 1e-7)
close(e * 1 * 2.5e-14 / 9.11e-31, 4.4e-3, 2e-3)

# ---- 時間反転の命題：調和ポテンシャル＋磁場の力学で E_B[a_i(t)a_j(0)] を比べる（状態 x,y,vx,vy）
def Ah(B):
    Z = np.zeros((2, 2))
    return np.block([[Z, np.eye(2)], [-np.diag([1.0, 2.5]), np.array([[0, B], [-B, 0]])]])


C4 = np.diag([1.0, 1 / 2.5, 1, 1])
E4 = np.diag([1.0, 1, -1, -1])
close(Ah(0.8) @ C4 + C4 @ Ah(0.8).T, 0)           # 平衡の分布は不変
for s in (0.4, 2.2):
    close(E4 @ expm(Ah(0.8) * s) @ E4, expm(-Ah(-0.8) * s))
    close(expm(Ah(0.8) * s) @ C4, E4 @ (expm(Ah(-0.8) * s) @ C4).T @ E4)

# ---- 熱電：散逸の分解とトムソンの式（記号計算）
j = sp.symbols("j")
T = sp.Function("T")(x)
S = sp.Function("S")(T)
se, ka = sp.symbols("sigma kappa", positive=True)
Em = j / se + S * sp.diff(T, x)
Jq = T * S * j - ka * sp.diff(T, x)
assert sp.simplify(Jq * sp.diff(1 / T, x) + j * Em / T - (j**2 / (se * T) + ka * sp.diff(T, x) ** 2 / T**2)) == 0
heat = -sp.diff(Jq, x) + Em * j
thom = j**2 / se - T * S.diff(x) / sp.diff(T, x) * j * sp.diff(T, x) + sp.diff(ka * sp.diff(T, x), x)
assert sp.simplify(sp.expand((heat - thom).doit())) == 0
assert 4 * 2 * 2 >= (1.5 + 0.5) ** 2

# ---- 例題：T型熱電対（基準表の値は文献の表から）
close(273.15 * 39e-6, 1.07e-2, 5e-3)
close(4.279e-3 / 100, 42.8e-6, 1e-3)
close(e * 39e-6, 6.2e-24, 1e-2)
close(e * 39e-6 / kB, 0.45, 1e-2)
close(kB / e, 86.2e-6, 1e-3)
close(-2 * kB / e, -172e-6, 3e-3)
close(-2 * kB / e * 300, -51.7e-3, 1e-3)

# ---- 1準位の素子：傾けた行列の固有値から L、非線形の流れの数値微分と比べる（k_B=1）
gL, gR, eps, T0, mu0 = 1.3, 0.6, 2.2, 1.4, 0.3


def fermi(T, mu):
    return 1 / (np.exp((eps - mu) / T) + 1)


f0 = fermi(T0, mu0)


def current(Xn, Xu):
    TL = 1 / (1 / T0 - Xu)
    muL = TL * (Xn + mu0 / T0)
    jn = gL * gR / (gL + gR) * (fermi(TL, muL) - f0)
    return np.array([jn, eps * jn])


h = 1e-5
Ln = np.column_stack([(current(h, 0) - current(-h, 0)) / (2 * h), (current(0, h) - current(0, -h)) / (2 * h)])
G = gL * gR / (gL + gR)
Lth = G * f0 * (1 - f0) * np.array([[1, eps], [eps, eps**2]])
close(Ln, Lth, 1e-6)


def psi(zn, zu):
    z = zn + eps * zu
    il, ir, ol, or_ = gL * f0, gR * f0, gL * (1 - f0), gR * (1 - f0)
    Mt = np.array([[-(il + ir), il * np.exp(z) + ir], [ol * np.exp(-z) + or_, -(ol + or_)]])
    return np.linalg.eigvals(Mt).real.max()


h = 1e-4
Dm = np.array([[(psi(h, 0) - 2 * psi(0, 0) + psi(-h, 0)) / h**2, (psi(h, h) - psi(h, -h) - psi(-h, h) + psi(-h, -h)) / (4 * h * h)],
               [0, (psi(0, h) - 2 * psi(0, 0) + psi(0, -h)) / h**2]])
Dm[1, 0] = Dm[0, 1]
close(Dm / 2, Lth, 1e-5)
# ゼーベック係数：J_n=0 になる mu_L を数値で解く（q=1）
from scipy.optimize import brentq

dT = 1e-4
muL = brentq(lambda mm: fermi(T0 + dT, mm) - f0, -5, 5, xtol=1e-14)
close(-(muL - mu0) / dT, (eps - mu0) / T0, 1e-3)
# カルノーの比
TL, TR, muL = 2.0, 1.0, 0.3
muR = eps - (eps - muL) * TR / TL
close((muR - muL) / (eps - muL), 1 - TR / TL)

# ---- 回路の例題：複数の出発点から最小化
R = np.array([1.0, 2, 2, 1, 1])


def diss(y):
    a, b = y
    dv = np.array([1 - a, 1 - b, a, b, a - b])
    return np.sum(dv**2 / R) / 300


for y0 in ([0, 0], [1, 1], [-3, 2]):
    r = minimize(diss, y0, method="BFGS", options={"gtol": 1e-12})
    close(r.x, [4 / 7, 3 / 7], 1e-5)
close(diss([4 / 7, 3 / 7]) * 300, 5 / 7)
close(5 / 7 / 300, 2.38e-3, 2e-3)
L = np.array([[1.0, 1], [-1, 1]])
r = minimize_scalar(lambda y: np.array([1, y]) @ L @ np.array([1, y]))
close(r.x, 0, 1e-6)
close((L @ [1, 1])[1], 0)

# ---- 棒の反例：離散化した汎関数を数値最小化（2つの出発点）
T1, T2 = 1.0, 2.0
Ng = 60
xs = np.linspace(0, 1, Ng + 1)


def F(inner):
    Tv = np.concatenate([[T1], inner, [T2]])
    return np.sum((np.diff(np.log(Tv))) ** 2) * Ng


for start in (np.linspace(T1, T2, Ng + 1)[1:-1], np.full(Ng - 1, 1.3)):
    r = minimize(F, start, method="L-BFGS-B", bounds=[(0.5, 3)] * (Ng - 1), options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 100000})
    close(r.x, 2 ** xs[1:-1], 1e-3)
    close(r.fun, np.log(2) ** 2, 1e-6)
lin = F(np.linspace(T1, T2, Ng + 1)[1:-1])
close(lin, (T2 - T1) ** 2 / (T1 * T2), 1e-4)
close(0.5 / np.log(2) ** 2, 1.041, 1e-3)
for rr in (1.05, 1.2):
    close((rr - 1) ** 2 / (rr * np.log(rr) ** 2), 1 + np.log(rr) ** 2 / 12, 1e-4)

# ---- 演習 A
Q = 400 * 1e-4 * 100 / 0.5
close(Q, 8)
xs_ = np.linspace(0, 0.5, 20001)
Tl = 400 - 200 * xs_
close(np.trapz(400 * 1e-4 * (200 / Tl) ** 2, xs_), Q * (1 / 300 - 1 / 400), 1e-6)
close(Q * (1 / 300 - 1 / 400), 1 / 150)
for ab, ok in ((3.99, True), (4.01, False), (-3.99, True)):
    assert (np.linalg.eigvalsh([[4, ab / 2], [ab / 2, 1]]).min() >= 0) == ok
close([40e-6 * 200, 40e-6 * 300 * 2], [8e-3, 0.024])
L = np.array([[3.0, 1], [1, 2]])
A = np.array([[1.0, 0], [-2, 1]])
Lp = A @ L @ A.T
close(Lp, [[3, -5], [-5, 10]])
close(np.linalg.inv(A).T, [[1, 2], [0, 1]])
close(np.linalg.det(Lp), 5)
close(A @ L, [[3, 1], [-5, 0]])

# ---- 演習 B1
for c in (0.0, 0.5, 1.0):
    M = np.array([[3, 1], [c, 2]])
    C = np.diag([2.0, 1])
    a = M @ C + C @ M.T
    close(a, [[12, 1 + 2 * c], [1 + 2 * c, 4]])
    assert np.linalg.eigvalsh(a).min() > 0 and np.linalg.eigvals(M).real.min() > 0
    assert np.allclose(M @ C, (M @ C).T) == (c == 0.5)
close(np.array([[3, 1], [0.5, 2]]) @ np.diag([2.0, 1]), [[6, 1], [1, 2]])
L0 = np.array([[3, 1], [0, 2]]) @ np.diag([2.0, 1])
close(sym(L0), [[6, 0.5], [0.5, 2]])
# ---- 演習 B2：境界値問題を数値で解く
S_, R_, K_, Tc = 4e-4, 0.01, 0.005, 250.0
Ic = S_ * Tc / R_
dTmax = S_**2 * Tc**2 / (2 * R_ * K_)
close([Ic, dTmax], [10, 100])
l_, Ar = 0.01, 1e-4
sig, kap = l_ / (R_ * Ar), K_ * l_ / Ar
jd = Ic / Ar
sol = solve_bvp(lambda s, y: np.vstack([y[1], np.full_like(s, -jd**2 / (sig * kap))]),
                lambda a_, b_: np.array([a_[0] - Tc, b_[0] - Tc - dTmax]),
                np.linspace(0, l_, 50), np.vstack([np.full(50, Tc), np.zeros(50)]), tol=1e-10)
close(Ar * (S_ * Tc * jd - kap * sol.sol(0)[1]), 0, 1e-6)
# ---- 演習 B3
for _ in range(10):
    gs, es = rng.uniform(0.1, 1, 2), rng.uniform(-3, 3, 2)
    Lm = sum(gk * np.array([[1, ek], [ek, ek**2]]) for gk, ek in zip(gs, es))
    close(np.linalg.det(Lm), gs.prod() * (es[0] - es[1]) ** 2)
    Tt, muv = 1.3, 0.4
    # J_n = 0 のもとでの熱の流れ：線形の方程式を解く
    Xu = 1e-3
    Xn = -Lm[0, 1] * Xu / Lm[0, 0]
    Ju = Lm[1] @ [Xn, Xu]
    dT = Xu * Tt**2                       # X_u = 1/T_R - 1/T_L ~ dT/T^2
    close(Ju / dT, gs.prod() * (es[0] - es[1]) ** 2 / (Tt**2 * gs.sum()))
# ---- 演習 B4
T1, T2 = 400.0, 100.0
r = minimize_scalar(lambda Tm: (T1 - Tm) * (1 / Tm - 1 / T1) + (Tm - T2) * (1 / T2 - 1 / Tm), bounds=(T2, T1), method="bounded", options={"xatol": 1e-9})
close(r.x, np.sqrt(T1 * T2), 1e-6)

# ---- 演習 C2
w1, w2 = (4.0, 1.0), (1.0, 1.0)


def phi(a, b):
    return (a - b) * np.log(a / b)


def ep(p1):
    return sum(phi((1 - p1) * u, p1 * d) for u, d in (w1, w2))


pst = 5 / 7
close((1 - pst) * 5, pst * 2)
der = (ep(pst + 1e-6) - ep(pst - 1e-6)) / 2e-6
close(der, -(5 * np.log(8 / 5) + 2 * np.log(2 / 5)), 1e-6)
assert der < 0
r = minimize_scalar(ep, bounds=(0.01, 0.99), method="bounded", options={"xatol": 1e-10})
assert r.x > pst
# 2次の展開と最小点：乱数の3状態の網
pi0 = np.array([0.2, 0.3, 0.5])
edges = [(0, 1), (1, 2), (0, 2)]
ce = np.array([0.7, 1.1, 0.4])
de = np.array([1.0, 0.5, -0.3])


def ep3(y, X):
    h2 = -(pi0[0] * y[0] + pi0[1] * y[1]) / pi0[2]
    p = pi0 * (1 + np.array([y[0], y[1], h2]))
    out = 0
    for (u, v), c_, d_ in zip(edges, ce, de):
        out += phi(p[u] * c_ / pi0[u] * np.exp(X * d_ / 2), p[v] * c_ / pi0[v] * np.exp(-X * d_ / 2))
    return out


def stationary(X):
    Qm = np.zeros((3, 3))
    for (u, v), c_, d_ in zip(edges, ce, de):
        Qm[u, v] = c_ / pi0[u] * np.exp(X * d_ / 2)
        Qm[v, u] = c_ / pi0[v] * np.exp(-X * d_ / 2)
    Qm -= np.diag(Qm.sum(1))
    w, vec = np.linalg.eig(Qm.T)
    p = vec[:, np.argmin(abs(w))].real
    return p / p.sum()


for X in (0.1, 0.01):
    r = minimize(ep3, [0, 0], args=(X,), method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-18, "maxiter": 20000})
    hs = stationary(X) / pi0 - 1
    assert np.abs(r.x - hs[:2]).max() < 3 * X**2
    quad = sum(c_ * (hs[u] - hs[v] + X * d_) ** 2 for (u, v), c_, d_ in zip(edges, ce, de))
    assert abs(ep3(hs[:2], X) - quad) < 5 * X**3

# ---- 演習 D1
x_opt = brentq(lambda v: v * np.tanh(v / 2) - 2, 1, 5)
close(x_opt, 2.399, 1e-3)
val = x_opt**2 * np.exp(x_opt) / (np.exp(x_opt) + 1) ** 2
close(val, 0.439, 2e-3)
for _ in range(2000):
    nl = rng.integers(1, 5)
    Gk = rng.uniform(0.1, 1, nl)
    dk = rng.uniform(-8, 8, nl)
    w = Gk * np.exp(dk) / (np.exp(dk) + 1) ** 2
    cph = rng.uniform(0.01, 1)
    mean = w @ dk / w.sum()
    var = w @ (dk - mean) ** 2 / w.sum()
    zt = mean**2 / (var + cph / w.sum())
    assert zt <= val * Gk.sum() / cph + 1e-9
    # ZT を流れの定義から組み立てて比べる（k_B = T = q = 1）
    Lm = sum(wk * np.array([[1, d_], [d_, d_**2]]) for wk, d_ in zip(w, dk))
    sigma_e, seeb = Lm[0, 0], Lm[0, 1] / Lm[0, 0]
    kappa = Lm[1, 1] - Lm[0, 1] ** 2 / Lm[0, 0]
    close(sigma_e * seeb**2 / (kappa + cph), zt, 1e-7)
# (3)：最大の区間の端は、2次式 h の2根（和と積の式）。出発点を変えた数値の最大化で確かめる
from scipy.integrate import quad
from scipy.optimize import minimize
for pw, b_ in ((0, 0.1), (1, 0.5), (2, 0.05)):
    def mom(lo, hi):
        return [quad(lambda x: x**(pw + n) * np.exp(-x) / (1 + np.exp(-x)) ** 2, lo, hi,
                     epsabs=0, epsrel=1e-12)[0] for n in range(3)]
    def neg(v):
        m0, m1, m2 = mom(np.exp(v[0]), np.exp(v[0]) + np.exp(v[1]))
        return -np.log(m1**2 / (m0 * (m2 + b_)))
    for start in ((-1.0, 0.0), (0.5, 1.5)):
        r = minimize(neg, start, method="Nelder-Mead",
                     options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000})
        lo, hi = np.exp(r.x[0]), np.exp(r.x[0]) + np.exp(r.x[1])
        m0, m1, m2 = mom(lo, hi)
        close(lo + hi, 2 * (m2 + b_) / m1, 1e-5)
        close(lo * hi, (m2 + b_) / m0, 1e-5)
# ---- 反例 6.c2（(C2) だけを外す）
c_ = 0.7
Mr = np.array([[1, c_], [-c_, 1]])
assert np.abs(expm(-Mr * 0.8) - expm(-Mr * 0.8).T).max() > 0.1
close([Mr[0, 1], Mr[1, 0]], [c_, -c_])

# ---- 演習 B5
cc, Kc, Ta, Tb = 3.0, 0.7, 400.0, 250.0
sol5 = solve_ivp(lambda s, y: [-Kc * (y[0] - y[1]) / cc, Kc * (y[0] - y[1]) / cc,
                               Kc * (y[0] - y[1]) ** 2 / (y[0] * y[1])], (0, 60), [Ta, Tb, 0], rtol=1e-11, atol=1e-13)
Tbar = (Ta + Tb) / 2
close(sol5.y[2, -1], cc * np.log(Tbar**2 / (Ta * Tb)), 1e-7)
Sf = lambda al: cc * np.log(Tbar + al / cc) + cc * np.log(Tbar - al / cc)
g5 = -(Sf(1.0) - 2 * Sf(0.0) + Sf(-1.0))
close(g5, 2 / (cc * Tbar**2), 1e-3)
close((2 * Kc / cc) / (2 / (cc * Tbar**2)), Kc * Tbar**2)

# ---- 演習 C3（乱数の行列。E=diag(1,-1,1)）
E3 = np.diag([1.0, -1, 1])
for _ in range(20):
    B = rng.normal(size=(3, 3))
    Cm = B @ B.T + np.eye(3)
    S = rng.normal(size=(3, 3))
    Dm = S @ S.T + 0.1 * np.eye(3)
    Am = rng.normal(size=(3, 3))
    Am = Am - Am.T
    Mm = (Dm + Am) @ np.linalg.inv(Cm)
    Cp = E3 @ Cm @ E3
    Lp_ = E3 @ (Mm @ Cm).T @ E3
    Mp = Lp_ @ np.linalg.inv(Cp)
    for tt in (0.3, 1.1):
        close(expm(-Mp * tt) @ Cp, E3 @ (expm(-Mm * tt) @ Cm).T @ E3, 1e-7)
    close(sym(Lp_), E3 @ Dm @ E3, 1e-7)
    close((Lp_ - Lp_.T) / 2, -E3 @ Am @ E3, 1e-7)

print("check_ch06: all assertions passed")
