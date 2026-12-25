"""第13章「特殊関数と直交多項式」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch13.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch13.py figure   （検算に加えて、図 figs/ch13_bessel.pdf を作り直す）

乱数は使わない。恒等式は sympy、積分と特殊関数は scipy と mpmath で調べる。
有限個の次数・点で調べるだけなので、一般の主張の証明の代わりにはならない。

数値実験1（決定論的。クンマー関数の桁落ち。基準は実行前に固定した）
  対象：M(1,2,-x)=(1-e^{-x})/x を x=10,20,30,40 で、倍精度の部分和で計算する。
  打ち切り：番号が x を超え、次の項の絶対値が和の絶対値の 1e-17 倍より小さくなったら止める。
  基準：クンマー変換 e^{-x}M(1,2,x) の相対誤差がすべての x で 1e-13 以下であること。
        直接の和の相対誤差は、x=40 で 0.1 を超えること（最大の項が約 1e15 で、丸めが 0.1 の程度になると見積もった）。
数値実験2（決定論的。OU過程の初到達時刻のラプラス変換。基準は実行前に固定した）
  対象：theta=D=1、a=0.5、lambda=2。(L-lambda)u=0 を [-8,a] の中心差分で解く（u(-8)=0、u(a)=1）。
  基準：x=-1,0 で、本文の積分の比との差が、刻み h=0.01,0.005 で誤差の比が 3.5 以上 4.5 以下（2次）、h=0.005 で 1e-5 以下。
        左端を切ったことの影響は、左端を -10 にしても値の変化が 1e-5 未満であること（実行後に許容値は変えていない）。
数値実験3（決定論的。CIR過程の生存確率 S(t,x)=P(tau>t) が減る速さ。演習D1。基準は実行前に固定した）
  対象：後退方程式 dS/dt = LS（S(t,a)=0、S(0,x)=1）。等間隔の節点の中心差分（600分割。x=0 の行は
        dS/dt = kappa*m*dS/dx の2次の片側差分で、跳ね返りに当たる）とクランク・ニコルソン法（刻み0.002。
        初めの2刻み分は後退オイラー法の半刻み4回）。kappa=sigma=1 で、(m,a)=(1,1.5)（q=2、x=0 と a/2）、
        (m,a)=(0.25,1)（q=0.5、x=0 と a/2）。
  基準：-(1/2)log(S(10,x)/S(8,x)) と、M(-r/kappa,q,kappa'a)=0 の最小の正の根 r1 との相対差が 1e-3 未満。
"""
import math
import pathlib
import sys

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.sparse.linalg import splu
from scipy.special import (beta as Bfun, erfcx, eval_genlaguerre, eval_hermite, eval_hermitenorm,
                           eval_jacobi, gamma, hyp1f1, iv, jv, ndtr, poch)

HERE = pathlib.Path(__file__).resolve().parent
x, t, a, b = sp.symbols("x t a b")


def near(u, v, tol=1e-9):
    assert abs(u - v) <= tol * max(1.0, abs(v)), (u, v, tol)


# ---------- 13.2 ロドリゲス ----------
def rodrigues(n, fam, al=None, be=None):
    if fam == "He":
        w, Q, c = sp.exp(-x**2 / 2), 1, (-1)**n
    elif fam == "H":
        w, Q, c = sp.exp(-x**2), 1, (-1)**n
    elif fam == "L":
        w, Q, c = x**al * sp.exp(-x), x, sp.Rational(1, sp.factorial(n))
    else:
        w, Q, c = (1 - x)**al * (1 + x)**be, 1 - x**2, sp.Rational((-1)**n, 2**n * sp.factorial(n))
    return sp.expand(sp.simplify(c * sp.diff(w * Q**n, x, n) / w))


AL, BE = sp.Rational(1, 3), sp.Rational(5, 2)
for n in range(5):
    he = rodrigues(n, "He")
    for z in (0.3, 1.7):
        near(float(he.subs(x, z)), eval_hermitenorm(n, z))
        near(float(rodrigues(n, "H").subs(x, z)), eval_hermite(n, z))
        near(float(rodrigues(n, "H").subs(x, z)), 2**(n / 2) * eval_hermitenorm(n, math.sqrt(2) * z))
        near(float(rodrigues(n, "L", AL).subs(x, z)), eval_genlaguerre(n, float(AL), z))
        near(float(rodrigues(n, "J", AL, BE).subs(x, z / 2)), eval_jacobi(n, float(AL), float(BE), z / 2))
    # 微分方程式
    for p, Q, B, lam in ((he, 1, -x, n), (rodrigues(n, "L", AL), x, AL + 1 - x, n),
                         (rodrigues(n, "J", AL, BE), 1 - x**2, BE - AL - (AL + BE + 2) * x, n * (n + AL + BE + 1))):
        assert sp.expand(Q * p.diff(x, 2) + B * p.diff(x) + lam * p) == 0
    # 最高次の係数と端の値
    pj = sp.Poly(rodrigues(n, "J", AL, BE), x)
    assert pj.degree() == n
    assert sp.simplify(pj.LC() - sp.rf(n + AL + BE + 1, n) / (2**n * sp.factorial(n))) == 0
    assert sp.simplify(pj.eval(1) - sp.rf(AL + 1, n) / sp.factorial(n)) == 0
# 二乗ノルム（数値積分）
al, be = 0.4, -0.5
for n in range(5):
    near(quad(lambda z: eval_hermitenorm(n, z)**2 * math.exp(-z * z / 2), -40, 40)[0], math.sqrt(2 * math.pi) * math.factorial(n), 1e-8)
    near(quad(lambda z: eval_genlaguerre(n, al, z)**2 * z**al * math.exp(-z), 0, np.inf)[0], gamma(n + al + 1) / math.factorial(n), 1e-7)
    for al2, be2 in ((0.4, -0.5), (-0.7, -0.3)):   # 2つ目は alpha+beta=-1
        val = quad(lambda z: eval_jacobi(n, al2, be2, z)**2, -1, 1, weight="alg", wvar=(be2, al2))[0]
        h0 = 2**(al2 + be2 + 1) * Bfun(al2 + 1, be2 + 1)
        pin = 1.0 if n == 0 else poch(al2 + 1, n) * poch(be2 + 1, n) / ((2 * n + al2 + be2 + 1) * poch(al2 + be2 + 2, n - 1) * math.factorial(n))
        near(val / h0, pin, 1e-7)
# 反例：w=exp(-x^4) では p_1 と p_3 が直交しない
w4 = sp.exp(-x**4)
p1, p3 = [sp.expand(sp.simplify((-1)**n * sp.diff(w4, x, n) / w4)) for n in (1, 3)]
assert sp.degree(p1, x) == 3 and sp.degree(p3, x) == 9
v13 = quad(sp.lambdify(x, p1 * p3 * w4, "math"), -6, 6)[0]
near(v13, 24 * quad(lambda z: math.exp(-z**4), -6, 6)[0], 1e-7)
# 反例：対数正規の重み
for n in range(6):
    val = quad(lambda s: math.exp(n * s - s * s / 2) * math.sin(2 * math.pi * s), -12, 18, limit=400)[0]
    assert abs(val) < 1e-7 * math.exp(n * n / 2), (n, val)

# ---------- 13.4 母関数・漸化式 ----------
for z, tt in ((0.7, 0.4), (-1.3, -0.6)):
    near(sum(eval_hermitenorm(n, z) * tt**n / math.factorial(n) for n in range(60)), math.exp(z * tt - tt * tt / 2))
    near(sum(eval_genlaguerre(n, 0.4, abs(z)) * tt**n for n in range(120)), (1 - tt)**-1.4 * math.exp(-abs(z) * tt / (1 - tt)))
for n in range(1, 8):
    near(eval_hermitenorm(n + 1, 0.9), 0.9 * eval_hermitenorm(n, 0.9) - n * eval_hermitenorm(n - 1, 0.9))
    near((n + 1) * eval_genlaguerre(n + 1, 0.4, 1.9),
         (2 * n + 0.4 + 1 - 1.9) * eval_genlaguerre(n, 0.4, 1.9) - (n + 0.4) * eval_genlaguerre(n - 1, 0.4, 1.9))


# ---------- 漸近形（n が大きいとき。引用した式の転記を確かめる） ----------
def he_asym_err(n, z):
    """n は偶数。振幅 2^{-n/2} lambda_n e^{z^2/4} で割った誤差（大きな数は対数で扱う）。"""
    logamp = -n / 2 * math.log(2) + math.lgamma(n + 1) - math.lgamma(n // 2 + 1) + z * z / 4
    val = float(mp.sqrt(2)**(-n) * mp.hermite(n, z / mp.sqrt(2)) / mp.exp(logamp))
    return abs(val - math.cos(math.sqrt(n + 0.5) * z - n * math.pi / 2))


def lag_err(n, al, z):
    ap = math.exp(z / 2) * z**(-al / 2 - 0.25) * n**(al / 2 - 0.25) / math.sqrt(math.pi) * math.cos(2 * math.sqrt(n * z) - (al / 2 + 0.25) * math.pi)
    return abs(eval_genlaguerre(n, al, z) - ap) / (math.exp(z / 2) * z**(-al / 2 - 0.25) * n**(al / 2 - 0.25))


def jac_err(n, al, be, th):
    lhs = math.sin(th / 2)**(al + 0.5) * math.cos(th / 2)**(be + 0.5) * eval_jacobi(n, al, be, math.cos(th))
    rhs = math.cos((2 * n + al + be + 1) * th / 2 - (2 * al + 1) * math.pi / 4) / math.sqrt(math.pi * n)
    return abs(lhs - rhs) * math.sqrt(n)


assert max(he_asym_err(n, z) for n in (100, 200, 400) for z in (0.5, 1.0)) < 0.05
assert max(lag_err(1600, 0.4, z) for z in (0.5, 1.0, 2.0)) < 0.05
assert max(jac_err(400, 0.4, -0.3, z) for z in (0.7, 1.5, 2.3)) < 0.01

# 引用・記載した公式の転記の確認（ヤコビの母関数、He の積分表示、D_n）
for al_, be_, z, tt in ((0.4, -0.3, 0.3, 0.4), (1.5, 2.0, -0.7, -0.5)):
    R = math.sqrt(1 - 2 * z * tt + tt * tt)
    near(sum(eval_jacobi(n, al_, be_, z) * tt**n for n in range(80)),
         2**(al_ + be_) / R * (1 + R - tt)**-al_ * (1 + R + tt)**-be_)
    near(sum(eval_jacobi(n, 0, 0, z) * tt**n for n in range(80)), 1 / R)
for n in range(6):
    nodes, wts = np.polynomial.hermite_e.hermegauss(20)
    near(float(((1.3 + 1j * nodes)**n * wts).sum().real) / math.sqrt(2 * math.pi), eval_hermitenorm(n, 1.3))
    near(float(mp.pcfd(n, 1.7)), math.exp(-1.7**2 / 4) * eval_hermitenorm(n, 1.7))


# ---------- 13.5 拡散過程 ----------
y, th, D, kap, m, sg = sp.symbols("y theta D kappa m sigma", positive=True)
s = sp.sqrt(D / th)
q = 2 * kap * m / sg**2
kp = 2 * kap / sg**2
av, bv = 2 * kap * m / sg**2, 2 * kap * (1 - m) / sg**2
for n in range(4):
    p = rodrigues(n, "He").subs(x, y / s)
    assert sp.simplify(-th * y * p.diff(y) + D * p.diff(y, 2) + n * th * p) == 0
    Ln = sum((-1)**k * sp.rf(q - 1 + k + 1, n - k) / (sp.factorial(n - k) * sp.factorial(k)) * (kp * y)**k for k in range(n + 1))
    assert sp.simplify(sp.expand(kap * (m - y) * Ln.diff(y) + sg**2 * y / 2 * Ln.diff(y, 2) + n * kap * Ln)) == 0
    z = 2 * y - 1
    al_, be_ = bv - 1, av - 1
    Pn = sum(sp.rf(n + al_ + be_ + 1, k) * sp.rf(al_ + k + 1, n - k) / (sp.factorial(k) * sp.factorial(n - k)) * ((z - 1) / 2)**k for k in range(n + 1))
    lam = n * (kap + (n - 1) * sg**2 / 2)
    assert sp.simplify(sp.expand(kap * (m - y) * Pn.diff(y) + sg**2 * y * (1 - y) / 2 * Pn.diff(y, 2) + lam * Pn)) == 0
# 吸収するライト・フィッシャー型：x(1-x)P_n^{(1,1)}(2x-1)
for n in range(4):
    f = sp.expand(y * (1 - y) * sp.jacobi(n, 1, 1, 2 * y - 1))
    assert sp.expand(y * (1 - y) / 2 * f.diff(y, 2) + sp.Rational((n + 1) * (n + 2), 2) * f) == 0
# CIR のモーメント（He と OU の2乗の対応：He_{2m}(z)=(-2)^m m! L_m^{(-1/2)}(z^2/2)）
for mm in range(5):
    assert sp.expand(rodrigues(2 * mm, "He") - (-2)**mm * sp.factorial(mm) * sp.assoc_laguerre(mm, -sp.Rational(1, 2), x**2 / 2)) == 0
# 演習A1
assert sp.expand(rodrigues(3, "He") + 3 * rodrigues(1, "He") - x**3) == 0
assert sp.expand(rodrigues(4, "He") + 6 * rodrigues(2, "He") + 3 - x**4) == 0
# 演習B2：CIR の平均と分散
ka, mu, si, x0, tt = 1.3, 0.7, 0.9, 2.0, 0.8
qv, kv = 2 * ka * mu / si**2, 2 * ka / si**2
u = kv * x0
e1, e2 = math.exp(-ka * tt), math.exp(-2 * ka * tt)
EZ = qv - e1 * (qv - u)                        # E L_1 = e^{-kt} L_1(u)
L2 = lambda z: ((qv) * (qv + 1) - 2 * (qv + 1) * z + z * z) / 2
EZ2 = 2 * e2 * L2(u) - qv * (qv + 1) + 2 * (qv + 1) * EZ
var = (EZ2 - EZ**2) / kv**2
near(EZ / kv, mu + (x0 - mu) * e1)
near(var, x0 * si**2 / ka * (e1 - e2) + mu * si**2 / (2 * ka) * (1 - e1)**2)
# 演習B5：ライト・フィッシャー型の平均・分散
aa, bb = 1.5, 2.5
m1, m2 = [quad(lambda z: z**(aa - 1 + k) * (1 - z)**(bb - 1), 0, 1)[0] / Bfun(aa, bb) for k in (1, 2)]
near(m1, aa / (aa + bb))
ka_, mu_, si_ = 2.0, aa / (aa + bb), 1.0      # a=2 kappa m/sigma^2、b=2 kappa(1-m)/sigma^2
assert 2 * ka_ * mu_ / si_**2 == aa and 2 * ka_ * (1 - mu_) / si_**2 == bb
near(m2 - m1**2, aa * bb / ((aa + bb)**2 * (aa + bb + 1)), 1e-8)
near(m2 - m1**2, mu_ * (1 - mu_) * si_**2 / (2 * ka_ + si_**2), 1e-8)
# 演習B1：|x| の2次の近似
near(quad(lambda z: (abs(z) - 0.5 - 5 / 8 * (3 * z * z - 1) / 2)**2, -1, 1, points=[0])[0], 1 / 96)
# 演習B4：2変量正規
rho = 0.6
for mm in range(4):
    for n in range(4):
        nodes, wts = np.polynomial.hermite_e.hermegauss(30)
        W = np.outer(wts, wts) / (2 * math.pi)
        X = nodes[:, None] * np.ones(30)
        Y = rho * X + math.sqrt(1 - rho**2) * nodes[None, :]
        val = float((W * eval_hermitenorm(mm, X) * eval_hermitenorm(n, Y)).sum())
        near(val, math.factorial(n) * rho**n if mm == n else 0.0, 1e-8)

# ---------- 13.6 クンマー関数とテレグラフモデル ----------
M = lambda a_, c_, z: float(mp.hyp1f1(a_, c_, z))
for a_, c_, z in ((0.7, 2.1, 3.0), (2.5, 3.0, -4.0)):
    near(M(a_, c_, z), math.exp(z) * M(c_ - a_, c_, -z))
for n in range(5):
    near(eval_genlaguerre(n, 0.4, 1.9), poch(1.4, n) / math.factorial(n) * M(-n, 1.4, 1.9))
# 母関数の係数（2通り）と、切り詰めたマスター方程式
al, be, rr = 1.0, 1.0, 2.0
c = al + be
pmf = lambda n: rr**n / math.factorial(n) * poch(al, n) / poch(c, n) * M(al + n, c + n, -rr)
near(pmf(0), (1 - math.exp(-2)) / 2)
assert round(pmf(0), 4) == 0.4323
near(pmf(1), (1 - 3 * math.exp(-2)) / 2)                 # 演習A4(2)
assert round((1 - 3 * 0.1353) / 2, 3) == 0.297
near(sum(pmf(n) for n in range(60)), 1.0)


def telegraph(al_, be_, rr_, N=60):
    Qm = np.zeros((2 * N, 2 * N))
    for n in range(N):
        off, on = 2 * n, 2 * n + 1
        Qm[off, on] += al_
        Qm[on, off] += be_
        if n + 1 < N:
            Qm[on, on + 2] += rr_
        if n > 0:
            Qm[off, off - 2] += n
            Qm[on, on - 2] += n
    np.fill_diagonal(Qm, Qm.diagonal() - Qm.sum(axis=1))
    A = Qm.T.copy()
    A[0, :] = 1
    rhs = np.zeros(2 * N)
    rhs[0] = 1
    pi = np.linalg.solve(A, rhs)
    return pi[0::2] + pi[1::2]


for al_, be_, rr_ in ((1.0, 1.0, 2.0), (0.4, 1.7, 8.0)):
    pi = telegraph(al_, be_, rr_)
    for n in range(12):
        v = rr_**n / math.factorial(n) * poch(al_, n) / poch(al_ + be_, n) * M(al_ + n, al_ + be_ + n, -rr_)
        near(pi[n], v, 1e-9)
# 大きい rho の P(0)
near(M(1.5, 4.0, -400.0) / (gamma(4) / gamma(2.5) * 400**-1.5), 1.0, 0.02)


# 数値実験1
def direct(z):
    term, total, r = 1.0, 1.0, 0
    biggest = 1.0
    while True:
        term *= (1 + r) / (2 + r) * z / (r + 1)
        r += 1
        total += term
        biggest = max(biggest, abs(term))
        if r > abs(z) and abs(term) < 1e-17 * abs(total):
            return total, r, biggest


print("x, exact, direct, rel_direct, rel_kummer, terms, max_term")
for X in (10, 20, 30, 40):
    exact = -math.expm1(-X) / X
    dval, terms, big = direct(-float(X))
    kval = math.exp(-X) * direct(float(X))[0]
    rd, rk = abs(dval / exact - 1), abs(kval / exact - 1)
    print(X, f"{exact:.6f} {dval:.6f} {rd:.1e} {rk:.1e} {terms} {big:.1e}")
    assert rk <= 1e-13
    if X == 40:
        assert rd > 0.1

# ---------- 13.7 ベッセル ----------
for n in (0, 1, 3):
    for z in (0.8, 5.0):
        near(quad(lambda s_: math.cos(n * s_ - z * math.sin(s_)), 0, math.pi)[0] / math.pi, jv(n, z))
        near(quad(lambda s_: math.exp(z * math.cos(s_)) * math.cos(n * s_), 0, math.pi)[0] / math.pi, iv(n, z))
    for z in (50.0, 200.0, 800.0):
        assert abs(jv(n, z) - math.sqrt(2 / (math.pi * z)) * math.cos(z - n * math.pi / 2 - math.pi / 4)) * z < 3.0
    assert abs(iv(n, 600.0) * math.exp(-600) * math.sqrt(2 * math.pi * 600) - 1) < 0.01
near(jv(0.5, 2.0), math.sqrt(2 / (math.pi * 2)) * math.sin(2.0))
near(iv(0.5, 2.0), math.sqrt(2 / (math.pi * 2)) * math.sinh(2.0))
near(iv(-0.5, 2.0), math.sqrt(2 / (math.pi * 2)) * math.cosh(2.0))
near(quad(lambda s_: math.cos(s_ / 2), 0, math.pi)[0] / math.pi, 2 / math.pi)
# CIR の密度：ポアソン混合とベッセル関数
for qq, uu, cy in ((0.4, 1.3, 2.0), (-0.5, 0.6, 1.1)):
    series = sum(math.exp(-uu) * uu**j / math.factorial(j) * cy**(j + qq) * math.exp(-cy) / gamma(j + qq + 1) for j in range(60))
    near(series, math.exp(-uu - cy) * (cy / uu)**(qq / 2) * iv(qq, 2 * math.sqrt(uu * cy)))
    qs = qq + 1
    if qs < 1:
        series = sum(uu**(j + 1 - qs) * cy**j / (math.factorial(j) * gamma(j + 2 - qs)) for j in range(60)) * math.exp(-uu - cy)
        near(series, math.exp(-uu - cy) * (uu / cy)**((1 - qs) / 2) * iv(1 - qs, 2 * math.sqrt(uu * cy)))


# ---------- 13.8 放物柱関数と初到達時刻 ----------
def vv(z, nu):
    return quad(lambda s_: math.exp(-s_ * s_ / 2 + z * s_), 0, np.inf, weight=None)[0] if nu == 1 else \
        float(mp.quad(lambda s_: s_**(nu - 1) * mp.exp(-s_ * s_ / 2 + z * s_), [0, 1, max(2, z), max(2, z) + 6, mp.inf]))


for nu, z in ((0.5, -1.0), (2.0, 0.7), (3.5, 2.0)):
    near(vv(z, nu), float(mp.gamma(nu) * mp.exp(z * z / 4) * mp.pcfd(-nu, -z)), 1e-8)
    h = 1e-3
    d2 = (vv(z + h, nu) - 2 * vv(z, nu) + vv(z - h, nu)) / h**2
    d1 = (vv(z + h, nu) - vv(z - h, nu)) / (2 * h)
    assert abs(d2 - z * d1 - nu * vv(z, nu)) < 1e-4 * max(1, vv(z, nu))
near(vv(-60.0, 2.5) / (gamma(2.5) * 60**-2.5), 1.0, 0.01)
near(vv(9.0, 2.5) / (math.sqrt(2 * math.pi) * 9**1.5 * math.exp(40.5)), 1.0, 0.02)
# 例題：nu=1、x=-s、a=0。積分の比、閉じた式、鏡像の原理の3通り
exact = 2 * math.exp(0.5) * (1 - ndtr(1.0))
near(vv(-1.0, 1) / vv(0.0, 1), exact)
assert round(2 * 1.6487 * 0.1587, 4) == 0.5233 and abs(exact - 0.5233) < 2e-4
surv = lambda T: 2 * ndtr(1.0 / math.sqrt(math.expm1(min(2 * T, 600.0)))) - 1 if T > 0 else 1.0
near(1 - quad(lambda T: math.exp(-T) * surv(T), 0, np.inf)[0], exact, 1e-7)
# 反例：もう一方の解
assert vv(3.0, 1) / vv(0.0, 1) > 1


# 数値実験2
def bvp(L, h, a_=0.5, lam=2.0):
    n = int(round((a_ - L) / h))
    g = L + h * np.arange(1, n)
    low = 1 / h**2 + g / (2 * h)     # u_{i-1} の係数（ドリフト -x）
    up = 1 / h**2 - g / (2 * h)
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = up[:-1]
    ab[1, :] = -2 / h**2 - lam
    ab[2, :-1] = low[1:]
    rhs = np.zeros(n - 1)
    rhs[-1] = -up[-1]
    u_ = solve_banded((1, 1), ab, rhs)
    return lambda z: u_[int(round((z - L) / h)) - 1]


for z in (-1.0, 0.0):
    ref = vv(z, 2.0) / vv(0.5, 2.0)
    e_1 = abs(bvp(-8, 0.01)(z) - ref)
    e_2 = abs(bvp(-8, 0.005)(z) - ref)
    print("bvp", z, f"ref={ref:.6f} err={e_1:.2e},{e_2:.2e} ratio={e_1/e_2:.2f}")
    assert 3.5 <= e_1 / e_2 <= 4.5 and e_2 <= 1e-5
    assert abs(bvp(-10, 0.005)(z) - bvp(-8, 0.005)(z)) < 1e-5

# 演習C2：両側の出口
for nu in (0.7, 2.0):
    g = lambda z: float(mp.hyp1f1(nu / 2, 0.5, z * z / 2))
    z, h = 1.2, 1e-4
    assert abs((g(z + h) - 2 * g(z) + g(z - h)) / h**2 - z * (g(z + h) - g(z - h)) / (2 * h) - nu * g(z)) < 1e-4
U = 0.5**2 / 2
series = sum(U**r / (2 * r * poch(0.5, r)) for r in range(1, 40))
eps = 1e-6
near((1 - 1 / float(mp.hyp1f1(eps / 2, 0.5, U))) / eps, series, 1e-5)
# E_0 tau は LT=-1、T(±a)=0 の解と一致する（z の変数で T''-zT'=-1）
T0 = quad(lambda s_: math.exp(s_ * s_ / 2) * quad(lambda r: math.exp(-r * r / 2), 0, s_)[0], 0, 0.5)[0]
near(series, T0)
print("E0tau(U=1/8)", round(series, 6))

# 演習D1：CIR の上側の水準への初到達
ka, mu, si = 1.0, 1.0, 1.0
qv, kv = 2.0, 2.0
for lam in (0.5, 2.0):
    g = lambda z: float(mp.hyp1f1(lam / ka, qv, kv * z))
    z, h = 0.8, 1e-4
    assert abs(ka * (mu - z) * (g(z + h) - g(z - h)) / (2 * h) + si**2 * z / 2 * (g(z + h) - 2 * g(z) + g(z - h)) / h**2 - lam * g(z)) < 1e-4
# 演習D1の解答：M(-r/kappa,q,kappa'a)=0 の最小の根と、[0,a] の生成作用素の最小固有値（基準は実行前に固定：相対差 1e-3 未満）
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

ka, qv, kv, si, a_ = 1.0, 2.0, 2.0, 1.0, 1.5
f = lambda r: float(mp.hyp1f1(-r / ka, qv, kv * a_))
grid = np.arange(0.01, 10, 0.05)
i = next(i for i in range(len(grid) - 1) if f(grid[i]) * f(grid[i + 1]) < 0)
root = brentq(f, grid[i], grid[i + 1])
N = 2000
h = a_ / N
mid = (np.arange(N) + 0.5) * h
rho = mid**(qv - 1) * np.exp(-kv * mid)
face = np.arange(N + 1) * h
flux = si**2 / 2 * face**qv * np.exp(-kv * face) / h**2
diag = flux[:-1] + flux[1:]
diag[-1] += flux[-1]           # 右端 u=0 は半刻み先
off = -flux[1:-1]
ev = eigh_tridiagonal(diag / rho, off / np.sqrt(rho[:-1] * rho[1:]), select="i", select_range=(0, 0))[0][0]
print("D1 root", round(root, 5), "eig", round(float(ev), 5))
assert abs(ev / root - 1) < 1e-3


# 数値実験3：後退方程式を時間について解き、P(tau>t) の減り方を根と比べる
def survival(mu_, a_, N=600, dt=0.002, T=(8.0, 10.0)):
    h = a_ / N
    A = sparse.lil_matrix((N, N))          # 節点 x_i=ih（i<N）。S(a)=0
    A[0, 0], A[0, 1], A[0, 2] = -3 * mu_ / (2 * h), 4 * mu_ / (2 * h), -mu_ / (2 * h)
    for i in range(1, N):
        z = i * h
        dif, dr = z / (2 * h * h), (mu_ - z) / (2 * h)
        A[i, i - 1] = dif - dr
        A[i, i] = -2 * dif
        if i + 1 < N:
            A[i, i + 1] = dif + dr
    A = A.tocsc()
    E = sparse.identity(N, format="csc")
    half = splu((E - dt / 2 * A).tocsc())  # 後退オイラーの半刻みと CN の左辺は同じ行列
    S = np.ones(N)
    for _ in range(4):
        S = half.solve(S)
    out, k = [], 2
    for target in T:
        while k < round(target / dt):
            S = half.solve(S + dt / 2 * (A @ S))
            k += 1
        out.append(S.copy())
    return out


for mu_, a_ in ((1.0, 1.5), (0.25, 1.0)):
    qq = 2 * mu_
    f3 = lambda r: float(mp.hyp1f1(-r, qq, 2 * a_))
    i = next(i for i in range(len(grid) - 1) if f3(grid[i]) * f3(grid[i + 1]) < 0)
    r1 = brentq(f3, grid[i], grid[i + 1])
    S8, S10 = survival(mu_, a_)
    for j in (0, 300):
        rate = -math.log(S10[j] / S8[j]) / 2
        print(f"D1 q={qq} x={j * a_ / 600} r1={r1:.6f} rate={rate:.6f} S8={S8[j]:.5f} S10={S10[j]:.5f}")
        assert abs(rate / r1 - 1) < 1e-3

# 演習D1：0 で止める場合の解 x^{1-q} M(lambda/kappa-q+1, 2-q, kappa' x)
qq, lam = 0.5, 1.7
gab = lambda z: z**(1 - qq) * mp.hyp1f1(lam - qq + 1, 2 - qq, 2 * z)
for z in (0.2, 0.9):
    res = (0.25 - z) * mp.diff(gab, z) + z / 2 * mp.diff(gab, z, 2) - lam * gab(z)   # kappa=sigma=1, m=q/2
    assert abs(res) < 1e-8
assert gab(mp.mpf("1e-12")) < 1e-5

# 演習D2：定常密度 A^{-1} exp(∫b/A) の形（対数微分が (b-A')/A）
cc, b0, b1 = sp.symbols("c beta0 beta1", positive=True)
for Ax, dens in ((cc * x**2, x**(-2 - b1 / cc) * sp.exp(-b0 / (cc * x))),
                 (cc * (x**2 + 1), (1 + x**2)**(-1 - b1 / (2 * cc)) * sp.exp(b0 / cc * sp.atan(x))),
                 (cc * x * (x + 1), x**(b0 / cc - 1) * (1 + x)**(-(b0 + b1) / cc - 1))):
    assert sp.simplify(sp.diff(sp.log(dens), x) - (b0 - b1 * x - sp.diff(Ax, x)) / Ax) == 0

print("all checks passed")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.linspace(0.05, 20, 800)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.5), constrained_layout=True)
    ax[0].plot(z, jv(0, z), color="#1F4E79", lw=1.4, label=r"$J_0(x)$")
    ax[0].plot(z[z > 0.4], np.sqrt(2 / (np.pi * z[z > 0.4])) * np.cos(z[z > 0.4] - np.pi / 4), color="#B35C00", ls="--", lw=1.1, label=r"$\sqrt{2/(\pi x)}\,\cos(x-\pi/4)$")
    ax[1].plot(z, iv(0, z) * np.exp(-z), color="#1F4E79", lw=1.4, label=r"$e^{-x}I_0(x)$")
    ax[1].plot(z[z > 0.4], 1 / np.sqrt(2 * np.pi * z[z > 0.4]), color="#B35C00", ls="--", lw=1.1, label=r"$(2\pi x)^{-1/2}$")
    for a_ in ax:
        a_.set_xlabel("$x$")
        a_.legend(frameon=False, fontsize=8)
    fig.savefig(HERE.parent / "figs" / "ch13_bessel.pdf", metadata={"CreationDate": None})


if len(sys.argv) > 1 and sys.argv[1] == "figure":
    figure()
