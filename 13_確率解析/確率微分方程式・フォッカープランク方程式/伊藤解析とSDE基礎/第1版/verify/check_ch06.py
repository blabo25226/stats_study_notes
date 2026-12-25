"""第6章の本文と解答の数値・恒等式・有限の反例を確かめる。失敗すれば非0で終了する。"""
import math

import numpy as np
import sympy as sp

x, y, s, t, a, b, g, q, p = sp.symbols("x y s t a b g q p", real=True)


def L(V, drift, sig, var=x):
    return drift * sp.diff(V, var) + sp.Rational(1, 2) * sig**2 * sp.diff(V, var, 2)


def zero(e):
    assert sp.simplify(e) == 0, sp.simplify(e)


# グロンウォール: u(t)=alpha*e^{beta t} は等号
al, be = sp.symbols("al be", positive=True)
zero(al + be * sp.integrate(al * sp.exp(be * s), (s, 0, t)) - al * sp.exp(be * t))
# モーメント不等式の定数 K_2=4（d によらない）
for d in (1, 3, 7):
    pp = 2
    Kp = d ** (pp / 2 - 1) * (pp * (pp - 1) / 2 * (pp / (pp - 1)) ** pp) ** (pp / 2)
    assert abs(Kp - 4) < 1e-12
# 逐次近似の例: E(X^2-X^1)^2 = t^2/2
for tv in (0.3, 2.0):
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    val = np.sum(w * ((tv * z**2 - tv) / 2) ** 2)
    assert abs(val - tv**2 / 2) < 1e-10
# W^3 の伊藤の公式の係数: f'=3w^2, f''/2=3w
zero(sp.diff(x**3, x) - 3 * x**2)
zero(sp.diff(x**3, x, 2) / 2 - 3 * x)
# (M2) の確認: 3x^{1/3}, 3x^{2/3}
for xv in np.linspace(-50, 50, 2001):
    lhs = xv * 3 * np.cbrt(xv) + 0.5 * (3 * np.cbrt(xv) ** 2) ** 2
    assert lhs <= 7.5 * (1 + xv**2) + 1e-9
# 二重井戸
sg = sp.symbols("sg", positive=True)
zero(L(1 + x**2, x - x**3, sg) - (2 * x**2 - 2 * x**4 + sg**2))
for xv in np.linspace(-30, 30, 3001):
    assert (2 * xv**2 - 2 * xv**4 + 1) <= 2 * (1 + xv**2)
bound = 7.389 * 2 / 101
assert bound <= 0.147 and abs(math.exp(2) - 7.389) < 5e-4
# 高々1次の増大の系の定数
for r in np.linspace(0, 100, 10001):
    assert 2 * r * (1 + r) <= 3 * (1 + r * r) + 1e-12 and (1 + r) ** 2 <= 2 * (1 + r * r) + 1e-12
# x^2 の爆発: 比較の解
zero(sp.diff(1 / (1 - t), t) - (1 / (1 - t)) ** 2)
assert abs(3 * 2.0**2 - 3 * (2.0**3) ** (2 / 3)) < 1e-12
# 命題（雑音があっても爆発）: 1/Z(0)=1/3, T=1/3
assert sp.Rational(1, 4 - 1) - sp.Rational(1, 3) == 0
# 陽的オイラー: |x+h(x-x^3)|>|x| <=> h(x^2-1)>2  (|x|>1)
for h in (0.5, 0.25, 1 / 16):
    for xv in np.linspace(1.001, 12, 4000):
        if abs(h * (xv**2 - 1) - 2) < 1e-9:
            continue
        assert (abs(xv + h * (xv - xv**3)) > xv) == (h * (xv**2 - 1) > 2)
assert abs(math.sqrt(1 + 2 / 0.5) - math.sqrt(5)) < 1e-12 and 1 + 2 / (1 / 16) == 33
assert 0.25 * (3**2 - 1) == 2
# B1: モーメント
m2 = 1 + (x**2 - 1) * sp.exp(-t)
zero(sp.diff(m2, t) - (1 - m2))
zero(m2.subs(t, 0) - x**2)
zero(L(y**2, -y, sp.sqrt(1 + y**2), y) - (1 - y**2))
# B4
zero(L(1 + x**2, x - x**3, x**2) - (1 - (x**2 - 1) ** 2))
# B6: 直接の2次モーメントと比較
th, sig, x0, sv, tv = 0.7, 1.3, 2.0, 0.4, 1.9
h = tv - sv
m = lambda r: x0 * math.exp(-th * r)
v = lambda r: sig**2 * (1 - math.exp(-2 * th * r)) / (2 * th)
cov = math.exp(-th * h) * v(sv)
direct = v(tv) + v(sv) - 2 * cov + (m(tv) - m(sv)) ** 2
formula = (1 - math.exp(-th * h)) ** 2 * (x0**2 * math.exp(-2 * th * sv) + v(sv)) + sig**2 / (2 * th) * (1 - math.exp(-2 * th * h))
assert abs(direct - formula) < 1e-12
# C1: u=1-e^{-2x} は調和
u = 1 - sp.exp(-2 * x)
zero(L(u, x**2, x))
# C2
gam = sp.symbols("gam", positive=True)
V = (1 + x**2) ** gam
kappa = s**2 * (1 - 2 * gam) - 2
zero((L(V, x**3, s * x**2) - gam * x**4 * (1 + x**2) ** (gam - 2) * ((2 + s**2) - kappa * x**2)) / (1 + x**2) ** (gam - 2))
assert 3 * (1 - 2 * 0.1) - 2 > 0 and 0.1 < (3 - 2) / (2 * 3)
# C2 (s=0)
zero(sp.diff(q / sp.sqrt(1 - 2 * q**2 * t), t) - (q / sp.sqrt(1 - 2 * q**2 * t)) ** 3)
# C4
V = sp.exp(y) - y
LV = L(V, a - s**2 / 2 - b * sp.exp(y), s, y)
zero(LV - (-b * sp.exp(2 * y) + (a + b) * sp.exp(y) - a + s**2 / 2))
for av, bv in ((1.0, 0.5), (3.0, 2.0)):
    ex = np.exp(np.linspace(-10, 5, 3000))
    assert np.all(-bv * ex**2 + (av + bv) * ex <= (av + bv) ** 2 / (4 * bv) + 1e-9)
# C5
H = p**2 / 2 + q**4 / 4 - q**2 / 2
V = H + 1
LV = p * sp.diff(V, q) + (q - q**3 - g * p) * sp.diff(V, p) + s**2 / 2 * sp.diff(V, p, 2)
zero(LV - (-g * p**2 + s**2 / 2))
assert min(z**4 / 4 - z**2 / 2 for z in np.linspace(-3, 3, 6001)) >= -0.25 - 1e-12
# 切り落としの射影は縮小写像
rng = np.random.default_rng(1)
for _ in range(2000):
    u1, u2 = rng.normal(0, 3, 3), rng.normal(0, 3, 3)
    pr = lambda z: z * min(1, 2 / np.linalg.norm(z))
    assert np.linalg.norm(pr(u1) - pr(u2)) <= np.linalg.norm(u1 - u2) + 1e-12
# 振り子の例の定数
for _ in range(2000):
    z1, z2 = rng.normal(0, 5, 2), rng.normal(0, 5, 2)
    bf = lambda z: np.array([z[1], -math.sin(z[0]) - z[1]])
    assert np.linalg.norm(bf(z1) - bf(z2)) <= 3 * np.linalg.norm(z1 - z2) + 1e-12
    assert np.linalg.norm(bf(z1)) + 1 <= 4 * (1 + np.linalg.norm(z1))
print("check_ch06: all passed")

# 追加した例
a_, m_ = sp.symbols("a_ m_", real=True)
assert abs((6 * (4 / 3) ** 4) ** 2 - (1536 / 81) ** 2) < 1e-9
assert abs((math.e - 2.5) - 0.218) < 5e-4
assert abs(sum(1 / math.factorial(j) for j in range(3, 30)) - (math.e - 2.5)) < 1e-12
zero(L(x**2, m_ * x, s * x) - (2 * m_ + s**2) * x**2)
w_ = sp.symbols("w_")
zero(sp.diff(1 / y, y, 2) / 2 - 1 / y**3)
assert abs(math.erfc(1 / math.sqrt(2)) - 0.317) < 5e-4 and abs(0.5 * math.erfc(1 / math.sqrt(2)) - 0.1587) < 5e-5
zero(L(sp.log(1 + x**2), -x**3, x**3) + (x**8 + x**6 + 2 * x**4) / (1 + x**2) ** 2)
for xv in np.linspace(-8, 8, 161):
    for yv in np.linspace(-8, 8, 161):
        lhs = (xv - yv) * ((xv - xv**3) - (yv - yv**3)) + 0.5 * (xv**2 / 2 - yv**2 / 2) ** 2
        assert lhs <= (xv - yv) ** 2 + 1e-8
assert 15 == 1 * 3 * 5
print("check_ch06 (追加分): all passed")
# 追加分2: 雑音なしの発散の数列、爆発時刻の分布の値、b_2 の値
xk = 3.0
seq = []
for _ in range(3):
    xk = xk + 0.5 * (xk - xk**3)
    seq.append(xk)
assert seq[0] == -9 and seq[1] == 351 and abs(seq[2] / -2.16e7 - 1) < 5e-3
for tv, val in ((0.25, 0.046), (4.0, 0.617)):
    assert abs(math.erfc(1 / math.sqrt(2 * tv)) - val) < 5e-4
assert 2 - 2**3 == -6
for n_ in range(1, 30):
    assert abs((math.sqrt(1 / n_**2) / (1 / n_**2)) - n_) < 1e-9
print("check_ch06 (追加分2): all passed")


# 追加分3: 調和振動子、4次モーメント、V=(1+x^2)^2
def _add3():
    import math
    import sympy as sp
    t, s = sp.symbols("t s", real=True)
    v1 = s**2 / 2 * (t - sp.sin(2*t) / 2)
    v2 = s**2 / 2 * (t + sp.sin(2*t) / 2)
    c = s**2 / 2 * sp.sin(t)**2
    for e in (v1.diff(t) - 2*c, c.diff(t) - (v2 - v1), v2.diff(t) - (s**2 - 2*c)):
        assert sp.simplify(e.rewrite(sp.cos)) == 0
    assert v1.subs(t, 0) == 0 and v2.subs(t, 0) == 0 and c.subs(t, 0) == 0
    m2 = (1 - sp.exp(-2*t)) / 2
    m4 = sp.Rational(3, 4) * (1 - sp.exp(-2*t))**2
    assert sp.simplify(m2.diff(t) - (1 - 2*m2)) == 0
    assert sp.simplify(m4.diff(t) - (6*m2 - 4*m4)) == 0
    assert m4.subs(t, 0) == 0
    x = sp.symbols("x", real=True)
    V = (1 + x**2)**2
    LV = (x - x**3) * V.diff(x) + V.diff(x, 2) / 2
    assert sp.expand(LV - (-4*x**6 + 10*x**2 + 2)) == 0
    assert sp.expand(5*V - LV - (4*x**6 + 5*x**4 + 3)) == 0
    b10 = 4*math.exp(5) / 101**2
    b30 = 4*math.exp(5) / 901**2
    assert 0.058 < b10 <= 0.059
    assert 7.2e-4 < b30 <= 7.4e-4
    assert 2*math.exp(2)/901 <= 0.017
    assert 4*math.exp(5)/100 > 1
    r = (1 + math.sqrt(3)) / 2
    assert abs(2*r - 2*r*r + 1) < 1e-12 and r > 1
    print("追加分3: all passed")


_add3()


# 追加分4: 回転の雑音、log(1+|x|^2) の生成作用素
def _add4():
    import sympy as sp
    x1, x2, b1, b2, s1, s2 = sp.symbols("x1 x2 b1 b2 s1 s2", real=True)
    X = sp.Matrix([x1, x2])
    J = sp.Matrix([-x2, x1])
    r2 = x1**2 + x2**2
    assert sp.expand(2*X.dot(-X/2) + J.dot(J)) == 0
    assert sp.expand(2*X.dot(J)) == 0
    assert sp.expand(J.dot(J) - r2) == 0
    V = sp.log(1 + r2)
    b = sp.Matrix([b1, b2])
    sig = sp.Matrix([s1, s2])
    a = sig * sig.T
    L = sum(b[i]*V.diff(X[i]) for i in range(2))
    L += sum(a[i, j]*V.diff(X[i]).diff(X[j]) for i in range(2) for j in range(2)) / 2
    rhs = (2*X.dot(b) + sig.dot(sig)) / (1 + r2) - 2*sig.dot(X)**2 / (1 + r2)**2
    assert sp.simplify(L - rhs) == 0
    print("追加分4: all passed")


_add4()


# 追加分4: 演習 B5(3) の解、(M2) が (M1) から出る不等式、置き換えた方法の増分
def _add4():
    import numpy as np

    rng = np.random.default_rng(4)
    # X = sgn(xi) ((|xi|^{2/3} - 2t/3)^+)^{3/2} は X' = -X^{1/3}
    for xi in (-5.0, -0.3, 0.0, 0.7, 8.0):
        t0 = 1.5 * abs(xi) ** (2 / 3)
        sol = lambda r: np.sign(xi) * max(abs(xi) ** (2 / 3) - 2 * r / 3, 0.0) ** 1.5
        assert abs(sol(0.0) - xi) < 1e-12
        for r in (0.3 * t0, 0.9 * t0, t0, t0 + 1.0):
            d = 1e-6
            assert abs((sol(r + d) - sol(r - d)) / (2 * d) + np.cbrt(sol(r))) < 2e-3
    # |x|=r>1, e=x/r: |sigma(x)|^2/2 <= r|D|^2/(2(r-1)) + r|sigma(e)|^2/2
    for _ in range(5000):
        r = 1 + rng.exponential(3)
        u, v = rng.normal(0, 3, 6), rng.normal(0, 3, 6)
        D = u - v
        assert 0.5 * u @ u <= r * (D @ D) / (2 * (r - 1)) + r * (v @ v) / 2 + 1e-8
    # |h b/(1+h|b|)| < 1
    for h in (0.2, 0.005):
        for b in (-1e9, -3.0, 0.0, 7.0, 1e12):
            assert abs(h * b / (1 + h * abs(b))) < 1


_add4()
print("check_ch06 (追加分4): all passed")
