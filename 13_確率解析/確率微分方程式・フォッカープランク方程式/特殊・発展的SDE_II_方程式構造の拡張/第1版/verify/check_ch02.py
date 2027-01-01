"""第2章の本文・例題・解答の数値と恒等式を、本文の式を写すのとは別の方法で確かめる。

別の方法：漸化式や数え上げ、数値積分、記号計算での代入、小さい場合の厳密計算。
乱数の実験は sim_ch02.py に分けた。不一致があれば assert で非0終了する。
"""
import itertools
import math
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy import integrate, optimize, stats

Phi = stats.norm.cdf
phi = stats.norm.pdf


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def skorokhod_recursive(y):
    """x_{k+1}=max(x_k+dy,0) の漸化式で反射し、押し上げの合計を返す（上限の公式を使わない）。"""
    x, l = [y[0]], [0.0]
    for a, b in zip(y, y[1:]):
        z = x[-1] + b - a
        l.append(l[-1] + max(-z, 0.0))
        x.append(max(z, 0.0))
    return x, l


def sup_formula(y):
    return list(np.maximum.accumulate(np.maximum(-np.array(y), 0)))


# 冒頭の表と演習A1
for y, ell, x in [([0, 1, -1, 0, -2, -1], [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1]),
                  ([0.5, -0.5, 0.2, -1.5, -1, -2], [0, .5, .5, 1.5, 1.5, 2], [.5, 0, .7, 0, .5, 0])]:
    xr, lr = skorokhod_recursive(y)
    assert np.allclose(xr, x) and np.allclose(lr, ell) and np.allclose(sup_formula(y), ell)

# 例 cos t：細かい漸化式と閉じた式
ts = np.linspace(0, 3 * math.pi, 60001)
xr, lr = skorokhod_recursive(list(np.cos(ts)))
closed_l = np.where(ts <= math.pi / 2, 0, np.where(ts <= math.pi, -np.cos(ts), 1))
assert np.max(np.abs(np.array(lr) - closed_l)) < 1e-3

# 例題2.2（5歩の射影）
x, pushes, vals = 0.2, [], []
for d in [-0.4, 0.1, -0.3, 0.5, -0.2]:
    z = x + 0.1 * (1 - x) + d
    vals.append(z)
    pushes.append(max(-z, 0))
    x = max(z, 0)
assert np.allclose(vals, [-0.12, 0.2, -0.02, 0.6, 0.44]) and abs(sum(pushes) - 0.14) < 1e-12

# 演習B1：折れ線 y と y'=0 で差の比が 2
t2 = np.linspace(0, 2, 2001)
y = np.interp(t2, [0, 1, 2], [0, -1, 1])
x = y + np.array(sup_formula(list(y)))
close(np.max(np.abs(x)) / np.max(np.abs(y)), 2.0, 1e-12)

# 値
close(math.sqrt(2 / math.pi), 0.79788, 5e-6)
# E L^0_1：|W_1| の平均を数値積分
v, _ = integrate.quad(lambda z: abs(z) * phi(z), -12, 12, points=[0])
close(v, math.sqrt(2 / math.pi))

# 例題：P(l_1>=2), 中央値, 裾 e^-2
close(2 * (1 - Phi(2)), 0.046, 6e-4)
close(optimize.brentq(lambda c: 2 * (1 - Phi(c)) - 0.5, 0, 3), 0.674, 6e-4)
close(math.exp(-2), 0.135, 5e-4)
close(2 * (1 - Phi(1)), 0.317, 5e-4)  # 演習A4

# 系：同時密度の正規化と周辺
q = lambda r, x, t: 2 * (x + r) / math.sqrt(2 * math.pi * t ** 3) * math.exp(-(x + r) ** 2 / (2 * t))
for t in (0.7, 2.0):
    for x0 in (0.2, 1.3):
        m, _ = integrate.quad(q, 0, np.inf, args=(x0, t))
        close(m, 2 * phi(x0, scale=math.sqrt(t)))
    tot, _ = integrate.dblquad(lambda r, x: q(r, x, t), 0, 12, 0, 12)
    close(tot, 1.0, 1e-6)

# 部分積分の恒等式（記号の試験関数に具体例を入れて数値積分）
X = sp.symbols("x", positive=True)
b, a = -1 + X / 3, 1 + X ** 2 / 5
p = (1 + X) * sp.exp(-X)
f = (2 + 3 * X - X ** 2) * sp.exp(-X)
Lf = b * sp.diff(f, X) + a / 2 * sp.diff(f, X, 2)
Lsp = -sp.diff(b * p, X) + sp.diff(a * p, X, 2) / 2
J = b * p - sp.diff(a * p, X) / 2
lhs = integrate.quad(sp.lambdify(X, p * Lf, "math"), 0, 60)[0]
rhs = integrate.quad(sp.lambdify(X, f * Lsp, "math"), 0, 60)[0] - float(
    (f * J).subs(X, 0) + (a * p * sp.diff(f, X)).subs(X, 0) / 2)
close(lhs, rhs, 1e-8)

# 反射ブラウン運動の密度は前進方程式と境界条件をみたす
T = sp.symbols("t", positive=True)
pr = 2 * sp.exp(-X ** 2 / (2 * T)) / sp.sqrt(2 * sp.pi * T)
assert sp.simplify(sp.diff(pr, T) - sp.diff(pr, X, 2) / 2) == 0
assert sp.diff(pr, X).subs(X, 0) == 0
# 演習C1: int_0^t p(s,0)/2 ds = sqrt(2t/pi)
for tv in (0.5, 3.0):
    val, _ = integrate.quad(lambda s: 0.5 * math.sqrt(2 / (math.pi * s)), 0, tv)
    close(val, math.sqrt(2 * tv / math.pi), 1e-8)

# 定常分布：指数分布の密度は L^*p=0, J(0)=0、int Lf dpi = -mu f'(0)
mu, s = sp.symbols("mu sigma", positive=True)
pi_d = 2 * mu / s ** 2 * sp.exp(-2 * mu * X / s ** 2)
assert sp.simplify(mu * sp.diff(pi_d, X) + s ** 2 / 2 * sp.diff(pi_d, X, 2)) == 0
assert sp.simplify((-mu * pi_d - s ** 2 / 2 * sp.diff(pi_d, X)).subs(X, 0)) == 0
for muv, sv in ((1.0, 1.0), (2.0, 2.0), (0.7, 1.3)):
    lam = 2 * muv / sv ** 2
    g = lambda x: math.exp(-x) * (1 + 3 * x)  # g'(0)=2
    g1 = lambda x: math.exp(-x) * (2 - 3 * x)
    g2 = lambda x: math.exp(-x) * (3 * x - 5)
    val, _ = integrate.quad(lambda x: (-muv * g1(x) + sv ** 2 / 2 * g2(x)) * lam * math.exp(-lam * x), 0, np.inf)
    close(val, -muv * g1(0), 1e-8)
# 演習A2
close(2 * 2 / 2 ** 2, 1.0)


# 演習B6：分布関数の式と、到達時刻の密度の数値積分
def hit_prob(a, t, muv, sv):
    A, m = a / sv, -muv / sv
    val, _ = integrate.quad(lambda u: A / math.sqrt(2 * math.pi * u ** 3) * math.exp(-(A - m * u) ** 2 / (2 * u)), 0, t)
    return val


for a_, t_, m_, s_ in ((0.5, 1.0, 1.0, 1.0), (1.2, 3.0, 0.4, 2.0)):
    f_ = Phi((-m_ * t_ - a_) / (s_ * math.sqrt(t_))) + math.exp(-2 * m_ * a_ / s_ ** 2) * Phi((m_ * t_ - a_) / (s_ * math.sqrt(t_)))
    close(hit_prob(a_, t_, m_, s_), f_, 1e-8)

# スピッツァーの恒等式（平均）を、非対称な2点分布で全列挙
vals, probs = [Fraction(-2), Fraction(1)], [Fraction(1, 3), Fraction(2, 3)]
for n in range(1, 9):
    EM, Splus = Fraction(0), [Fraction(0)] * (n + 1)
    for path in itertools.product(range(2), repeat=n):
        pr_, S, M = Fraction(1), Fraction(0), Fraction(0)
        for k, i in enumerate(path, 1):
            pr_ *= probs[i]
            S += vals[i]
            M = max(M, S)
            Splus[k] += 0  # 下で足す
        EM += pr_ * M
        S = Fraction(0)
        for k, i in enumerate(path, 1):
            S += vals[i]
            Splus[k] += pr_ * max(S, 0)
    assert EM == sum(Splus[k] / k for k in range(1, n + 1))
# 反例：同じ分布でないと一致しない
assert max(0, -1, -1 + 2) == 1 and max(0, -1) + Fraction(max(0, 1), 2) == Fraction(1, 2)


# 離散の押し上げの平均：2次元の数値積分（n=2）と和の公式
def E_M2(h):
    sh = math.sqrt(h)
    val, _ = integrate.dblquad(lambda z2, z1: max(0, sh * z1, sh * (z1 + z2)) * phi(z1) * phi(z2), -9, 9, -9, 9)
    return val


close(E_M2(0.5), math.sqrt(0.5 / (2 * math.pi)) * (1 + 1 / math.sqrt(2)), 1e-5)


def proj(h):
    n = round(1 / h)
    return math.sqrt(h / (2 * math.pi)) * float(np.sum(1 / np.sqrt(np.arange(1, n + 1))))


for h, v_, d_ in ((0.04, 0.68932, 0.10856), (0.01, 0.74162, 0.05626), (0.0025, 0.76925, 0.02863)):
    close(proj(h), v_, 5e-6)
    close(math.sqrt(2 / math.pi) - proj(h), d_, 1e-5)
# zeta(1/2) を部分和の極限として（加速して）確かめる
n = 10 ** 6
S = float(np.sum(1 / np.sqrt(np.arange(1, n + 1, dtype=float))))
zeta = S - 2 * math.sqrt(n) - 0.5 / math.sqrt(n)
close(zeta, -1.4603545088, 1e-8)
close(-zeta / math.sqrt(2 * math.pi), 0.58260, 5e-6)
close(0.5826 * math.sqrt(0.01), 0.0583, 5e-5)
# 演習B5
h = (0.01 / 0.5826) ** 2
close(h, 2.95e-4, 2e-6)
assert abs((math.sqrt(2 / math.pi) - proj(1 / 3400)) - 0.01) < 2e-4


# ドリフトのある定常平均 m_h
def m_h(h, mu_=1.0):
    k = np.arange(1, int(60 / h) + 1, dtype=float)
    sd, m = np.sqrt(k * h), -mu_ * k * h
    return float(np.sum((sd * phi(m / sd) + m * Phi(m / sd)) / k))


for h, v_ in ((0.04, 0.3931), (0.01, 0.4442), (0.0025, 0.4715)):
    close(m_h(h), v_, 6e-5)
assert m_h(1e-4) < 0.5 and 0.5 - m_h(1e-4) < 0.007
# 演習C2の積分
for mu_ in (0.5, 2.0):
    val, _ = integrate.quad(lambda u: 2 * (phi(mu_ * u) - mu_ * u * (1 - Phi(mu_ * u))), 0, np.inf)
    close(val, 1 / (2 * mu_), 1e-8)

# 橋の最小値：密な乱数なしの方法として、鏡像の密度の比を数値微分
for c, w, h in ((0.3, 0.1, 0.5), (0.8, -0.2, 1.0)):
    d = 1e-6
    F = lambda w_: 1 - Phi((2 * c - w_) / math.sqrt(h))
    dens = (F(w + d) - F(w - d)) / (2 * d)
    close(dens / phi(w, scale=math.sqrt(h)), math.exp(-2 * c * (c - w) / h), 1e-6)
# 乱数から最小値を作る式が分布関数の逆になる
for u_, v_, h, s_, U in ((0.1, 0.3, 0.02, 1.0, 0.37), (1.0, 0.2, 0.5, 2.0, 0.9)):
    m = 0.5 * (u_ + v_ - math.sqrt((u_ - v_) ** 2 - 2 * s_ ** 2 * h * math.log(U)))
    assert m <= min(u_, v_)
    close(math.exp(-2 * (u_ - m) * (v_ - m) / (s_ ** 2 * h)), U, 1e-10)
close(math.exp(-2 * 0.1 * 0.1 / 0.01), 0.135, 5e-4)
# 例題：橋の1歩（最小値は分布関数を数値で解いて確かめる）
u_, v_ = 0.1, 0.1 - 0.04 + 0.2 * 0.5
mm = optimize.brentq(lambda m: math.exp(-2 * (u_ - m) * (v_ - m) / 0.04) - math.exp(-1), -2, min(u_, v_))
close(mm, -0.0146, 6e-5)
close(v_ - mm, 0.1746, 6e-5)
# 例題：罰則法で床の下の確率（密度の数値積分）
for e_, want, half in ((0.01, 0.17, 0.005), (0.0001, 0.018, 0.0005)):
    I = integrate.quad(lambda u: math.exp(2 * u - u * u / e_), 0, 40 * math.sqrt(e_))[0]
    close(I, math.sqrt(math.pi * e_) * math.exp(e_) * Phi(math.sqrt(2 * e_)), 1e-9)
    assert abs(I / (0.5 + I) - want) < half  # 本文の表示桁で一致
# 付表の補間で計算した本文の値
close(0.5040 + (0.0141 - 0.01) / 0.01 * (0.5080 - 0.5040), 0.5056, 5e-5)
close(0.01772 * 1.0001 * 0.5056, 0.00896, 5e-6)
# 弾性・吸収：終点が正の条件つきの密度と、床に当たらない道の密度は違う
x_, h_ = 0.1, 0.01
kill = lambda y: phi(y, x_, math.sqrt(h_)) - phi(y, -x_, math.sqrt(h_))
kz = integrate.quad(kill, 0, 2)[0]
assert abs(kill(0.05) / kz - phi(0.05, x_, math.sqrt(h_)) / Phi(x_ / math.sqrt(h_))) > 0.5
# (H5) の反例：p=exp(-x-t) は前進方程式をみたすが流れは -exp(-t)
xs_, ts_ = sp.symbols("xs_ ts_")
pe = sp.exp(-xs_ - ts_)
assert sp.simplify(sp.diff(pe, ts_) - sp.diff(pe, xs_)) == 0
# 多次元の境界条件：半平面、a=[[1,r],[r,1]] の部分積分の恒等式を数値積分で確かめる
r_ = 0.6
u1, u2 = sp.symbols("u1 u2", real=True)
p2 = (1 + u1 + u2 / 3) * sp.exp(-u1 - u2 ** 2)
f2 = (2 + u1 ** 2 + u2) * sp.exp(-2 * u1 - u2 ** 2)
b1, b2 = -1 + u2 / 4, u1 / 5
Lf2 = b1 * sp.diff(f2, u1) + b2 * sp.diff(f2, u2) + (sp.diff(f2, u1, 2) + 2 * r_ * sp.diff(f2, u1, u2) + sp.diff(f2, u2, 2)) / 2
Ls2 = -sp.diff(b1 * p2, u1) - sp.diff(b2 * p2, u2) + (sp.diff(p2, u1, 2) + 2 * r_ * sp.diff(p2, u1, u2) + sp.diff(p2, u2, 2)) / 2
J1 = b1 * p2 - (sp.diff(p2, u1) + r_ * sp.diff(p2, u2)) / 2
bd = f2 * J1 + p2 * (sp.diff(f2, u1) + r_ * sp.diff(f2, u2)) / 2  # n=(1,0), an=(1,r)
left = integrate.dblquad(sp.lambdify((u2, u1), p2 * Lf2 - f2 * Ls2, "math"), 0, 40, -7, 7)[0]
right = -integrate.quad(sp.lambdify(u2, bd.subs(u1, 0), "math"), -7, 7)[0]
close(left, right, 1e-6)
# OU の橋の中点の分散（多変量正規の条件付き分散を直接計算）
th, sg, h = 1.3, 0.8, 0.7
vst = sg ** 2 / (2 * th)
C = np.array([[vst * math.exp(-th * abs(a - b_)) for b_ in (0, h / 2, h)] for a in (0, h / 2, h)])
ix = [0, 2]
cond = C[1, 1] - C[1, ix] @ np.linalg.solve(C[np.ix_(ix, ix)], C[ix, 1])
close(cond, sg ** 2 * math.tanh(th * h / 2) / (2 * th))

# 罰則法：正規化定数が 1/lambda に近づく
for muv, sv in ((1.0, 1.0), (2.0, 0.7)):
    lam = 2 * muv / sv ** 2
    extra = [integrate.quad(lambda u: math.exp(lam * u - u ** 2 / (e * sv ** 2)), 0, np.inf)[0] for e in (0.1, 0.01, 0.001)]
    assert extra[0] > extra[1] > extra[2] and extra[2] < 0.05
    # 密度は J=bp-(s^2/2)p'=0
    e = 0.1
    xs = sp.symbols("xs")
    pneg = sp.exp(-lam * xs - xs ** 2 / (e * sv ** 2))
    assert abs(float(((-muv - xs / e) * pneg - sv ** 2 / 2 * sp.diff(pneg, xs)).subs(xs, -0.3))) < 1e-9

# 切断正規分布の平均
for m_, v_ in ((0.3, 0.5), (1.5, 0.2)):
    c = m_ / math.sqrt(v_)
    Z = Phi(c)
    val, _ = integrate.quad(lambda x: x * phi(x, m_, math.sqrt(v_)) / Z, 0, np.inf)
    close(val, m_ + math.sqrt(v_) * phi(c) / Z)
# 反射OU (m=0) の遷移密度の総和
vd, x0 = 0.4, 0.9
val, _ = integrate.quad(lambda y: phi(y, x0, math.sqrt(vd)) + phi(y, -x0, math.sqrt(vd)), 0, np.inf)
close(val, 1.0)
# 演習B4
close(integrate.quad(lambda x: (1 + x) ** -2, 0, np.inf)[0], 1.0)

# 反射の反例：x=t^2 は x'=2 sqrt(x)
tt = sp.symbols("tt", positive=True)
assert sp.simplify(sp.diff(tt ** 2, tt) - 2 * sp.sqrt(tt ** 2)) == 0

print("check_ch02: all assertions passed")
