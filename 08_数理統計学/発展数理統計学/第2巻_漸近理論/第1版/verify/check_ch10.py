"""第10章の本文と演習解答の数値・恒等式の検算。不一致なら非0で終わる。"""
import itertools
import sys

import numpy as np
from scipy import integrate, stats

FAIL = []


def ok(name, cond):
    if not cond:
        FAIL.append(name)


def close(name, a, b, tol=1e-8):
    ok(f"{name}: {a} vs {b}", abs(a - b) <= tol * max(1.0, abs(b)))


Phi = stats.norm.cdf
quad = lambda f, a=-np.inf, b=np.inf: integrate.quad(f, a, b, limit=400, epsabs=1e-13, epsrel=1e-13)[0]

# コーシー: 情報量 1/2、中央値の漸近分散 pi^2/4、比 0.81
p = lambda u: 1 / (np.pi * (1 + u * u))
close("cauchy I", quad(lambda u: (2 * u / (1 + u * u)) ** 2 * p(u)), 0.5)
close("cauchy median var", 1 / (4 * p(0) ** 2), np.pi ** 2 / 4)
ok("efficiency 0.81", abs(2 / (np.pi ** 2 / 4) - 0.81) < 0.005)

# 1段階の推定量
u = np.array([-2, -1, 1, 2, 5], float) - 1
s = np.sum(2 * u / (1 + u * u))
d = np.sum(2 * (1 - u * u) / (1 + u * u) ** 2)
ok("onestep sum", abs(s - 0.0706) < 5e-5 and abs(d - 1.496) < 5e-4)
ok("onestep", abs(1 + s / d - 1.047) < 5e-4 and abs(1 + s / 5 / 0.5 - 1.028) < 5e-4)

# 正規 (mu, v) の情報量
mu, v = 0.7, 2.3
pn = lambda x: stats.norm.pdf(x, mu, v ** 0.5)
sc = [lambda x: (x - mu) / v, lambda x: -1 / (2 * v) + (x - mu) ** 2 / (2 * v * v)]
I = np.array([[quad(lambda x: sc[i](x) * sc[j](x) * pn(x)) for j in range(2)] for i in range(2)])
ok("normal I", np.allclose(I, np.diag([1 / v, 1 / (2 * v * v)])))

# ラプラス: E m_h = 1-|h|-exp(-|h|)、DQM の残り
for h in [0.3, -0.8, 0.05]:
    lap = lambda x: 0.5 * np.exp(-abs(x))
    val = sum(quad(lambda x: (abs(x) - abs(x - h)) * lap(x), a, b)
              for a, b in [(-np.inf, min(0, h)), (min(0, h), max(0, h)), (max(0, h), np.inf)])
    close("laplace Pm", val, 1 - abs(h) - np.exp(-abs(h)), 1e-7)
rem = []
for h in [0.1, 0.01]:
    f = lambda x: (np.sqrt(0.5 * np.exp(-abs(x - h))) - np.sqrt(0.5 * np.exp(-abs(x)))
                   * (1 + 0.5 * h * np.sign(x))) ** 2
    rem.append((quad(f, -np.inf, 0) + quad(f, 0, h) + quad(f, h, np.inf)) / h ** 2)
ok("laplace DQM remainder -> 0", rem[1] < rem[0] / 5 and rem[1] < 0.01)

# log の余り |2log(1+w/2)-w+w^2/4| <= |w|^3 (|w|<=1)
w = np.linspace(-1, 1, 200001)
ok("log remainder", np.all(np.abs(2 * np.log1p(w / 2) - w + w * w / 4) <= np.abs(w) ** 3 + 1e-15))

# 過分散のポアソン
ok("pois ci", abs(1.96 * np.sqrt(4 / 100) - 0.39) < 0.005 and abs(1.96 * 3 / 10 - 0.59) < 0.005)
ok("pois cov", abs(2 * Phi(1.96 / 2 ** 0.5) - 1 - 0.834) < 5e-4 and abs(1 - 2 * 0.0823 - 0.84) < 0.005)
ok("dup cov", abs(2 * Phi(1.96 / 5 ** 0.5) - 1 - 0.619) < 5e-4)

# 比の推定
D = np.array([1 / 3, -6 / 9])
close("ratio var", D @ np.array([[4, 1], [1, 1]]) @ D, 4 / 9)
ok("ratio se", abs((2 / 3) / 10 - 0.067) < 5e-4)

# 分散安定化
ok("sqrt ci", abs((2 - 0.196) ** 2 - 3.25) < 0.006 and abs((2 + 0.196) ** 2 - 4.82) < 0.006)
ok("wald ci", abs(4 - 1.96 * 0.4 - 3.22) < 0.005 and abs(4 + 1.96 * 0.4 - 4.78) < 0.006)

# 反例 (乱数推定量): 有限の n で E, MSE
for n in [5, 50]:
    s2 = 1.7
    close("mse", s2 / n + n * n / n, s2 / n + n)
    close("var", s2 / n + n - 1, s2 / n + n * n * (1 / n) * (1 - 1 / n))

# 単調型 Huber: a = P(|e|<1)、e~t(3)
e = stats.t(3)
psi = lambda x: np.clip(x, -1, 1)
Psi = lambda h: quad(lambda x: psi(x - h) * e.pdf(x), -np.inf, -1 + h) + quad(
    lambda x: psi(x - h) * e.pdf(x), -1 + h, 1 + h) + quad(lambda x: psi(x - h) * e.pdf(x), 1 + h, np.inf)
close("huber a", -(Psi(1e-4) - Psi(-1e-4)) / 2e-4, e.cdf(1) - e.cdf(-1), 1e-5)

# A1, A2
ok("A1", abs(0.5 - 0.098 - 0.402) < 1e-9)
ok("A2", abs(np.log(4) - 1.386) < 5e-4 and abs(1 / np.sqrt(100 * 0.16) - 0.25) < 1e-12
   and abs(1.386 - 0.49 - 0.896) < 1e-9)
# A3: g''(1)
g = lambda l: l * np.exp(-l)
close("A3", (g(1 + 1e-4) - 2 * g(1) + g(1 - 1e-4)) / 1e-8, -np.exp(-1), 1e-5)
# A4
close("A4 B", quad(lambda x: (1 - x) ** 2 * 0.5, 0, 2), 1 / 3)
# B3: I=1/8
close("B3", 0.5 * 0.25, 1 / 8)
# B4
A, B = (1 + 4) / 2, (1 + 16) / 2
close("B4 var", B / A ** 2, 1.36)
ok("B4 cov", abs(1.96 / np.sqrt(1.36) - 1.68) < 0.002 and abs(2 * Phi(1.68) - 1 - 0.907) < 5e-4
   and abs(stats.norm.sf(1.68) - 0.0465) < 5e-5)
# B5
ok("B5", abs(np.exp(0.39) - 1.4770) < 5e-5 and abs(1.4770 * 1.002 - 1.480) < 5e-4
   and abs(10 * np.exp(-0.392) - 6.76) < 0.005 and abs(10 * np.exp(0.392) - 14.80) < 0.005
   and abs(10 / 1.480 - 6.76) < 0.005 and abs(10 * 1.480 - 14.80) < 1e-9)
# B4: 残差から作る sigma^2 の極限 5/2（離散の Z、正規誤差で確認）
rs = np.random.default_rng(1)
Zs = rs.choice([1.0, 2.0], size=400000)
Ys = 0.7 * Zs + Zs * rs.standard_normal(Zs.size)
bh = np.sum(Zs * Ys) / np.sum(Zs * Zs)
ok("B4 sigma2", abs(np.mean((Ys - bh * Zs) ** 2) - 2.5) < 0.05)

# 誤ったモデルでも A=B: N(theta,1) に P(X=±1)=1/2
xs = np.array([-1.0, 1.0])
close("A=B example", np.mean((xs - xs.mean()) ** 2), 1.0)
# (H5) の一致性を外す例: psi=(x-t)(t-1)
psi5 = lambda x, t: (x - t) * (t - 1)
xx = rs.standard_normal(50)
ok("H5 root", np.all(psi5(xx, 1.0) == 0))
close("H5 A", -np.mean((psi5(xx - xx.mean(), 1e-5) - psi5(xx - xx.mean(), -1e-5)) / 2e-5), -1.0, 1e-6)
# U(0,theta) は DQM でない: 区間 (t0, t0+h) だけで h/(t0+h)
for h in [1e-2, 1e-4]:
    close("uniform DQM", quad(lambda x: 1 / (1 + h), 1, 1 + h), h / (1 + h))
# 図10.1: 根と接線の根
close("fig tangent", 1 + 0.45 / 0.85, 1.529, 1e-3)
close("fig root", 1 + (0.85 - np.sqrt(0.85 ** 2 - 4 * 0.25 * 0.45)) / 0.5, 1.656, 1e-3)


# C3: 2変量正規の phi の分散（ガウス・エルミート求積）
x, wt = np.polynomial.hermite_e.hermegauss(30)
wt = wt / wt.sum()
for rho in [-0.7, 0.0, 0.6]:
    m1 = m2 = 0.0
    for (a, wa), (b, wb) in itertools.product(zip(x, wt), repeat=2):
        yv = rho * a + np.sqrt(1 - rho ** 2) * b
        phi = a * yv - rho / 2 * (a * a + yv * yv)
        m1 += wa * wb * phi
        m2 += wa * wb * phi * phi
    close("C3 mean", m1, 0.0)
    close("C3 var", m2 - m1 * m1, (1 - rho ** 2) ** 2)
ok("C3 z", abs(np.arctanh(0.6) - np.log(2)) < 1e-12 and abs(0.6931 - 0.196 - 0.497) < 2e-4)
ok("C3 exp", abs(np.exp(0.99) - 2.691) < 5e-4 and abs(np.exp(1.78) - 5.930) < 5e-4)
ok("C3 ci", abs(1.691 / 3.691 - 0.46) < 0.005 and abs(4.930 / 6.930 - 0.71) < 0.005
   and abs(np.tanh(0.497) - 0.46) < 0.005 and abs(np.tanh(0.889) - 0.71) < 0.005)

# C1: 最適重み（離散の Z で乱択した重みが下界を下回らない）
rng = np.random.default_rng(20261233)
z = np.array([0.5, 1.0, 2.0])
Dz = z * np.exp(0.3 * z)
vz = 2 * np.exp(0.3 * z)
var = lambda wv: np.mean(wv ** 2 * vz) / np.mean(wv * Dz) ** 2
best = 1 / np.mean(Dz ** 2 / vz)
close("C1 attain", var(Dz / vz), best)
ok("C1 bound", all(var(rng.normal(size=3)) >= best - 1e-12 for _ in range(1000)))

# D1: OU の積分の長期分散 = 2 s^2 Delta/theta
for th, De, s2 in [(0.5, 1.0, 1.3), (2.0, 0.3, 0.8)]:
    var_i = 2 * s2 * (th * De - 1 + np.exp(-th * De)) / th ** 2
    num = 2 * s2 * quad(lambda t: (De - t) * np.exp(-th * t), 0, De)
    close("D1 var", num, var_i)
    cov = lambda k: s2 * np.exp(-th * (k - 1) * De) * (1 - np.exp(-th * De)) ** 2 / th ** 2
    num1 = s2 * integrate.dblquad(lambda t, s: np.exp(-th * (t - s)), 0, De, 2 * De, 3 * De)[0]
    close("D1 cov", num1, cov(2))
    lr = var_i + 2 * sum(cov(k) for k in range(1, 400))
    close("D1 long-run", lr, 2 * s2 * De / th)
    sig2 = 2 * th * s2
    close("D1 limit", sig2 / (th ** 2 * De), 2 * s2 / (th * De))
    close("D1 ratio", (2 * s2 / (th * De)) / (var_i / De ** 2), th * De / (th * De - 1 + np.exp(-th * De)))
    # 有限の n での n Var(mu_hat) は第2項の分だけ極限と違い、1/n で近づく
    nn = 2000
    fin = (var_i + 2 * sum((1 - k / nn) * cov(k) for k in range(1, nn))) / De ** 2
    ok("D1 finite n", abs(fin - 2 * s2 / (th * De)) < 10 * s2 / (nn * (th * De) ** 2))

# 定理10.22の後の注意と 10.6 節の使い分け
_z = np.random.default_rng(1).standard_normal(1000)
for _n in (10, 1000):
    close("delta abs", np.max(np.abs(np.sqrt(_n) * np.abs(_z / np.sqrt(_n)) - np.abs(_z))), 0.0)
    _g = (0.0 + (_z / np.sqrt(_n)) ** 2)
    close("delta degenerate W", np.max(np.abs(_n * _g - _z ** 2)), 0.0)
    ok("delta cubic", np.max(np.abs(_n * (_z / np.sqrt(_n)) ** 3)) < 100 / np.sqrt(_n))
# A2・C3：常用対数表からの自然対数
ok("A2 log4", abs(2.3026 * 0.6021 - 1.386) < 5e-4)
ok("C3 log2", abs(2.3026 * 0.3010 - 0.6931) < 5e-5)

print("failures:", len(FAIL))
for f in FAIL:
    print("  ", f)
sys.exit(1 if FAIL else 0)
