"""設計書R9の数式の検算。

1. 見本の問題（指数分布のジニ平均差）の分布・共分散・分散・効率
2. 「数学的落とし穴」の節に書いた式と数値

過去問の問題文・データは使わない。
実行: python r9_check_math.py （NumPy・SciPy・SymPy、乱数の種は固定、数秒で終わる）
"""
import math

import numpy as np
import sympy as sp
from scipy import stats

SEED = 20261224
rng = np.random.default_rng(SEED)
ng = 0


def check(name, ok, detail=""):
    global ng
    ng += not ok
    print("OK " if ok else "NG ", name, detail)


# --- 1. 見本の問題（theta = 1 に尺度化） ---
u, v = sp.symbols("u v", positive=True)
h1 = sp.integrate((u - v) * sp.exp(-v), (v, 0, u)) + sp.integrate(
    (v - u) * sp.exp(-v), (v, u, sp.oo)
)
check("h1(u) = u-1+2exp(-u)", sp.simplify(h1 - (u - 1 + 2 * sp.exp(-u))) == 0)
m1 = sp.integrate(sp.expand(h1 * sp.exp(-u)), (u, 0, sp.oo))
m2 = sp.integrate(sp.expand(h1**2 * sp.exp(-u)), (u, 0, sp.oo))
check("E h1 = 1, Cov = 1/3", (m1, sp.simplify(m2 - m1**2)) == (1, sp.Rational(1, 3)))

n = sp.symbols("n", integer=True, positive=True)
pairs = n * (n - 1) / 2
var_g = (pairs * 1 + pairs * 2 * (n - 2) * sp.Rational(1, 3)) / pairs**2
check(
    "Var G = 2(2n-1)/(3n(n-1))",
    sp.simplify(var_g - sp.Rational(2, 3) * (2 * n - 1) / (n * (n - 1))) == 0,
)
eff = sp.simplify((1 / n) / var_g)
check("効率の極限 3/4", sp.limit(eff, n, sp.oo) == sp.Rational(3, 4))
check("n=10 の効率 27/38", eff.subs(n, 10) == sp.Rational(27, 38), f"{27/38:.4f}")

R, N = 400_000, 10
x = np.sort(rng.exponential(size=(R, N)), axis=1)
w = 2 * np.arange(1, N + 1) - N - 1
g = 2 * (x @ w) / (N * (N - 1))
target = 38 / 270
se_var = np.std((g - g.mean()) ** 2) / math.sqrt(R)
check("シミュレーション E G", abs(g.mean() - 1) < 4 * g.std() / math.sqrt(R), f"{g.mean():.4f}")
check("シミュレーション Var G", abs(g.var() - target) < 4 * se_var, f"{g.var():.5f} 理論 {target:.5f}")
# E[G | 標本平均] = 標本平均 なら Cov(G, 平均) = Var(平均) = 1/N
xb = x.mean(axis=1)
prod = (g - 1) * (xb - 1)
check("Cov(G,平均)=1/n", abs(prod.mean() - 0.1) < 4 * prod.std() / math.sqrt(R), f"{prod.mean():.5f}")
d = [1, 3, 4, 8]
gd = sum(abs(a - b) for i, a in enumerate(d) for b in d[i + 1 :]) / 6
check("数値例 G=11/3, 平均=4", abs(gd - 11 / 3) < 1e-12 and np.mean(d) == 4)

# --- 2. 落とし穴 ---
p3 = 2 * stats.norm.sf(3)
check("3シグマ限界の平均連長", abs(1 / p3 - 370.4) < 0.1, f"{1/p3:.2f}")

# Cpk=1 の不良率の範囲：規格の片側までが3sigma、反対側は3sigma以上
other = np.linspace(3, 20, 2000)
rate = stats.norm.sf(3) + stats.norm.sf(other)
check(
    "Cpk=1 の不良率は (0.00135, 0.0027]",
    math.isclose(rate.max(), p3) and rate.min() >= stats.norm.sf(3),
    f"{rate.min():.5f}..{rate.max():.5f}",
)
# Cp=1 で中心がずれると不良率は 0.0027 以上
shift = np.linspace(0, 3, 301)
rate = stats.norm.sf(3 - shift) + stats.norm.sf(3 + shift)
check("Cp=1 の不良率は 0.0027 以上", rate.min() >= p3 - 1e-15 and rate.argmin() == 0)

# ARCH(1) の尖度 3(1-b^2)/(1-3b^2)、条件 3b^2<1
b, a = sp.symbols("b a", positive=True)
s2 = a / (1 - b)
Es4 = sp.symbols("Es4")
sol = sp.solve(sp.Eq(Es4, a**2 + 2 * a * b * s2 + b**2 * 3 * Es4), Es4)[0]
check(
    "ARCH(1) の尖度",
    sp.simplify(3 * sol / s2**2 - 3 * (1 - b**2) / (1 - 3 * b**2)) == 0,
)

# 比例配分とNeyman配分の分散の差 = sum p(sigma - 平均sigma)^2 / n
p = rng.dirichlet(np.ones(4))
s = rng.uniform(1, 5, 4)
diff = (p * s**2).sum() - (p * s).sum() ** 2
check("比例配分 - Neyman配分", math.isclose(diff, (p * (s - (p * s).sum()) ** 2).sum()))

# 残差回帰：係数は一致。残差平方和は y を残差化したときだけ一致
m = 40
X = rng.normal(size=(m, 2))
X[:, 1] += 0.8 * X[:, 0]
y = X @ [0.3, 0.7] + rng.normal(size=m)
beta, rss_full = np.linalg.lstsq(X, y, rcond=None)[:2]
x1, x2 = X.T
z = x1 - x2 * (x1 @ x2) / (x2 @ x2)
yr = y - x2 * (y @ x2) / (x2 @ x2)
al, al_r = (z @ y) / (z @ z), (z @ yr) / (z @ z)
rss_raw, rss_res = ((y - al * z) ** 2).sum(), ((yr - al_r * z) ** 2).sum()
check("残差回帰の係数", np.allclose([al, al_r], beta[0]))
check(
    "残差平方和",
    math.isclose(rss_res, rss_full[0]) and rss_raw > rss_full[0] * 1.001,
    f"重回帰 {rss_full[0]:.3f} / yを残差化 {rss_res:.3f} / yそのまま {rss_raw:.3f}",
)

# ゼロ切断Poissonの平均 tau/(1-exp(-tau)) は1から単調増加：標本平均1なら正の解がない
t = np.linspace(1e-6, 20, 100_000)
mean = t / -np.expm1(-t)
check("ゼロ切断Poissonの平均", bool(np.all(np.diff(mean) > 0)) and abs(mean[0] - 1) < 1e-5)

print("NGの数:", ng)
raise SystemExit(ng > 0)
