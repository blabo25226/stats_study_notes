"""第9章の乱数実験と図 figs/ch09_confound.pdf。

以下は結果を見る前に決めた（実行後に変えない）。
シード   : 20261225（SeedSequence.spawn で実験ごとに独立な流れ）。
実験1    : 2レポーター（Z は 1,3 を確率 1/2、X_i|Z は独立な Po(10Z)）。細胞数 n=100 の
           標本を R=20000 回作り、標本共分散 C の平均と分散、D=平均(X1-X2)^2/2 の平均と分散を
           理論値 100、47.4646...、20、11.1 と比べる。
実験2    : 不均等分裂（周期中の合成数 Po(74)、分裂の割合は 0.4 か 0.6 を確率 1/2）。
           系譜 10^6 本を空から 40 周期進め、分裂直後の平均、分散、3次の中心モーメントを
           74、370、2490.186 と比べる。40 周期での初期値の影響は 0.6^40 以下。
合否     : 比較は 7 個。|推定値-理論値| <= z*SE（z は両側確率 0.005/7 の標準正規点）かつ
           SE <= 0.02*理論値。1つでも外れたら非0で終了。
SE       : 独立な繰り返しについて、各推定量の標本標準偏差/sqrt(繰り返し数)。
           分散と3次モーメントは、影響関数（中心化した2乗、3乗-3*分散*偏差）の標準偏差を使う。
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import stats

print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
s1, s2 = (np.random.default_rng(s) for s in np.random.SeedSequence(20261225).spawn(2))
z = stats.norm.ppf(1 - 0.005 / 7 / 2)
results = []


def judge(name, est, se, theory):
    ok = abs(est - theory) <= z * se and se <= 0.02 * abs(theory)
    results.append(ok)
    print(f"{name}: est={est:.4f} theory={theory:.4f} se={se:.4f} "
          f"dev={(est - theory) / se:+.2f}SE rel_se={se / abs(theory):.4f} {'OK' if ok else 'NG'}")


# 実験1
R, n = 20000, 100
Z = s1.choice([1, 3], size=(R, n))
X1 = s1.poisson(10 * Z)
X2 = s1.poisson(10 * Z)
C = ((X1 - X1.mean(1, keepdims=True)) * (X2 - X2.mean(1, keepdims=True))).sum(1) / (n - 1)
D = ((X1 - X2) ** 2).mean(1) / 2
for name, a, mean_th, var_th in [("C", C, 100.0, 14500 / n - (n - 2) * 1e4 / (n * (n - 1)) + 14400 / (n * (n - 1))),
                                 ("D", D, 20.0, 11.1)]:
    d = a - a.mean()
    judge("mean " + name, a.mean(), a.std(ddof=1) / np.sqrt(R), mean_th)
    judge("var " + name, a.var(ddof=1), (d**2).std(ddof=1) / np.sqrt(R), var_th)

# 実験2
M = 10**6
X = np.zeros(M, dtype=np.int64)
for _ in range(40):
    pre = X + s2.poisson(74, size=M)
    q = np.where(s2.random(M) < 0.5, 0.4, 0.6)
    X = s2.binomial(pre, q)
d = X - X.mean()
v = (d**2).mean()
t3 = (d**3).mean()
judge("mean X", X.mean(), X.std(ddof=1) / np.sqrt(M), 74.0)
judge("var X", v, (d**2).std(ddof=1) / np.sqrt(M), 370.0)
judge("third X", t3, (d**3 - 3 * v * d).std(ddof=1) / np.sqrt(M), 2490.186046511628)


# 図：厳密な分布（反復計算）、負の二項分布、乱数実験
def thin(N, q):
    return np.array([stats.binom.pmf(np.arange(N), k, q) for k in range(N)])


N = 420
T = 0.5 * (thin(N, 0.4) + thin(N, 0.6))
pois = stats.poisson.pmf(np.arange(N), 74)
p = pois.copy()
for _ in range(60):
    p = np.convolve(p, pois)[:N] @ T
grid = np.arange(20, 161)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.0, 2.9))
ax.plot(grid, p[grid], color="#1F4E79", lw=1.6, label="model A (uneven division)")
ax.plot(grid, stats.nbinom.pmf(grid, 18.5, 0.2), color="#B35C00", lw=1.6, ls="--", label="model B (burst, NB)")
hist = np.bincount(X, minlength=N)[:N] / M
ax.plot(grid[::4], hist[grid[::4]], "o", ms=3, color="#1F4E79", label="model A, simulation")
ax.set_xlabel("number of molecules $n$")
ax.set_ylabel("probability")
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
figdir = pathlib.Path(__file__).resolve().parent.parent / "figs"
figdir.mkdir(exist_ok=True)
fig.savefig(figdir / "ch09_confound.pdf")

print(f"z={z:.3f}; {sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
