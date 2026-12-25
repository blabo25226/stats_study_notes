"""第7章の乱数実験。

目的: (1) OU過程 (theta=sigma=1, mu=0, x=0) の時刻8の分散を、厳密な遷移と陽的オイラー法で比べる。
      (2) 振動子 (k=2, gamma=nu=1) の陽的オイラー法の定常共分散。
      (3) 積分観測 I_1 = int_0^1 X ds の分散と X_1 との共分散（X_0=0）。
理論値: (1) 厳密: 定理の定常分散 0.5（時刻8で差は1e-7以下）。オイラー: 0.5/(1-h/2)。
        (2) 離散の連鎖のリヤプノフ方程式 S=MSM'+hQ の解。
        (3) 本文・解答の式（X_0 は定数）。
シード: 20261226。SeedSequence.spawn で流れを分ける。
道の数: (1) 1e6 本、(2) 4e5 本、(3) 4e5 本（刻み 0.01 の厳密な遷移と台形則）。
合否（実行前に固定）: 比較の数 k=7 に対し、|推定-理論| <= z*SE （z は両側 0.005/k の正規点）
        かつ SE <= 0.02*|理論値|。
失敗条件の例: オイラー法 h=0.5 は連続の方程式の値 0.5 から z*SE を超えて外れるはず（外れなければ不合格）。
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import norm

SEED = 20261226
K_CMP = 7
Z = norm.ppf(1 - 0.005 / (2 * K_CMP))
rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(6)]
results = []


def judge(name, est, se, theory):
    good = abs(est - theory) <= Z * se and se <= 0.02 * abs(theory)
    results.append(good)
    print(f"{name}: est={est:.5f} theory={theory:.5f} SE={se:.5f} dev={(est-theory)/se:+.2f}SE {'PASS' if good else 'FAIL'}")


def var_se(x):
    v = x.var(ddof=1)
    return v, v * np.sqrt(2 / (len(x) - 1))


def ou_var(rng, h, exact, n=10**6, T=8.0):
    x = np.zeros(n)
    a = np.exp(-h) if exact else 1 - h
    s = np.sqrt((1 - np.exp(-2 * h)) / 2) if exact else np.sqrt(h)
    for _ in range(int(round(T / h))):
        x = a * x + s * rng.standard_normal(n)
    return var_se(x)


v, se = ou_var(rngs[0], 0.5, True)
judge("OU exact h=0.5", v, se, 0.5)
em = {}
for i, h in enumerate((0.5, 0.125)):
    v, se = ou_var(rngs[1 + i], h, False)
    em[h] = v
    judge(f"OU EM h={h}", v, se, 0.5 / (1 - h / 2))
bias_seen = abs(em[0.5] - 0.5) > Z * (em[0.5] * np.sqrt(2 / 1e6))
print("EM h=0.5 differs from continuous value 0.5:", bias_seen)

# (2) 振動子
rng = rngs[3]
h, n = 0.05, 4 * 10**5
A = np.array([[0.0, 1], [-2, -1]])
M = np.eye(2) + h * A
S = solve_discrete_lyapunov(M, h * np.diag([0.0, 1.0]))
x = np.zeros((2, n))
for _ in range(int(round(25 / h))):
    xi = rng.standard_normal(n) * np.sqrt(h)
    x = np.array([x[0] + h * x[1], x[1] + h * (-2 * x[0] - x[1]) + xi])
for i, nm in ((0, "p"), (1, "s")):
    v, se = var_se(x[i])
    judge(f"oscillator EM var {nm}", v, se, S[i, i])

# (3) 積分観測
rng = rngs[4]
h, n, T = 0.01, 4 * 10**5, 1.0
a, s = np.exp(-h), np.sqrt((1 - np.exp(-2 * h)) / 2)
x = np.zeros(n)
integ = np.zeros(n)
for _ in range(int(round(T / h))):
    new = a * x + s * rng.standard_normal(n)
    integ += h * (x + new) / 2
    x = new
e = np.exp(-T)
var_i = T - 2 * (1 - e) + (1 - e * e) / 2
cov = (1 - e) ** 2 / 2
v, se = var_se(integ)
judge("Var I_1", v, se, var_i)
prod = (x - x.mean()) * (integ - integ.mean())
judge("Cov(X_1,I_1)", prod.sum() / (n - 1), prod.std(ddof=1) / np.sqrt(n), cov)

# 図
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
rng = rngs[5]
N = 1000
t = np.linspace(0, 1, N + 1)
for _ in range(4):
    W = np.concatenate([[0], np.cumsum(rng.standard_normal(N) * np.sqrt(1 / N))])
    ax[0].plot(t, t + W - t * W[-1], lw=0.8)  # 分布が同じ橋 W_t - t W_1 + t
ax[0].plot(t, t, "k--", lw=1)
ax[0].set_xlabel("t")
ax[0].set_ylabel("X")
hs = np.linspace(0.01, 0.6, 100)
ax[1].plot(hs, 0.5 / (1 - hs / 2), label="Euler (formula)")
ax[1].plot(list(em), list(em.values()), "o", label="Euler (simulation)")
ax[1].axhline(0.5, ls="--", color="k", lw=1, label="exact")
ax[1].set_xlabel("h")
ax[1].set_ylabel("stationary variance")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch07_sim.pdf")

print(f"z={Z:.3f}, passed {sum(results)}/{len(results)}")
raise SystemExit(0 if all(results) and bias_seen and len(results) == K_CMP else 1)
