"""第11章の数値実験: 繰り込み変換の流れ、固定点、独立な和、間引いた鎖.

実行の前に決めた合否の基準 (結果を見た後に変えない):
  (a) K = 1 の級数 (式 eq:11-err の m = 5) が、転送行列の最大固有値を数値で求めた psi と
      1e-8 以内で合う.
  (b) K' = (1/2) log cosh 4K の正の固定点を二分法、微分を中心差分で求め、定理 thm:11-mk の
      式 (x^3 = x^2 + x + 1 の根) の K*、lambda と 1e-6 以内で合う.
  (c) 2^n 個の指数分布の和の標準化と標準正規分布の分布関数の差の最大 D_n が、
      エッジワース展開の主な項 0.133 * 2^(-n/2) と n = 6..10 で 10% 以内.
  (d) 種 1101, 1102, 1103 のそれぞれで、K = 1 の開いた鎖の 2e6 本のボンドを1つおきに読み、
      例題の最尤推定量から K_hat を作る. M = 1e6, t' = tanh(1)^2, SE = 1/sqrt(M (1 - t'^2)).
      |K_hat - K'| <= 3 SE なら合格、K_hat が K = 1 の 3 SE 以内なら失敗.
どれかが外れたら不合格と表示して非0で終了し、そのまま報告する.
後からの注記: (d) の実装と本文は、隣り合う2本のボンドの積 (向きを1つおきに読むことになる. 10^6 組).
"""
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
ok = True


def judge(name, cond, detail):
    global ok
    ok &= bool(cond)
    print(f"{name}: {'合格' if cond else '不合格'}  {detail}")


# (a) 級数と転送行列
K, series = 1.0, 0.0
for n in range(5):
    series += (0.5 * math.log(2) + 0.25 * math.log(math.cosh(2 * K))) / 2**n
    K = 0.5 * math.log(math.cosh(2 * K))
series += math.log(2) / 2**5
T = np.array([[math.e, 1 / math.e], [1 / math.e, math.e]])
exact = math.log(max(np.linalg.eigvalsh(T)))
judge("(a)", abs(series - exact) < 1e-8, f"差 {series - exact:.2e}")


# (b) 近似の固定点
def R(k):
    return 0.5 * math.log(math.cosh(4 * k))


lo, hi = 0.1, 1.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if R(mid) < mid else (lo, mid)
lam = (R(lo + 1e-5) - R(lo - 1e-5)) / 2e-5
x = max(r.real for r in np.roots([1, -1, -1, -1]) if abs(r.imag) < 1e-12)
judge("(b)", abs(lo - 0.5 * math.log(x)) < 1e-6 and abs(lam - (2 - 2 / x**3)) < 1e-6,
      f"K*={lo:.7f} lambda={lam:.7f}")


# (c) 独立な和と正規分布の差. 和はガンマ分布 (形 m, 尺度 1) で、分布関数は級数で厳密
def gamma_cdf(y, m):
    """P(Gamma(m,1) <= y) = P(Poisson(y) >= m) を配列 y で計算する."""
    y = np.asarray(y, float)
    ks = np.arange(0, int(m + 12 * math.sqrt(m) + 60))
    lg = np.array([math.lgamma(k + 1) for k in ks])
    with np.errstate(divide="ignore"):
        logp = ks[None, :] * np.log(y)[:, None] - y[:, None] - lg[None, :]
    p = np.exp(logp)
    return 1.0 - p[:, ks < m].sum(axis=1)


def phi_cdf(z):
    return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])


ns, D = list(range(0, 11)), []
for n in ns:
    m = 2**n
    z = np.linspace(max(-6.0, -math.sqrt(m) + 1e-9), 6.0, 6001)
    y = m + math.sqrt(m) * z
    diff = np.abs(gamma_cdf(y, m) - phi_cdf(z)).max()
    if m < 36:  # z < -sqrt(m) では和の分布関数は 0
        diff = max(diff, 0.5 * (1 + math.erf(-math.sqrt(m) / math.sqrt(2))))
    D.append(diff)
lead = [0.133 * 2 ** (-n / 2) for n in ns]
ratios = {n: D[n] / lead[n] for n in ns}
judge("(c)", all(abs(ratios[n] - 1) <= 0.1 for n in range(6, 11)),
      " ".join(f"n={n}:{ratios[n]:.3f}" for n in ns))

FIGS.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(5.0, 3.2))
ax.semilogy(ns, D, "o", label="exact")
ax.semilogy(ns, lead, "-", label=r"$0.133\cdot 2^{-n/2}$")
ax.set_xlabel("n (number of pairings)")
ax.set_ylabel(r"$D_n=\sup|F_n-\Phi|$")
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "ch11_sim.pdf")

# (d) 間引いた鎖. ボンド s_i s_{i+1} は独立 (開いた鎖)
K0, M = 1.0, 10**6
t0 = math.tanh(K0)
tp = t0**2
Kp = math.atanh(tp)
se = 1.0 / math.sqrt(M * (1 - tp**2))
for seed in (1101, 1102, 1103):
    rng = np.random.default_rng(seed)
    bonds = np.where(rng.random(2 * M) < (1 + t0) / 2, 1, -1).astype(np.int8)
    thinned = bonds[0::2] * bonds[1::2]
    xhat = 2 * np.count_nonzero(thinned == 1) / M - 1
    khat = math.atanh(xhat)
    judge(f"(d) seed {seed}", abs(khat - Kp) <= 3 * se and abs(khat - K0) > 3 * se,
          f"K_hat={khat:.5f} K'={Kp:.5f} SE={se:.5f}")

# 結果を見た後に加えた診断 (合否の判定は変えない). 種 1102 が 3 SE を超えたので、
# 推定量の式と SE の式が正しいかを、別の種 40 個の z = (K_hat - K') / SE で調べる.
z = []
for seed in range(2001, 2041):
    rng = np.random.default_rng(seed)
    bonds = np.where(rng.random(2 * M) < (1 + t0) / 2, 1, -1).astype(np.int8)
    xhat = 2 * np.count_nonzero(bonds[0::2] * bonds[1::2] == 1) / M - 1
    z.append((math.atanh(xhat) - Kp) / se)
z = np.array(z)
print(f"診断 (後から追加): z の平均 {z.mean():.3f}, 標準偏差 {z.std(ddof=1):.3f}, |z|>3 の数 {int((np.abs(z) > 3).sum())}/40")

sys.exit(0 if ok else 1)
