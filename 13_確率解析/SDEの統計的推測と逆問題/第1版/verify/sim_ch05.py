"""第5章の数値実験。シミュレーションに基づく方法の4つの主張を乱数で確かめる。

以下の設定、理論値、合否の基準は、実行の前に書いて固定した。

乱数: SeedSequence(20261231).spawn で実験ごとに独立な流れを作る。
合否の基準: ずれ |推定値-理論値| <= z*SE（z は両側確率 0.005/20 に対応、約3.66）と、
            分解能 SE <= 0.02*|理論値|（理論値が0の量は SE <= 0.005）の両方。
分解能の例外（これも実行の前にコードに書いた）: ラグ10は SE <= 0.02*max(理論値,0.5)、
            積分自己相関時間は SE <= 0.03*理論値、実験4は SE <= 0.005、実験5のオイラー法との差は SE <= 0.006。
失敗条件: 1つでも破れたら非0で終わる。

実験1（素朴なシミュレーション尤度）: dX=dW、Delta=1、x=0、y=1。分割数 M=2,5,10,50、各 K=400000。
  重み w=phi(y; xi_{M-1}, Delta/M) の E[w^2]/(E w)^2 の理論値 M/sqrt(2M-1)*exp((M-1)/(2M-1))、
  E w の理論値 phi(1; 0, 1)。
  対数の偏り: M=10、10本の平均の対数を 40000 回。平均 + 4*SE < log phi(1;0,1) なら合格。
実験2（橋の提案）: ドリフト0、M=10 の重みの最大と最小の差が 1e-10 未満。
  OU（theta=1、Delta=1、M=10、x=0、y=1）では理論値を置かず、橋の提案の重みの
  相対分散が、素朴な方法の相対分散より小さいことだけを基準にする。
実験3（データ拡張のギブス法）: n=20、Delta=1、真の s=1、a=2、b=1。M=2,5,10,20,50。
  細かい増分を実際に引く。200 本の鎖を事後分布から出発させて各 2000 回。
  ラグ1の自己相関の理論値 rho=n(M-1)/(nM+2a-2)、ラグ10は rho^10、
  積分自己相関時間の理論値 (1+rho)/(1-rho)（推定値は (1+r1)/(1-r1)）。
実験4（道を標準化した書き方）: 同じデータで s と Z を交互に引く。ラグ1の自己相関の理論値は0。
実験5（厳密シミュレーション）: Delta=1、x=0.5、各 N=200000 本の採用。
  alpha=tanh: l=0、R=1/2（受理の確率は一定 exp(-1/2)）。平均 x+tanh x、
  分散 1+(1-tanh^2 x)、受理率 exp(-1/2) を比べる。
  alpha=sin: l=-1/2、R=9/8。受理率の理論値は sqrt(2 pi) exp(A(x)+l)/c（c は数値積分、A=-cos）。
  終点の平均は、刻み 0.002 のオイラー・丸山法（400000本）との差を比べる。
  オイラーには離散化の偏りがあるので、基準は |差| <= z*SE+0.004 とする。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch05_chain.pdf"
FIG_IACT = HERE.parent / "figs" / "ch05_iact.pdf"
SEED = 20261231
Z = norm.ppf(1 - 0.005 / 20 / 2)
fails = []


def judge(name, est, th, se, scale=None, extra=0.0):
    res = se <= (0.02 * abs(th) if scale is None else scale)
    ok = abs(est - th) <= Z * se + extra and res
    print(f"{name:34s} theory={th: .5f} est={est: .5f} se={se:.5f} {'ok' if ok else 'NG'}")
    if not ok:
        fails.append(name)


def phi(y, m, v):
    return np.exp(-(y - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


streams = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(6)]
print("versions", sys.version.split()[0], np.__version__, "z =", round(Z, 3))

# ---- 実験1 ----
rng = streams[0]
p = phi(1.0, 0.0, 1.0)
for M in (2, 5, 10, 50):
    K = 400000
    w = phi(1.0, np.sqrt((M - 1) / M) * rng.standard_normal(K), 1 / M)
    m1, m2 = w.mean(), (w * w).mean()
    infl = (w * w - m2) / m1**2 - 2 * m2 * (w - m1) / m1**3
    th = M / np.sqrt(2 * M - 1) * np.exp((M - 1) / (2 * M - 1))
    judge(f"E1 M={M} second moment ratio", m2 / m1**2, th, infl.std(ddof=1) / np.sqrt(K))
    judge(f"E1 M={M} mean weight", m1, p, w.std(ddof=1) / np.sqrt(K))
ph = phi(1.0, np.sqrt(0.9) * rng.standard_normal((40000, 10)), 0.1).mean(axis=1)
lm, lse = np.log(ph).mean(), np.log(ph).std(ddof=1) / 200
print(f"E1 log bias: mean log phat={lm:.4f} se={lse:.4f} log p={np.log(p):.4f}")
if not lm + 4 * lse < np.log(p):
    fails.append("log bias")

# ---- 実験2 ----
rng = streams[1]


def bridge_weights(K, M, theta, x, y):
    d = 1.0 / M
    cur = np.full(K, x)
    logw = np.zeros(K)
    for j in range(M - 1):
        mean = cur + (y - cur) / (M - j)
        var = d * (M - j - 1) / (M - j)
        new = mean + np.sqrt(var) * rng.standard_normal(K)
        logw += np.log(phi(new, cur - theta * cur * d, d)) - np.log(phi(new, mean, var))
        cur = new
    return np.exp(logw + np.log(phi(y, cur - theta * cur * d, d)))


w0 = bridge_weights(100000, 10, 0.0, 0.0, 1.0)
print(f"E2 drift 0: max-min={w0.max() - w0.min():.2e}")
if not w0.max() - w0.min() < 1e-10:
    fails.append("E2 constant weight")
wb = bridge_weights(400000, 10, 1.0, 0.0, 1.0)
cur = np.zeros(400000)
for j in range(9):
    cur = cur * 0.9 + np.sqrt(0.1) * rng.standard_normal(cur.size)
wn = phi(1.0, cur * 0.9, 0.1)
rv = lambda w: w.var(ddof=1) / w.mean() ** 2
print(f"E2 OU: mean bridge={wb.mean():.5f} naive={wn.mean():.5f}  relvar bridge={rv(wb):.4f} naive={rv(wn):.4f}")
if not rv(wb) < rv(wn):
    fails.append("E2 relvar")

# ---- 実験3 ----
rng = streams[2]
n, Dl, a, b = 20, 1.0, 2.0, 1.0
Yobs = np.sqrt(Dl) * rng.standard_normal(n)
S = np.sum(Yobs**2) / Dl
B, a0 = b + S / 2, a + n / 2
pm = B / (a0 - 1)
print(f"E3 data: S={S:.4f} posterior mean={pm:.4f}")


def gibbs(M, chains, T, s0, gen):
    """細かい増分を実際に引くギブス法。戻り値は (T+1, chains)。"""
    d = Dl / M
    out = np.empty((T + 1, chains))
    out[0] = s = s0
    for t in range(T):
        e = gen.standard_normal((chains, n, M))
        e -= e.mean(axis=2, keepdims=True)
        eta = Yobs[None, :, None] / M + np.sqrt(s * d)[:, None, None] * e
        rate = b + np.sum(eta**2, axis=(1, 2)) / (2 * d)
        s = rate / gen.standard_gamma(a + n * M / 2, chains)
        out[t + 1] = s
    return out


def lagcorr(x, k):
    """鎖ごとの和の比と、鎖を単位にしたデルタ法の標準誤差。"""
    c = x - pm
    num = np.mean(c[:-k] * c[k:], axis=0)
    den = np.mean(c[:-k] ** 2, axis=0)
    r = num.mean() / den.mean()
    se = np.std(num - r * den, ddof=1) / np.sqrt(num.size) / den.mean()
    return r, se


iact = []  # (M, 推定値, SE)
for M in (2, 5, 10, 20, 50):
    x = gibbs(M, 200, 2000, B / rng.standard_gamma(a0, 200), rng)
    rho = n * (M - 1) / (n * M + 2 * a - 2)
    r1, se1 = lagcorr(x, 1)
    r10, se10 = lagcorr(x, 10)
    judge(f"E3 M={M} lag1", r1, rho, se1)
    judge(f"E3 M={M} lag10", r10, rho**10, se10, scale=0.02 * max(rho**10, 0.5))
    judge(f"E3 M={M} IACT", (1 + r1) / (1 - r1), (1 + rho) / (1 - rho), 2 * se1 / (1 - r1) ** 2,
          scale=0.03 * (1 + rho) / (1 - rho))
    iact.append((M, (1 + r1) / (1 - r1), 2 * se1 / (1 - r1) ** 2))

# ---- 実験4 ----
rng = streams[3]
M, chains, T = 50, 200, 500
s = B / rng.standard_gamma(a0, chains)
hist = np.empty((T + 1, chains))
hist[0] = s
for t in range(T):
    e = rng.standard_normal((chains, n, M)) * np.sqrt(Dl / M)
    Zb = np.cumsum(e, axis=2)
    Zb -= Zb[:, :, -1:] * (np.arange(1, M + 1) / M)
    path = Yobs[None, :, None] * (np.arange(1, M + 1) / M) + np.sqrt(s)[:, None, None] * Zb
    # s | Z, データ: Z の分布は s によらず、データの尤度だけが残る（道の終点は観測値）
    assert np.allclose(path[:, :, -1], Yobs)
    s = B / rng.standard_gamma(a0, chains)
    hist[t + 1] = s
r1, se1 = lagcorr(hist, 1)
judge("E4 M=50 lag1 (standardized path)", r1, 0.0, se1, scale=0.005)

# ---- 図: 分割数と積分自己相関時間（実験3、4の推定値を使い、乱数は使わない） ----
fig, ax = plt.subplots(figsize=(5.2, 3.2))
Ms = np.arange(2, 51)
rr = n * (Ms - 1) / (n * Ms + 2 * a - 2)
ax.plot(Ms, (1 + rr) / (1 - rr), color="#1F4E79", lw=1, label="theory (s, X)")
ax.errorbar(*np.array(iact).T, fmt="o", ms=4, color="#A12A2A", label="estimate (s, X)")
ax.errorbar([50], [(1 + r1) / (1 - r1)], yerr=[2 * se1 / (1 - r1) ** 2], fmt="s", ms=4,
            color="#2E7D32", label="estimate (s, Z)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
ax.set_xlabel("M", fontsize=9)
ax.set_ylabel(r"$\tau_{\mathrm{int}}$", fontsize=9)
ax.tick_params(labelsize=8)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG_IACT, metadata={"CreationDate": None})
plt.close(fig)

# ---- 図 ----
rng = streams[4]
fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.2), sharex=True, sharey=True)
for ax, M in zip(axes, (2, 10, 50)):
    tr = gibbs(M, 1, 400, np.array([3.0]), rng)[:, 0]
    ax.plot(tr, lw=0.8, color="#1F4E79")
    ax.axhline(pm, color="#A12A2A", lw=0.8, ls="--")
    ax.set_ylabel(r"$s=\sigma^2$", fontsize=9)
    ax.text(0.99, 0.9, f"M = {M}", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.tick_params(labelsize=8)
axes[-1].set_xlabel("iteration", fontsize=9)
fig.tight_layout()
fig.savefig(FIG, metadata={"CreationDate": None})

# ---- 実験5 ----
rng = streams[5]
D, x0, N = 1.0, 0.5, 200000


def ea1(A, g, l, R):
    grid = np.linspace(x0 - 10, x0 + 10, 400001)
    h = np.exp(A(grid) - (grid - x0) ** 2 / (2 * D))
    cdf = np.concatenate([[0], np.cumsum((h[1:] + h[:-1]) / 2)])
    cdf /= cdf[-1]
    got, tried, ok_total = [], 0, 0
    while ok_total < N:
        m = 200000
        U = np.interp(rng.random(m), cdf, grid)
        K = rng.poisson(R * D, m)
        kmax = int(K.max())
        col = np.arange(kmax)[None, :]
        tau = np.where(col < K[:, None], rng.random((m, kmax)) * D, D)
        tau.sort(axis=1)
        v = rng.random((m, kmax)) * R
        ok = np.ones(m, bool)
        t_prev, cur = np.zeros(m), np.full(m, x0)
        for k in range(kmax):
            act = k < K
            t = tau[act, k]
            tp, c, u = t_prev[act], cur[act], U[act]
            mean = c + (t - tp) / (D - tp) * (u - c)
            var = (t - tp) * (D - t) / (D - tp)
            val = mean + np.sqrt(var) * rng.standard_normal(t.size)
            phv = g(val) / 2 - l
            assert phv.min() > -1e-12 and phv.max() < R + 1e-12
            ok[act] &= v[act, k] > phv
            t_prev[act], cur[act] = t, val
        got.append(U[ok])
        tried += m
        ok_total += ok.sum()
    out = np.concatenate(got)
    return out, ok_total / tried, tried


out, acc, tried = ea1(lambda u: np.log(np.cosh(u)), lambda u: np.ones_like(u), 0.0, 0.5)
tn = out.size
th_m = x0 + D * np.tanh(x0)
th_v = D + D**2 * (1 - np.tanh(x0) ** 2)
judge("E5 tanh mean", out.mean(), th_m, out.std(ddof=1) / np.sqrt(tn))
m4 = np.mean((out - out.mean()) ** 4)
judge("E5 tanh variance", out.var(ddof=1), th_v, np.sqrt((m4 - out.var() ** 2) / tn))
judge("E5 tanh acceptance", acc, np.exp(-0.5), np.sqrt(acc * (1 - acc) / tried))

A = lambda u: -np.cos(u)
out, acc, tried = ea1(A, lambda u: np.sin(u) ** 2 + np.cos(u), -0.5, 9 / 8)
c = quad(lambda u: np.exp(-np.cos(u) - (u - x0) ** 2 / (2 * D)), x0 - 12, x0 + 12)[0]
eps = np.sqrt(2 * np.pi * D) * np.exp(A(x0) - 0.5 * D) / c
judge("E5 sin acceptance", acc, eps, np.sqrt(acc * (1 - acc) / tried))
h, steps, ne = 0.002, 500, 400000
y = np.full(ne, x0)
for _ in range(steps):
    y += np.sin(y) * h + np.sqrt(h) * rng.standard_normal(ne)
se = np.hypot(out.std(ddof=1) / np.sqrt(out.size), y.std(ddof=1) / np.sqrt(ne))
judge("E5 sin mean (EA1 - Euler)", out.mean() - y.mean(), 0.0, se, scale=0.006, extra=0.004)
print(f"E5 sin: EA1 mean={out.mean():.4f} Euler mean={y.mean():.4f} N={out.size} acceptance={acc:.4f} lower bound={np.exp(-9/8):.4f}")

print("FAILED:" if fails else "all passed", fails if fails else "")
sys.exit(1 if fails else 0)
