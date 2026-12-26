"""第7章の実験E8。ブートストラップ粒子フィルタの尤度推定量と、カルマンフィルタの厳密値を比べる。

設定（実行前に固定する）
  潜在過程 dX = -theta X dt + sigma dW（定常な初期値）、J_t は区間 [(t-1)D, tD] の積分。
  観測 Y_t = J_t / D + eps_t、eps_t ~ N(0, omega^2)。
  theta=0.8, sigma=1.1, D=0.3, omega=0.5, 系列長 n=25, 粒子数 N = 100, 400, 1600、
  反復数 R = 4000, 2000, 1000、シード 20261226（SeedSequence.spawn で流れを分ける）。
  系列は1本だけ作って固定し、粒子フィルタの乱数だけを反復する。
  潜在過程は厳密な遷移分布で進める（オイラー法は使わない）。
理論値
  L はカルマンフィルタ（meidai:06-kalman、thm:07-kalman）の厳密な尤度。thm:07-pf より E[L_N/L]=1。
  kei:07-log より E[log L_N - log L] < 0。対数尤度の分散は N にほぼ反比例すると予想する。
合否の基準（結果を見る前に固定する）
  C1 どの N でも |mean(L_N/L) - 1| <= 4 SE、かつ SE <= 0.02。
  C2 N=100, 400 で mean(log L_N - log L) + 2.81 SE < 0。
  C3 3 <= Var_400 / Var_1600 <= 5。
  C4 N=1600 の1回の実行で、フィルタ平均（X）とカルマンのフィルタ平均の差の二乗平均平方根が 0.05 以下。
失敗条件：C1 が破れたら、実装か定理を疑って止まる。
仮定を外した範囲（合否を付けず記録する）：omega=0.2, 0.05 で N=100, R=1000。
図を描くときの補助の実行には、別の流れを使う。
"""
import math
import sys
from pathlib import Path

import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch07_pf.pdf"

TH, SG, D, OM, n = 0.8, 1.1, 0.3, 0.5, 25
SEED = 20261226
phi = math.exp(-TH * D)
h = (1 - phi) / TH
v0 = SG ** 2 / (2 * TH)
Q = np.array([
    [SG ** 2 * (1 - phi ** 2) / (2 * TH), SG ** 2 * (1 - phi) ** 2 / (2 * TH ** 2)],
    [SG ** 2 * (1 - phi) ** 2 / (2 * TH ** 2),
     SG ** 2 / TH ** 2 * (D - 2 * (1 - phi) / TH + (1 - phi ** 2) / (2 * TH))]])
chol = np.linalg.cholesky(Q)

streams = np.random.SeedSequence(SEED).spawn(8)
rng_data = np.random.default_rng(streams[0])


def make_data(om):
    x = math.sqrt(v0) * rng_data.standard_normal()
    ys = []
    for _ in range(n):
        eta, zeta = chol @ rng_data.standard_normal(2)
        J = h * x + zeta
        x = phi * x + eta
        ys.append(J / D + om * rng_data.standard_normal())
    return np.array(ys)


def kalman(ys, om):
    m, P, ll, ms = 0.0, v0, 0.0, []
    for z in ys:
        S = (h * h * P + Q[1, 1]) / D ** 2 + om ** 2
        K = (phi * h * P + Q[0, 1]) / (D * S)
        e = z - h * m / D
        ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
        m, P = phi * m + K * e, phi ** 2 * P + Q[0, 0] - K * K * S
        ms.append(m)
    return ll, np.array(ms)


def pf(ys, om, N, R, rng, chunk=500, keep=False):
    """log L_N を R 回。keep=True なら R=1 でフィルタ平均も返す。"""
    out, means = [], []
    done = 0
    while done < R:
        r = min(chunk, R - done)
        x = math.sqrt(v0) * rng.standard_normal((r, N))
        ll = np.zeros(r)
        rows = np.arange(r)[:, None]
        for z in ys:
            u1, u2 = rng.standard_normal((2, r, N))
            eta = chol[0, 0] * u1
            zeta = chol[1, 0] * u1 + chol[1, 1] * u2
            J = h * x + zeta
            x = phi * x + eta
            logw = -0.5 * ((z - J / D) / om) ** 2 - math.log(om * math.sqrt(2 * math.pi))
            mx = logw.max(axis=1, keepdims=True)
            w = np.exp(logw - mx)
            ll += mx[:, 0] + np.log(w.mean(axis=1))
            cw = np.cumsum(w, axis=1)
            cw /= cw[:, -1:]
            if keep:
                means.append(float((w * x).sum() / w.sum()))
            # 多項リサンプリング（行ごとに独立）
            flat = (cw + rows).ravel()
            idx = np.searchsorted(flat, (rng.random((r, N)) + rows).ravel(), side="right")
            idx = idx.reshape(r, N) - rows * N
            x = x[rows, np.minimum(idx, N - 1)]
        out.append(ll)
        done += r
    res = np.concatenate(out)
    return (res, np.array(means)) if keep else res


ys = make_data(OM)
ll_true, kf_means = kalman(ys, OM)
print(f"data: log L = {ll_true:.6f}")

fail = []
var_log, ratios, table = {}, {}, []
for i, (N, R) in enumerate([(100, 4000), (400, 2000), (1600, 1000)]):
    z = pf(ys, OM, N, R, np.random.default_rng(streams[1 + i]), chunk=max(100, 200000 // N)) - ll_true
    rat = np.exp(z)
    ratios[N] = rat
    m, se = rat.mean(), rat.std(ddof=1) / math.sqrt(R)
    ml, sel = z.mean(), z.std(ddof=1) / math.sqrt(R)
    var_log[N] = z.var(ddof=1)
    var_se = math.sqrt((((z - ml) ** 4).mean() - var_log[N] ** 2) / R)
    print(f"N={N} R={R}: mean ratio {m:.4f} (SE {se:.4f}); mean log diff {ml:.4f} (SE {sel:.4f}); "
          f"Var log {var_log[N]:.4f} (SE {var_se:.4f}); N*Var/n {N*var_log[N]/n:.2f}")
    if abs(m - 1) > 4 * se or se > 0.02:
        fail.append(f"C1 N={N}")
    if N <= 400 and ml + 2.81 * sel >= 0:
        fail.append(f"C2 N={N}")
q = var_log[400] / var_log[1600]
print(f"Var400/Var1600 = {q:.3f}")
if not 3 <= q <= 5:
    fail.append("C3")
_, pf_means = pf(ys, OM, 1600, 1, np.random.default_rng(streams[4]), keep=True)
rmse = math.sqrt(((pf_means - kf_means) ** 2).mean())
print(f"C4 rmse of filter mean = {rmse:.4f}")
if rmse > 0.05:
    fail.append("C4")

# 仮定を外した範囲：雑音を小さくする（系列は雑音の大きさごとに作り直す）
for j, om in enumerate((0.2, 0.05)):
    ys2 = make_data(om)
    lt, _ = kalman(ys2, om)
    z = pf(ys2, om, 100, 1000, np.random.default_rng(streams[5 + j]), chunk=500) - lt
    rat = np.exp(z)
    print(f"omega={om}: Var log {z.var(ddof=1):.2f}; mean log diff {z.mean():.2f}; "
          f"mean ratio {rat.mean():.3f}; median ratio {np.median(rat):.3f}; max ratio {rat.max():.1f}")

# 図
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2))
t = D * np.arange(1, n + 1)
ax[0].plot(t, ys, "o", ms=3.5, color="0.55", label="observation $Y_t$")
ax[0].plot(t, kf_means, "-", color="#1F4E79", label="Kalman filter mean")
_, m100 = pf(ys, OM, 100, 1, np.random.default_rng(streams[7]), keep=True)
ax[0].plot(t, m100, "x", color="#A12A2A", ms=5, label="particle filter, N=100")
ax[0].set_xlabel("time")
ax[0].legend(fontsize=8, frameon=False)
bins = np.linspace(0, 3, 46)
ax[1].hist(ratios[100], bins=bins, density=True, color="0.7", label="N=100")
ax[1].hist(ratios[1600], bins=bins, density=True, histtype="step", color="#1F4E79", lw=1.4, label="N=1600")
ax[1].axvline(1.0, color="#A12A2A", lw=1)
ax[1].set_xlabel(r"$\hat L_N / L$")
ax[1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG)
print("outside bins (ratio>3):", {N: int((r > 3).sum()) for N, r in ratios.items()})
if fail:
    print("FAILED:", fail)
    sys.exit(1)
print("E8 passed")
