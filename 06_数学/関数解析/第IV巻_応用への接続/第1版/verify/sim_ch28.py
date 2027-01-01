"""第28章の数値実験。合否の基準は実行の前に下に書いて固定した（結果を見て変えない）。

実験1（積分作用素の逆問題、チホノフ正則化と不一致原理）
  核 k(s,t)=exp(-(s-t)^2/(2w^2))/(sqrt(2 pi) w)、w=0.03、区間[0,1]。
  データは中点則 2000 分割で作り、逆解析は中点則 100 分割（逆問題の「作弊」を避ける）。
  雑音は離散 L2 ノルムがちょうど delta のガウス雑音、delta=1e-2,1e-3,1e-4、各20回。
  シード 20261226（SeedSequence.spawn）。eta=離散化の食い違い ||y_fine - B x_c||、
  delta_tot=delta+eta、tau=1.1、不一致原理 ||B x - y|| = tau*delta_tot。
  合格基準:
    C1 全試行で ||x_a^d - x_c|| <= delta_tot/(2 sqrt(a)) + ||x_a - x_c||（誤差 1e-10 まで）
    C2 全試行で ||x_a^d|| <= ||x_c||（定理の不等式、誤差 1e-10 まで）
    C3 delta を下げるごとに誤差の平均が下がり、差が 3*SE（差の標準誤差）を超える
  正則化なしの解と、データも粗い格子で作る場合（同じ離散化）は、値を報告するだけで合否はつけない。
実験2（カーネルリッジ回帰とガウス過程回帰の事後平均の一致）
  核 exp(-|s-t|/0.3)、データ8点、予測5点、雑音の分散 s^2=0.01、シード 7281。
  C4 RKHSノルムの最小化を座標で直接解いた値と事後平均の式の差が 1e-8 以下
  C5 N=400000 の同時標本で、残差 f(x*)-m(Y) と 1, Y_i の積の平均が0（45個、
     両側 0.005/45 の棄却点 z=3.86 以内。実行前に書いた 4.08 は計算違いで、
     コードは初めから規則どおりに計算した値を使っている）、残差の分散が公式の値と z SE 以内
  対照: rho=2 s^2 を使った式は C5 の直交性で外れるはず（外れなければ検定に力がない）。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


# ---------------- 実験1 ----------------
W = 0.03
N_F, N = 2000, 100
TAU = 1.1


def kern(s, t):
    return np.exp(-(s[:, None] - t[None, :]) ** 2 / (2 * W * W)) / (np.sqrt(2 * np.pi) * W)


def xtrue(t):
    return np.exp(-(t - 0.3) ** 2 / (2 * 0.08 ** 2)) + 0.5 * ((t > 0.6) & (t < 0.8))


s = (np.arange(N) + 0.5) / N
tf = (np.arange(N_F) + 0.5) / N_F
B = kern(s, s) / N                     # m=n なので重みつきノルムでも同じ行列
xc = xtrue(s) / np.sqrt(N)             # ユークリッドノルム = 離散 L2 ノルム
y_fine = kern(s, tf) @ xtrue(tf) / N_F / np.sqrt(N)
y_c = B @ xc
eta = np.linalg.norm(y_fine - y_c)
U, sig, Vt = np.linalg.svd(B)
print(f"eta={eta:.3e} sigma_max={sig[0]:.3f} sigma_min={sig[-1]:.3e} ||x||={np.linalg.norm(xc):.4f}")


def tik(y, a):
    return Vt.T @ (sig / (sig ** 2 + a) * (U.T @ y))


def resid(y, a):
    return np.linalg.norm(a / (sig ** 2 + a) * (U.T @ y))


def discrepancy(y, target):
    lo, hi = -30.0, 5.0                # log10 alpha
    assert resid(y, 10 ** lo) < target < resid(y, 10 ** hi)
    for _ in range(100):
        mid = (lo + hi) / 2
        if resid(y, 10 ** mid) < target:
            lo = mid
        else:
            hi = mid
    return 10 ** ((lo + hi) / 2)


deltas = [1e-2, 1e-3, 1e-4]
streams = np.random.SeedSequence(20261226).spawn(len(deltas))
means, ses, table = [], [], []
viol1 = viol2 = 0
for d, ss in zip(deltas, streams):
    rng = np.random.default_rng(ss)
    errs, als, naive, crime = [], [], [], []
    for _ in range(20):
        e = rng.standard_normal(N)
        e *= d / np.linalg.norm(e)
        y = y_fine + e
        dt = d + eta
        a = discrepancy(y, TAU * dt)
        x = tik(y, a)
        err = np.linalg.norm(x - xc)
        bound = dt / (2 * np.sqrt(a)) + np.linalg.norm(tik(y_c, a) - xc)
        viol1 += err > bound + 1e-10
        viol2 += np.linalg.norm(x) > np.linalg.norm(xc) + 1e-10
        errs.append(err)
        als.append(a)
        naive.append(np.linalg.norm(Vt.T @ ((U.T @ y) / sig) - xc))
        y2 = y_c + e
        a2 = discrepancy(y2, TAU * d)
        crime.append(np.linalg.norm(tik(y2, a2) - xc))
    errs = np.array(errs)
    means.append(errs.mean())
    ses.append(errs.std(ddof=1) / np.sqrt(len(errs)))
    table.append((d, np.median(als), errs.mean(), ses[-1], np.median(naive), np.mean(crime)))
for r in table:
    print("delta=%.0e alpha_med=%.2e err=%.4f se=%.4f naive_med=%.2e same_grid=%.4f" % r)
check("C1 bound", viol1 == 0)
check("C2 norm", viol2 == 0)
check("C3 monotone", all(means[i] - means[i + 1] > 3 * np.hypot(ses[i], ses[i + 1])
                         for i in range(len(deltas) - 1)))

# 図：誤差と alpha、復元（delta=1e-3 の1回）
rng = np.random.default_rng(np.random.SeedSequence(20261226).spawn(4)[3])
e = rng.standard_normal(N)
e *= 1e-3 / np.linalg.norm(e)
y = y_fine + e
als = np.logspace(-12, 0, 200)
tot = [np.linalg.norm(tik(y, a) - xc) for a in als]
bias = [np.linalg.norm(tik(y_c, a) - xc) for a in als]
a_d = discrepancy(y, TAU * (1e-3 + eta))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].loglog(als, tot, label="total error")
ax[0].loglog(als, bias, "--", label="bias")
ax[0].loglog(als, (1e-3 + eta) / (2 * np.sqrt(als)), ":", label=r"$\delta_{tot}/(2\sqrt{\alpha})$")
ax[0].axvline(a_d, color="gray", lw=0.8)
ax[0].set_ylim(1e-2, 10)
ax[0].set_xlabel(r"$\alpha$")
ax[0].legend(fontsize=8)
ax[1].plot(s, xtrue(s), "k", lw=1, label="true")
ax[1].plot(s, tik(y, a_d) * np.sqrt(N), label="discrepancy")
ax[1].plot(s, tik(y, 1e-9) * np.sqrt(N), lw=0.6, label=r"$\alpha=10^{-9}$")
ax[1].set_ylim(-1, 2)
ax[1].set_xlabel("$t$")
ax[1].legend(fontsize=8)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch28_tikhonov.pdf"
fig.savefig(out)
print(f"figure delta=1e-3 alpha_disc={a_d:.2e} err={np.linalg.norm(tik(y, a_d) - xc):.4f} "
      f"err_1e-9={np.linalg.norm(tik(y, 1e-9) - xc):.3f}")

# ---------------- 実験2 ----------------
rng = np.random.default_rng(7281)
xd = np.array([0.05, 0.15, 0.3, 0.42, 0.55, 0.68, 0.8, 0.95])
xs = np.array([0.0, 0.22, 0.5, 0.75, 1.0])
pts = np.concatenate([xd, xs])
K = np.exp(-np.abs(pts[:, None] - pts[None, :]) / 0.3)
s2 = 0.01
n = len(xd)
L = np.linalg.cholesky(K)
joint = rng.standard_normal((400000, len(pts))) @ L.T
Y = joint[:, :n] + np.sqrt(s2) * rng.standard_normal((400000, n))
F = joint[:, n:]
y_obs = Y[0]


def post_weights(rho):
    return K[n:, :n] @ np.linalg.inv(K[:n, :n] + rho * np.eye(n))


# RKHS の座標 z = L c（||f||^2 = ||c||^2）で ||y - S f||^2 + rho ||c||^2 を最小化
M = np.vstack([L[:n, :], np.sqrt(s2) * np.eye(len(pts))])
c = np.linalg.lstsq(M, np.concatenate([y_obs, np.zeros(len(pts))]), rcond=None)[0]
krr = (L @ c)[n:]
gp = post_weights(s2) @ y_obs
check("C4 KRR=posterior mean", np.max(np.abs(krr - gp)) < 1e-8)

z = norm.ppf(1 - 0.005 / 45 / 2)


def tstats(rho):
    R = F - Y @ post_weights(rho).T
    D = np.column_stack([np.ones(len(Y)), Y])
    out = []
    for j in range(R.shape[1]):
        P = R[:, j:j + 1] * D
        out.extend(P.mean(0) / (P.std(0, ddof=1) / np.sqrt(len(Y))))
    return np.array(out), R


t, R = tstats(s2)
v = np.diag(K[n:, n:] - post_weights(s2) @ K[:n, n:])
vh = R.var(0, ddof=1)
sev = vh * np.sqrt(2 / (len(Y) - 1))
print(f"z={z:.2f} max|t|={np.abs(t).max():.2f} max var t={np.max(np.abs(vh - v) / sev):.2f} "
      f"max se/var={np.max(sev / v):.4f}")
check("C5 orthogonality", np.abs(t).max() <= z)
check("C5 variance", np.all(np.abs(vh - v) <= z * sev) and np.all(sev <= 0.02 * v))
t2, _ = tstats(2 * s2)
print(f"control rho=2s^2 max|t|={np.abs(t2).max():.1f}")
check("control rejected", np.abs(t2).max() > z)

if fails:
    print("FAILED:", fails)
    sys.exit(1)
print("all passed")
