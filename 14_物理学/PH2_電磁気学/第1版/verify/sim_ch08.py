"""PH2 第8章の数値実験 F5。過渡応答、周波数応答、RC 回路の雑音。図 figs/ch08_num.pdf も作る。

単位: L = C = 1（omega0 = 1）。雑音は RC = 1、k_B T / C = 1。

理論値:
  (i)   R=0.2 の直列回路に段差 V=1: q(t) = 1 - e^{-t/10}(cos wd t + (0.1/wd) sin wd t), wd = sqrt(0.99)。
  (ii)  H(jw) = j w R / (1 - w^2 + j w R)（出力は抵抗の電圧）。
  (iii) dV = -V dt + sqrt(2) dW のオイラー・丸山法（刻み h, 0<h<2）の定常分散は 1/(1-h/2)。
        厳密な更新 V <- e^{-h} V + sqrt(1-e^{-2h}) Z の定常分散は 1。

実行の前に決めた合格の基準（結果を見てから変えない）:
  (i)   RK4、t in [0,40]、刻み 0.1 と 0.05。最大誤差の比の log2 が [3.8, 4.2]。
  (ii)  w = 0.5, 0.9, 1.0, 1.1, 2.0 を RK4（刻み 1周期/400）で t=200 まで解き、
        最後の 10 周期から求めた複素振幅が H と相対誤差 1e-4 以内。
  (iii) 条件 h=0.1（オイラー）、h=0.5（オイラー）、h=0.5（厳密更新）、シード3個、各 40000 本、t=20 の標本分散
        （平均0は既知として V^2 の平均）。9個すべて |推定-理論| <= z SE（z は両側 0.005/9）かつ SE <= 0.02 理論値。
  失敗条件: h=2.2 のオイラー法は 60 ステップで分散が 1e4 を超える。
失敗したら非0で終わる。シードは SeedSequence(20261227).spawn(3)。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

SEED = 20261227
R = 0.2
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def rk4(f, y0, t_end, h):
    n = int(round(t_end / h))
    t = h * np.arange(n + 1)
    y = np.empty((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        a = f(t[i], y[i])
        b = f(t[i] + h / 2, y[i] + h / 2 * a)
        c = f(t[i] + h / 2, y[i] + h / 2 * b)
        d = f(t[i] + h, y[i] + h * c)
        y[i + 1] = y[i] + h / 6 * (a + 2 * b + 2 * c + d)
    return t, y


def exact_step(t):
    wd = np.sqrt(1 - (R / 2) ** 2)
    return 1 - np.exp(-R * t / 2) * (np.cos(wd * t) + R / 2 / wd * np.sin(wd * t))


def circuit(v):
    return lambda t, y: np.array([y[1], v(t) - R * y[1] - y[0]])


# (i) 過渡応答
errs = []
for h in (0.1, 0.05):
    t, y = rk4(circuit(lambda t: 1.0), [0.0, 0.0], 40.0, h)
    errs.append(np.max(np.abs(y[:, 0] - exact_step(t))))
order = np.log2(errs[0] / errs[1])
check(3.8 <= order <= 4.2, f"step response order {order:.3f}, errors {errs}")

# (ii) 周波数応答
w_list = np.array([0.5, 0.9, 1.0, 1.1, 2.0])
measured = []
for w in w_list:
    P = 2 * np.pi / w
    h = P / 400
    n_per = int(np.ceil(200 / P))
    t, y = rk4(circuit(lambda t: np.cos(w * t)), [0.0, 0.0], n_per * P, h)
    tail = slice(len(t) - 4000, len(t))
    amp = 2 * np.mean(R * y[tail, 1] * np.exp(-1j * w * t[tail]))
    H = 1j * w * R / (1 - w**2 + 1j * w * R)
    rel = abs(amp - H) / abs(H)
    measured.append(amp)
    print(f"table w={w}: |H| {abs(H):.6f} est {abs(amp):.6f}; phase(deg) {np.degrees(np.angle(H)):.3f} est {np.degrees(np.angle(amp)):.3f}")
    check(rel <= 1e-4, f"frequency response w={w}: rel err {rel:.2e}")

# (iii) 雑音
z = norm.ppf(1 - 0.005 / 9 / 2)
M = 40000
for k, ss in enumerate(np.random.SeedSequence(SEED).spawn(3)):
    subs = ss.spawn(3)
    for (h, kind), sub in zip([(0.1, "euler"), (0.5, "euler"), (0.5, "exact")], subs):
        rng = np.random.default_rng(sub)
        V = np.zeros(M)
        a, b = (1 - h, np.sqrt(2 * h)) if kind == "euler" else (np.exp(-h), np.sqrt(1 - np.exp(-2 * h)))
        for _ in range(int(round(20 / h))):
            V = a * V + b * rng.standard_normal(M)
        theory = 1 / (1 - h / 2) if kind == "euler" else 1.0
        est = np.mean(V**2)
        se = np.std(V**2, ddof=1) / np.sqrt(M)
        check(abs(est - theory) <= z * se and se <= 0.02 * theory,
              f"noise seed{k} h={h} {kind}: {est:.4f} theory {theory:.4f} SE {se:.4f} dev {(est-theory)/se:+.2f}SE")

rng = np.random.default_rng(SEED)
V = np.zeros(1000)
for _ in range(60):
    V = (1 - 2.2) * V + np.sqrt(4.4) * rng.standard_normal(1000)
check(np.mean(V**2) > 1e4, f"failure case h=2.2: variance {np.mean(V**2):.3e}")

# 図（左上：段差の応答、右上：低域通過の利得、下：帯域通過のボード線図）
fig, axs = plt.subplots(2, 2, figsize=(9, 5.6))
ax = axs.ravel()
t, y = rk4(circuit(lambda t: 1.0), [0.0, 0.0], 40.0, 0.5)
tt = np.linspace(0, 40, 600)
ax[0].plot(tt, exact_step(tt), lw=1)
ax[0].plot(t, y[:, 0], ".", ms=3)
ax[0].set_xlabel(r"$\omega_0 t$")
ax[0].set_ylabel(r"$q/(CV_0)$")
wl = np.logspace(-2, 2, 400)
ax[1].semilogx(wl, 20 * np.log10(np.abs(1 / (1 + 1j * wl))), lw=1)
ax[1].axvline(1, color="gray", lw=0.6)
ax[1].set_xlabel(r"$\omega RC$")
ax[1].set_ylabel("low-pass gain (dB)")
ww = np.logspace(-1, 1, 800)
Hw = 1j * ww * R / (1 - ww**2 + 1j * ww * R)
meas = np.array(measured)
ax[2].semilogx(ww, 20 * np.log10(np.abs(Hw)), lw=1)
ax[2].semilogx(w_list, 20 * np.log10(np.abs(meas)), "o", ms=4)
ax[2].set_xlabel(r"$\omega/\omega_0$")
ax[2].set_ylabel("band-pass gain (dB)")
ax[3].semilogx(ww, np.degrees(np.angle(Hw)), lw=1)
ax[3].semilogx(w_list, np.degrees(np.angle(meas)), "o", ms=4)
ax[3].set_yticks([-90, -45, 0, 45, 90])
ax[3].set_xlabel(r"$\omega/\omega_0$")
ax[3].set_ylabel("band-pass phase (deg)")
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_num.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("figure", out.name)

if fails:
    sys.exit(1)
print("all passed")
