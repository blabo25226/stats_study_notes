"""MB1 第3章の数値実験と図。乱数は使わない（決定論の式の数値解）ので、シードはない。

合否の基準（実行の前に書いて固定する）
  S1 ロトカ・ヴォルテラ系を陽的オイラー法で解く(h=0.02,0.01, T=100)。
     どの1歩でも H が減らない（差 >= -1e-12）こと。減る歩があれば不合格。
  S2 4次のルンゲ・クッタ法(h=0.01, T=100)で max|H-H0|/|H0| < 1e-6。
  S3 時刻 T=20 の状態の誤差（参照解は RK4 h=0.0005）の次数 log2(e(h)/e(h/2))。
     RK4 は h=0.08,0.04,0.02 で [3.7,4.3]、オイラー法は h=0.004,0.002,0.001 で [0.8,1.2]。
  S4 小さい振幅(x0=x*+0.01)の周期と 2π/√(αγ) の相対差 < 1e-3。
  S5 1周期の時間平均と平衡点の値の相対差 < 1e-4。
  S6 ローゼンツワイグ・マッカーサー型(b=2,d=1, κ=3.02)の周期軌道の半幅 (xmax-xmin)/2 と
     漸近式 sqrt(2 x* μ)=0.2 の相対差 < 0.1。
  S7 メイ・レナード系(a=1.6,b=0.6)で、切り替わりの間の滞在時間が単調に増え、
     最後の3つの比がどれも (a-1)/(1-b)=1.5 の 5% 以内。
"""
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"
results = {}


def rk4(f, z, h):
    k1 = f(z)
    k2 = f(z + 0.5 * h * k1)
    k3 = f(z + 0.5 * h * k2)
    k4 = f(z + h * k3)
    return z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def euler(f, z, h):
    return z + h * f(z)


def run(f, z0, h, T, step=rk4):
    n = int(round(T / h))
    out = np.empty((n + 1, len(z0)))
    out[0] = z0
    z = np.array(z0, float)
    for k in range(n):
        z = step(f, z, h)
        out[k + 1] = z
    return out


AL, BE, GA, DE = 1.0, 0.5, 0.5, 0.25
XS, YS = GA / DE, AL / BE


def lv(z, eps=0.0):
    x, y = z
    return np.array([x * (AL - eps * x - BE * y), y * (-GA + DE * x)])


def H(z):
    x, y = z[..., 0], z[..., 1]
    return DE * x - GA * np.log(x) + BE * y - AL * np.log(y)


z0 = [4.0, 2.0]
# S1
s1 = []
for h in (0.02, 0.01):
    tr = run(lv, z0, h, 100, euler)
    d = np.diff(H(tr))
    s1.append((h, d.min(), H(tr)[-1] - H(tr)[0]))
results["S1"] = all(m >= -1e-12 for _, m, _ in s1)
print("S1 Euler (h, min dH, total dH):", [(h, f"{m:.3e}", f"{t:.4f}") for h, m, t in s1])

# S2
tr = run(lv, z0, 0.01, 100)
drift = np.max(np.abs(H(tr) - H(tr[0]))) / abs(H(tr[0]))
results["S2"] = drift < 1e-6
print(f"S2 RK4 max rel drift {drift:.3e}; H0={H(tr[0]):.6f}")

# S3
ref = run(lv, z0, 0.0005, 20)[-1]


def orders(step, hs):
    e = [np.linalg.norm(run(lv, z0, h, 20, step)[-1] - ref) for h in hs]
    return e, [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


e4, p4 = orders(rk4, (0.08, 0.04, 0.02))
e1, p1 = orders(euler, (0.004, 0.002, 0.001))
results["S3"] = all(3.7 <= p <= 4.3 for p in p4) and all(0.8 <= p <= 1.2 for p in p1)
print("S3 RK4 errors", [f"{v:.3e}" for v in e4], "orders", [f"{p:.3f}" for p in p4])
print("S3 Euler errors", [f"{v:.3e}" for v in e1], "orders", [f"{p:.3f}" for p in p1])


# S4, S5: 周期は y=y* を x>x* の側で下から横切る時刻の差
def period_and_mean(x0, h=0.002):
    z = np.array([x0, YS])
    t = 0.0
    acc = np.zeros(2)
    while True:
        zn = rk4(lv, z, h)
        t += h
        if t > 1 and z[1] < YS <= zn[1] and zn[0] > XS:
            s = (YS - z[1]) / (zn[1] - z[1])
            zc = z + s * (zn - z)
            acc += s * h * 0.5 * (z + zc)
            T = t - h + s * h
            return T, acc / T
        acc += h * 0.5 * (z + zn)
        z = zn


T_small, _ = period_and_mean(XS + 0.01)
T_lin = 2 * math.pi / math.sqrt(AL * GA)
results["S4"] = abs(T_small - T_lin) / T_lin < 1e-3
print(f"S4 T_small={T_small:.5f} 2pi/sqrt={T_lin:.5f}")
per = []
s5 = True
for x0 in (3.0, 4.0, 8.0, 16.0):
    T, m = period_and_mean(x0)
    per.append((x0, T, m))
    s5 &= abs(m[0] - XS) / XS < 1e-4 and abs(m[1] - YS) / YS < 1e-4
results["S5"] = bool(s5)
print("S5 (x0, T, mean):", [(x, f"{T:.3f}", np.round(m, 5).tolist()) for x, T, m in per])

# 図1: 閉じた軌道と、密度の効果を足した渦
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
for x0 in (3.0, 4.0, 6.0):
    T = period_and_mean(x0, 0.005)[0]
    tr = run(lv, [x0, YS], 0.005, T * 1.002)
    ax[0].plot(tr[:, 0], tr[:, 1], lw=1)
ax[0].plot(XS, YS, "k.")
ax[0].set_title("(a) ロトカ・ヴォルテラ系")
tr = run(lambda z: lv(z, 0.05), [6.0, YS], 0.01, 90)
xs2, ys2 = XS, (AL - 0.05 * XS) / BE
ax[1].plot(tr[:, 0], tr[:, 1], lw=1)
ax[1].plot(xs2, ys2, "k.")
ax[1].set_title("(b) 密度の効果 ε=0.05 を足す")
for a in ax:
    a.set_xlabel("食われる側 $x$（個体数の目盛り）")
    a.set_xlim(0, 7)
    a.set_ylim(0, 5)
ax[0].set_ylabel("食う側 $y$")
fig.tight_layout()
fig.savefig(FIG / "ch03_intro.pdf")
plt.close(fig)

# S6 と富栄養化
B, D = 2.0, 1.0
XR = D / (B - D)


def rm_log(w, kap):
    x, y = np.exp(w)
    return np.array([1 - x / kap - y / (1 + x), B * x / (1 + x) - D])


def rm_cycle(kap, T_trans, T_obs, h):
    f = lambda w: rm_log(w, kap)
    ys = (1 - XR / kap) * (1 + XR)
    w = np.log([XR + 0.3, ys])
    for _ in range(int(T_trans / h)):
        w = rk4(f, w, h)
    tr = run(f, w, h, T_obs)
    return np.exp(tr)


c = rm_cycle(3.02, 3000, 40, 0.02)
half = (c[:, 0].max() - c[:, 0].min()) / 2
pred = math.sqrt(2 * XR * 0.02)
results["S6"] = abs(half - pred) / pred < 0.1
print(f"S6 half width {half:.5f} pred {pred:.5f} x range {c[:,0].min():.4f} {c[:,0].max():.4f}")
rich = []
for kap in (4.0, 6.0, 10.0):
    c1 = rm_cycle(kap, 600, 100, 0.01)
    c2 = rm_cycle(kap, 600, 100, 0.005)
    rich.append((kap, c1[:, 0].min(), c2[:, 0].min(), c1[:, 1].min(), c1[:, 0].max()))
print("RM (kappa, minx h, minx h/2, miny, maxx):",
      [(k, f"{a:.3e}", f"{b:.3e}", f"{cc:.3e}", f"{d:.3f}") for k, a, b, cc, d in rich])


# 図: ローゼンツワイグ・マッカーサー型の相平面（基準のない作図）
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
for a_, kap in zip(ax, (2.5, 4.0)):
    f = lambda w: rm_log(w, kap)
    xx = np.linspace(0, kap, 200)
    a_.plot(xx, (1 - xx / kap) * (1 + xx), "k--", lw=0.8)
    a_.axvline(XR, color="k", ls=":", lw=0.8)
    for x0, y0 in ((0.3, 0.4), (kap * 0.9, 1.2)):
        tr = np.exp(run(f, np.log([x0, y0]), 0.02, 80))
        a_.plot(tr[:, 0], tr[:, 1], lw=0.9)
        a_.plot([x0], [y0], "o", ms=3, color="gray")
    a_.plot(XR, (1 - XR / kap) * (1 + XR), "k.")
    a_.set_xlim(0, 4.2)
    a_.set_ylim(0, 4.2)
    a_.set_xlabel("$x$")
    a_.set_title(f"κ={kap}")
ax[0].set_ylabel("$y$")
fig.tight_layout()
fig.savefig(FIG / "ch03_rm.pdf")
plt.close(fig)

# S7
def ml(p, a=1.6, b=0.6):
    x = np.exp(p)
    return 1 - x - a * np.roll(x, -1) - b * np.roll(x, 1)


def residence(h, T):
    tr = run(ml, np.log([0.5, 0.3, 0.2]), h, T)
    x = np.exp(tr)
    dom = np.argmax(x, axis=1)
    sw = np.nonzero(np.diff(dom))[0] * h
    return np.diff(sw), sw, x


res, sw, x = residence(0.02, 1500)
res2, _, _ = residence(0.01, 1500)
rat = res[1:] / res[:-1]
results["S7"] = bool(np.all(np.diff(res) > 0) and np.all(np.abs(rat[-3:] / 1.5 - 1) < 0.05))
print("S7 residence", np.round(res, 2).tolist())
print("S7 ratios", np.round(rat, 3).tolist())
print("S7 h/2 residence last3", np.round(res2[-3:], 2).tolist(), "order", [int(i) for i in np.argmax(x[[int((s + 1) / 0.02) for s in sw[:4]]], axis=1)])

fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True)
t = np.arange(len(x)) * 0.02
for i, (ls, lab) in enumerate(zip(("-", "--", ":"), ("$x_1$", "$x_2$", "$x_3$"))):
    ax[0].plot(t, x[:, i], ls, lw=1, label=lab)
    ax[1].semilogy(t, np.maximum(x[:, i], 1e-40), ls, lw=1)
ax[0].set_xlim(0, 400)
ax[0].set_ylabel("$x_i$")
ax[1].set_ylabel("$x_i$（対数の目盛り）")
ax[1].set_ylim(1e-30, 3)
ax[1].set_xlabel("時間 $t$（無次元）")
ax[0].legend(ncol=3, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "ch03_ml.pdf")
plt.close(fig)

print("RESULT", results)
sys.exit(0 if all(results.values()) else 1)
