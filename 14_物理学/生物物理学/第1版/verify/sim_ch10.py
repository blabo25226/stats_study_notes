"""第10章の数値実験：1次元のカーン・ヒリアード方程式（保存形の差分）。

目的   一様な状態 u=0 の小さな乱れの伸びる速さが線形理論と合うこと、自由エネルギーが増えないこと、
       平均（質量）が保たれること、長く待った界面の形が tanh になることを確かめる。
方程式 u_t = M (W(u^3-u) - kappa u_xx)_xx、区間(0,L)、端で u_x = 0 と流れ 0。M = W = kappa = 1、L = 64。
離散化 セル中心の N=256 点（dx=0.25）。2階差分は離散コサイン変換（II型）で対角になる。
       時間は安定化つきの半陰解法 S=2：
       (u1-u0)/dt = Δ[ W(u0^3-u0) + S(u1-u0) - kappa Δ u1 ]
理論値 本文の線形安定性：伸びる速さ omega(q) = M q^2 (W - kappa q^2)、q = m*pi/L。
       最速のモードの連続値は m = L/(pi*sqrt(2)) = 14.4。界面は tanh((x-x0)/sqrt(2))。

実行の前に決めた合否の基準（結果を見てから変えない）
 (A) m = 7, 10, 14, 18 の伸びる速さ（t=2から8の対数の傾き。dt=0.005）と omega(m*pi/L) の相対差が2%未満。
 (B) t=20 で、3シードで平均したモードの強さが最大の m は、omega(m*pi/L) >= 0.8*max omega を満たす。
 (C) 長時間の計算（dt=0.05、t=1000まで）で、どの1歩でも離散の自由エネルギーの増加が1e-10以下。
 (D) 同じ計算で、平均の変化が1e-10以下。
 (E) 中央に界面を置いた計算（t=200まで）の最終形と tanh((x-L/2)/sqrt2) の最大の差が 5e-3 未満。
失敗条件（仮定を外すと壊れることの確認）
 (F) 陽的オイラー法の安定の限界は dt < 2/(M q_max^2 (kappa q_max^2 - W))、q_max^2 = 4/dx^2 で約4.96e-4。
     dt=6e-4 は t=5 までに max|u|>10 になり、dt=4e-4 は max|u|<1.5 に留まる。
シード 1001, 1002, 1003（numpy.random.default_rng）。初期値は u = 1e-4 * 標準正規。
"""
import sys

import numpy as np
import scipy
from scipy.fft import dct, idct

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)

L, N = 64.0, 256
dx = L / N
x = (np.arange(N) + 0.5) * dx
W = M = kappa = 1.0
S = 2.0
m = np.arange(N)
q2 = (4.0 / dx**2) * np.sin(np.pi * m / (2 * N)) ** 2  # 離散の -Δ の固有値
SEEDS = (1001, 1002, 1003)
ok = True


def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, info)
    ok = ok and bool(cond)


def F(u):
    return dx * np.sum(W / 4 * (u**2 - 1) ** 2) + kappa / (2 * dx) * np.sum(np.diff(u) ** 2)


def step(u, dt):
    uk = dct(u, type=2, norm="ortho")
    gk = dct(W * (u**3 - u), type=2, norm="ortho")
    uk = (uk * (1 + dt * M * q2 * S) - dt * M * q2 * gk) / (1 + dt * M * q2 * (S + kappa * q2))
    return idct(uk, type=2, norm="ortho")


def omega(mm):
    q = mm * np.pi / L
    return M * q**2 * (W - kappa * q**2)


# (A) (B)
rates = {7: [], 10: [], 14: [], 18: []}
spec = np.zeros(N)
for seed in SEEDS:
    u = 1e-4 * np.random.default_rng(seed).standard_normal(N)
    dt = 0.005
    a = {}
    for n in range(1, int(round(20 / dt)) + 1):
        u = step(u, dt)
        if n in (int(round(2 / dt)), int(round(8 / dt))):
            a[n] = dct(u, type=2, norm="ortho").copy()
    keys = sorted(a)
    for mm in rates:
        rates[mm].append(np.log(a[keys[1]][mm] / a[keys[0]][mm]) / 6.0)
    spec += dct(u, type=2, norm="ortho") ** 2
for mm, v in rates.items():
    v = np.array(v)
    rel = abs(v.mean() / omega(mm) - 1)
    check(f"(A) m={mm}", rel < 0.02, f"measured {v.mean():.5f} theory {omega(mm):.5f} rel {rel:.4f}")
mpeak = int(np.argmax(spec[1:]) + 1)
omax = M * W**2 / (4 * kappa)
check("(B) peak mode", omega(mpeak) >= 0.8 * omax, f"m={mpeak} omega={omega(mpeak):.4f}")

# (C) (D) 長時間
snap = {}
hist = []
for i, seed in enumerate(SEEDS):
    u = 0.01 * np.random.default_rng(seed).standard_normal(N)
    u0m = u.mean()
    dt = 0.05
    fprev = F(u)
    worst = -np.inf
    for n in range(1, 20001):
        u = step(u, dt)
        f = F(u)
        worst = max(worst, f - fprev)
        fprev = f
        if i == 0:
            t = n * dt
            if n in (400, 2000, 20000):
                snap[round(t)] = u.copy()
            if n % 20 == 0:
                hist.append((t, f))
    check(f"(C) seed {seed}", worst <= 1e-10, f"max increase {worst:.2e}, F_end {fprev:.4f}")
    check(f"(D) seed {seed}", abs(u.mean() - u0m) <= 1e-10, f"drift {abs(u.mean() - u0m):.2e}")
    crossings = int(np.sum(np.diff(np.sign(u)) != 0))
    print("   interfaces at t=1000:", crossings)

# (E) 界面
u = np.tanh((x - L / 2) / 0.5)
for n in range(int(200 / 0.05)):
    u = step(u, 0.05)
err = np.max(np.abs(u - np.tanh((x - L / 2) / np.sqrt(2))))
check("(E) tanh", err < 5e-3, f"max diff {err:.2e}")
print("   F(end) =", F(u), "theory 2*sqrt2/3 =", 2 * np.sqrt(2) / 3)


# (F) 陽的オイラー法
def lap(v):
    w = np.empty_like(v)
    w[1:-1] = v[2:] - 2 * v[1:-1] + v[:-2]
    w[0] = v[1] - v[0]
    w[-1] = v[-2] - v[-1]
    return w / dx**2


def explicit(dt, T=5.0):
    u = 0.01 * np.random.default_rng(SEEDS[0]).standard_normal(N)
    for n in range(int(round(T / dt))):
        u = u + dt * M * lap(W * (u**3 - u) - kappa * lap(u))
        if np.max(np.abs(u)) > 10:
            return np.inf
    return np.max(np.abs(u))


big, small = explicit(6e-4), explicit(4e-4)
check("(F) explicit", big == np.inf and small < 1.5, f"dt=6e-4 -> {big}, dt=4e-4 -> {small:.3f}")

# 図
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "axes.unicode_minus": False})

fig, ax = plt.subplots(1, 3, figsize=(10, 2.7))
ms = np.arange(1, 24)
ax[0].plot(ms, omega(ms), "k-", lw=1, label="線形理論")
ax[0].plot(list(rates), [np.mean(v) for v in rates.values()], "o", ms=4, label="数値実験")
ax[0].set_xlabel("モード番号 $m$")
ax[0].set_ylabel(r"伸びる速さ $\omega$（無次元）")
for t, ls in ((20, ":"), (100, "--"), (1000, "-")):
    ax[1].plot(x, snap[t], ls, lw=1, label=f"t={t}")
ax[1].set_xlabel("位置 $x$（無次元）")
ax[1].set_ylabel("濃度の量 $u$")
h = np.array(hist)
ax[2].semilogx(h[:, 0], h[:, 1], "k-", lw=1)
ax[2].set_xlabel("時刻 $t$（無次元）")
ax[2].set_ylabel(r"自由エネルギー $\mathcal{F}$")
for a_, n_ in ((ax[0], 2), (ax[1], 3)):
    a_.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n_, frameon=False)
fig.tight_layout()
out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch10_ch.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print("saved", out.name)
sys.exit(0 if ok else 1)
