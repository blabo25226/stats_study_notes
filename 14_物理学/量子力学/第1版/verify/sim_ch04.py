"""第4章の数値実験。numpy と scipy だけを使う（図には matplotlib）。乱数は使わない。

無次元化：長さの尺度 ell、時間の尺度 m ell^2/hbar をとると、方程式は
    i d psi/dt = -(1/2) psi'' + V(x) psi
になる（hbar = m = 1 と書くのと同じ）。物理の量へは x*ell、t*m*ell^2/hbar で戻す。
方法：分割法 psi <- exp(-iV dt/2) F^-1 exp(-i k^2 dt/2) F exp(-iV dt/2) psi。

合格基準と失敗条件（実行する前に書いた。結果を見て変えない）
(i)  自由なガウス波束（sigma0=1, k0=2, 中心 -10、箱 [-60,60)、N=2048、T=8）。
     合格：dt=0.5 と dt=0.05 の両方で、中心 -10+2t との差が 1e-8 未満、分散 1+(t/2)^2 との
     相対差が 1e-8 未満、ノルム - 1 の絶対値が 1e-10 未満。2つの dt の波動関数の L2 の差が 1e-10 未満。
(ii) 中心 2、sigma0=0.5、運動量 0 のガウス波束、T=8（箱 [-12,12)、N=1024）。
     V=x^4/4：古典の軌道 x''=-x^3, x(0)=2, x'(0)=0 との差の最大が 0.5 を超える（超えなければ失敗）。
       dt=0.005 と dt=0.0025 の <x> の差が 1e-3 未満。d<p>/dt と -<x^3> の差（中心差分）が 1e-2 未満。
     V=x^2/2：<x> と 2 cos t の差の最大が dt=0.01 で 1e-3 未満。dt=0.04, 0.02, 0.01 の
       最大誤差から求めた次数が 1.9〜2.1。
(iii) 負の対照：陽的オイラー法 psi <- (1 - i H dt) psi（H は中心差分、N=64、[-6,6)、V=x^2/2）。
     H の下の4つの固有状態の等しい重ね合わせを dt=0.005 で400歩。
     合格：ノルムの2乗が毎歩増え、(1/4) sum (1+(E_j dt)^2)^n と相対差 1e-8 未満。
箱の端：(i)(ii) の全ての出力時刻で、端から長さ2の範囲の確率が 1e-10 未満。
"""
import pathlib
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
results = []


def check(name, ok, info):
    results.append(ok)
    print(f"[{'OK' if ok else 'NG'}] {name}: {info}")


def run(V, x, psi, dt, T, every):
    """分割法。every 時間ごとに (t, psi) を返す。"""
    dx = x[1] - x[0]
    k = 2 * np.pi * np.fft.fftfreq(x.size, dx)
    half = np.exp(-0.5j * V * dt)
    kin = np.exp(-0.5j * k ** 2 * dt)
    n = int(round(T / dt))
    m = int(round(every / dt))
    out = [(0.0, psi.copy())]
    for i in range(1, n + 1):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
        if i % m == 0:
            out.append((i * dt, psi.copy()))
    return out


def gauss(x, x0, s, k0):
    return (2 * np.pi * s ** 2) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * s ** 2) + 1j * k0 * x)


def moments(x, psi):
    dx = x[1] - x[0]
    r = np.abs(psi) ** 2
    norm = r.sum() * dx
    mean = (x * r).sum() * dx / norm
    var = ((x - mean) ** 2 * r).sum() * dx / norm
    return norm, mean, var


def edge(x, psi):
    dx = x[1] - x[0]
    L = -x[0]
    return (np.abs(psi[np.abs(x) > L - 2]) ** 2).sum() * dx


def grid(L, N):
    return np.linspace(-L, L, N, endpoint=False)


# (i)
x = grid(60, 2048)
finals, worst_edge = [], 0.0
for dt in (0.5, 0.05):
    out = run(0 * x, x, gauss(x, -10, 1.0, 2.0), dt, 8.0, 0.5)
    e_m = e_v = e_n = 0.0
    for t, psi in out:
        norm, mean, var = moments(x, psi)
        e_m = max(e_m, abs(mean - (-10 + 2 * t)))
        e_v = max(e_v, abs(var / (1 + (t / 2) ** 2) - 1))
        e_n = max(e_n, abs(norm - 1))
        worst_edge = max(worst_edge, edge(x, psi))
    finals.append(out[-1][1])
    check(f"(i) dt={dt}", e_m < 1e-8 and e_v < 1e-8 and e_n < 1e-10,
          f"mean {e_m:.1e}, var {e_v:.1e}, norm {e_n:.1e}")
d = np.sqrt((np.abs(finals[0] - finals[1]) ** 2).sum() * (x[1] - x[0]))
check("(i) dt independence", d < 1e-10, f"{d:.1e}")

# (ii)
x = grid(12, 1024)
dx = x[1] - x[0]
k = 2 * np.pi * np.fft.fftfreq(x.size, dx)
T = 8.0
psi0 = gauss(x, 2.0, 0.5, 0.0)
sol = solve_ivp(lambda t, y: [y[1], -y[0] ** 3], (0, T), [2.0, 0.0], rtol=1e-11, atol=1e-12,
                dense_output=True)
qs = {}
for dt in (0.005, 0.0025):
    out = run(x ** 4 / 4, x, psi0, dt, T, 0.02)
    t = np.array([a for a, _ in out])
    qs[dt] = np.array([moments(x, p)[1] for _, p in out])
    worst_edge = max(worst_edge, max(edge(x, p) for _, p in out))
xq = qs[0.0025]
xc = sol.sol(t)[0]
dev = np.abs(xq - xc).max()
check("(ii) quartic departs", dev > 0.5, f"max |<x>-x_cl| = {dev:.3f}")
dd = np.abs(qs[0.005] - qs[0.0025]).max()
check("(ii) quartic dt", dd < 1e-3, f"{dd:.1e}")
pm = np.array([np.real(np.vdot(p, np.fft.ifft(k * np.fft.fft(p)))) * dx for _, p in out])
x3 = np.array([(x ** 3 * np.abs(p) ** 2).sum() * dx for _, p in out])
resid = np.abs((pm[2:] - pm[:-2]) / (t[2:] - t[:-2]) + x3[1:-1]).max()
check("(ii) d<p>/dt", resid < 1e-2, f"{resid:.1e}")
first = t[np.argmax(np.abs(xq - xc) > 0.5)]
print(f"    first time |diff|>0.5: t={first:.2f}; max|<x>| for t>6: {np.abs(xq[t > 6]).max():.3f}")

errs = []
for dt in (0.04, 0.02, 0.01):
    o = run(x ** 2 / 2, x, psi0, dt, T, 0.04)
    errs.append(max(abs(moments(x, p)[1] - 2 * np.cos(a)) for a, p in o))
    worst_edge = max(worst_edge, max(edge(x, p) for _, p in o))
orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
check("(ii) harmonic error", errs[-1] < 1e-3, f"{errs}")
check("(ii) order", bool(np.all((orders > 1.9) & (orders < 2.1))), f"{orders}")
check("edge", worst_edge < 1e-10, f"{worst_edge:.1e}")

# (iii)
N, L = 64, 6.0
y = grid(L, N)
h = y[1] - y[0]
H = (np.diag(1 / h ** 2 + y ** 2 / 2) - np.diag(np.ones(N - 1), 1) / (2 * h ** 2)
     - np.diag(np.ones(N - 1), -1) / (2 * h ** 2))
E, Vec = np.linalg.eigh(H)
psi = Vec[:, :4].sum(axis=1).astype(complex) / 2
dt, steps = 0.005, 400
M = np.eye(N) - 1j * dt * H
prev, rel, mono = 1.0, 0.0, True
norms = []
for n in range(1, steps + 1):
    psi = M @ psi
    nn = np.vdot(psi, psi).real
    pred = np.mean((1 + (E[:4] * dt) ** 2) ** n)
    rel = max(rel, abs(nn / pred - 1))
    mono = mono and nn > prev
    prev = nn
check("(iii) Euler norm grows", mono and rel < 1e-8, f"final norm^2 {prev:.5f}, rel {rel:.1e}, E0..E3 {np.round(E[:4], 3)}")

# 図
plt.rcParams.update({"font.size": 9, "font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
ax[0].plot(t, xc, "--", color="0.45", lw=1.0, label="古典 $x_{cl}(t)$")
ax[0].plot(t, xq, color="#1F4E79", lw=1.3, label=r"量子 $\langle x\rangle$")
ax[0].set_xlabel("$t$")
ax[0].set_ylabel("位置")
ax[0].set_ylim(-2.6, 4.2)
ax[0].legend(loc="upper center", ncol=2, frameon=False, fontsize=7.5)
out = run(x ** 4 / 4, x, psi0, 0.0025, T, 2.0)
for (a, p), ls, c in zip([out[0], out[1], out[-1]], ["-", "--", "-"], ["0.55", "#A12A2A", "#1F4E79"]):
    ax[1].plot(x, np.abs(p) ** 2, ls, color=c, lw=1.1, label=f"$t={a:g}$")
ax[1].set_xlim(-4, 4)
ax[1].set_ylim(0, 1.15)
ax[1].set_xlabel("$x$")
ax[1].set_ylabel(r"$|\psi|^2$")
ax[1].legend(loc="upper left", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout()
(HERE.parent / "figs").mkdir(exist_ok=True)
fig.savefig(HERE.parent / "figs" / "ch04_ehrenfest.pdf")

print("numpy", np.__version__, "scipy", scipy.__version__)
print(f"{sum(results)}/{len(results)} OK")
sys.exit(0 if all(results) else 1)
