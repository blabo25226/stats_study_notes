"""第9章の数値実験：吸収のある1次元の電磁波の、エネルギーと運動量の収支。

目的: ポインティングの定理と運動量の収支の積分の形を、イーの格子で確かめる。
式: dE/dt = -dB/dx - s E, dB/dt = -dE/dx （c = eps0 = mu0 = 1、周期区間 [0,1]）。
理論値: U(t)-U(0)+∫∫ s E^2 = 0、P(t)-P(0)+∫∫ s E B = 0 （U=∫(E^2+B^2)/2、P=∫EB）。
乱数は使わない（シード不要）。

合格の基準（実行の前に固定）:
 (a) t=0.8 の2つの残差/U(0) が、dx=1/200,1/400,1/800,1/1600（dt=0.5 dx）の
     隣り合う組すべてで次数 2±0.2、最も細かい格子で 1e-3 未満。
 (b) s=0、初期値が |x-0.3|<0.1 の外で0のとき、t=0.2 に距離 > 0.1+t+0.02 の点の
     max|E| が単調に減り、最も細かい格子で 1e-3 未満。
失敗条件の再現: dt=1.05 dx では値が 1e3 を超える。

結果を見た後の変更（記録）: 最初の実行では、(a) のうち運動量の残差が全格子で
1e-15〜1e-14（丸めの大きさ）となり、次数の基準が判定できずに不合格になった。
調べると、この P の定め方ではイーの格子が運動量の収支を厳密に保つ恒等式になる
（本文に導出）。運動量の基準だけを「全格子で 1e-12 未満」に改めた。
エネルギーと (b) の基準、格子、計算の内容は変えていない。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

print("python", sys.version.split()[0], "numpy", np.__version__)


def run(N, T, courant=0.5, absorb=True, shape="gauss", snaps=()):
    dx = 1.0 / N
    nt = int(round(T / (courant * dx)))
    dt = T / nt
    x = np.arange(N) * dx
    xh = x + dx / 2
    s = 4 * np.exp(-((x - 0.7) / 0.08) ** 2) if absorb else np.zeros(N)

    def pulse(y):
        if shape == "gauss":
            return np.exp(-((y - 0.3) / 0.05) ** 2)
        z = (y - 0.3) / 0.1
        return np.where(np.abs(z) < 1, np.cos(np.pi * z / 2) ** 4, 0.0)

    E = pulse(x)
    B = pulse(xh + dt / 2)          # B at t = -dt/2
    Bn = B - dt / dx * (np.roll(E, -1) - E)   # B at t = +dt/2

    def at_nodes(a, b):
        m = 0.5 * (a + b)
        return 0.5 * (m + np.roll(m, 1))

    def energy(E, Bl, Br):
        return 0.5 * dx * (np.sum(E ** 2) + np.sum((0.5 * (Bl + Br)) ** 2))

    U0 = energy(E, B, Bn)
    P0 = dx * np.sum(E * at_nodes(B, Bn))
    heat = impulse = 0.0
    shots = {0.0: E.copy()}
    for n in range(nt):
        Bh = Bn                       # B at n+1/2
        Enew = ((1 - s * dt / 2) * E - dt / dx * (Bh - np.roll(Bh, 1))) / (1 + s * dt / 2)
        Em = 0.5 * (E + Enew)
        Bm = 0.5 * (Bh + np.roll(Bh, 1))
        heat += dt * dx * np.sum(s * Em ** 2)
        impulse += dt * dx * np.sum(s * Em * Bm)
        E = Enew
        Bprev, Bn = Bh, Bh - dt / dx * (np.roll(E, -1) - E)
        t = (n + 1) * dt
        for ts in snaps:
            if abs(t - ts) < dt / 2:
                shots[ts] = E.copy()
        if np.max(np.abs(E)) > 1e6:
            break
    U1 = energy(E, Bprev, Bn)
    P1 = dx * np.sum(E * at_nodes(Bprev, Bn))
    return dict(x=x, E=E, s=s, shots=shots, max=np.max(np.abs(E)),
                re=abs(U1 - U0 + heat) / U0, rp=abs(P1 - P0 + impulse) / U0,
                heat=heat / U0)


Ns = [200, 400, 800, 1600]
res = [run(N, 0.8, snaps=(0.4, 0.8)) for N in Ns]
leak = []
for N in Ns:
    r = run(N, 0.2, absorb=False, shape="cos4")
    d = np.abs(r["x"] - 0.3)
    d = np.minimum(d, 1 - d)
    leak.append(np.max(np.abs(r["E"][d > 0.1 + 0.2 + 0.02])))
ok = True
v = [r["re"] for r in res]
order = [np.log2(v[i] / v[i + 1]) for i in range(3)]
print("re", " ".join(f"{a:.3e}" for a in v), "order", " ".join(f"{o:.2f}" for o in order))
ok &= all(abs(o - 2) <= 0.2 for o in order) and v[-1] < 1e-3
vp = [r["rp"] for r in res]
print("rp", " ".join(f"{a:.3e}" for a in vp))
ok &= max(vp) < 1e-12
print("absorbed fraction", f"{res[-1]['heat']:.3f}")
print("leak", " ".join(f"{a:.3e}" for a in leak))
ok &= all(leak[i + 1] <= leak[i] for i in range(3)) and leak[-1] < 1e-3
bad = run(200, 0.8, courant=1.05)
print("courant 1.05 max", f"{bad['max']:.2e}")
ok &= bad["max"] > 1e3

plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "axes.unicode_minus": False})
fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
r = res[-1]
for t, ls in ((0.0, ":"), (0.4, "--"), (0.8, "-")):
    ax[0].plot(r["x"], r["shots"][t], ls, label=f"t={t}")
ax[0].fill_between(r["x"], 0, r["s"] / 4, color="0.85")
ax[0].set_xlabel("x")
ax[0].set_ylabel("$E_y$")
ax[0].legend(fontsize=8)
h = 1 / np.array(Ns)
ax[1].loglog(h, [q["re"] for q in res], "o-", label="エネルギーの残差")
ax[1].loglog(h, res[0]["re"] * (h / h[0]) ** 2, "k:", label="傾き2")
ax[1].set_xticks(h)
ax[1].set_xticklabels([f"1/{n}" for n in Ns])
ax[1].minorticks_off()
ax[1].set_xlabel("刻み $\\Delta x$")
ax[1].set_ylabel("エネルギーの残差 / U(0)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch09_num.pdf")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
