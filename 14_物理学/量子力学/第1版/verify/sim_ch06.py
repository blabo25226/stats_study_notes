"""第6章の数値実験と図。乱数は使わない（決定論的な計算だけ）。

単位: x0 = sqrt(hbar/(m omega)) を長さ、1/omega を時間、hbar*omega をエネルギーの単位にする。
このとき H = -(1/2) d^2/dx^2 + x^2/2、固有値は n+1/2。SI へは x に x0、E に hbar*omega を掛ける。

合否の基準（実行の前に固定した。結果を見た後で変えない）:
(i) 差分法（[-L, L] で端が0、中心差分、L=12、h=0.1, 0.05, 0.025、n=0..5）
    (a) 隣り合う h の誤差の比から求めた次数が [1.95, 2.05] に入る。
    (b) h=0.025 で、誤差と予想 -h^2(2n^2+2n+1)/32 の比が 1 から 0.01 以内。
    失敗の条件（合わなくて正しい）: L=3 の n=4, 5 は、どの h でも |誤差| が 0.1 以上。
(ii) 分割法（sim_ch04.py と同じ。[-20, 20)、512点、時間刻み 2*pi/4000、中心 3、
    幅 s0=1/sqrt2 のコヒーレント状態と幅 2*s0 のガウス波束、1周期を16等分した時刻で比べる）
    中心と幅の式との差が 1e-4 以下、ノルムのずれ 1e-10 以下、端の確率 1e-10 以下、
    1周期後の <psi(0)|psi(T)> と -1 の差が 1e-4 以下。
(iii) 負の対照: V に 0.02 x^4 を足すと、コヒーレント状態の初期条件で、
    幅の s0 からのずれが1周期の間に 10% 以上になり、戻る度合い |<psi(0)|psi(T)>|^2 が 0.9 以下。
"""
import pathlib
import sys

import matplotlib
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
results = []


def check(name, ok, info):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")


print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)


# ---------- (i) 差分法 ----------
def fd_levels(L, h, nmax):
    M = int(round(2 * L / h)) - 1
    x = -L + h * np.arange(1, M + 1)
    d = 1.0 / h ** 2 + 0.5 * x ** 2
    e = np.full(M - 1, -0.5 / h ** 2)
    return eigh_tridiagonal(d, e, select="i", select_range=(0, nmax), eigvals_only=True)


hs = [0.1, 0.05, 0.025]
n = np.arange(6)
err = np.array([fd_levels(12.0, h, 5) - (n + 0.5) for h in hs])
orders = np.log2(np.abs(err[:-1] / err[1:]))
check("(i-a) order", np.all((orders >= 1.95) & (orders <= 2.05)), f"{orders.min():.4f}..{orders.max():.4f}")
pred = -hs[-1] ** 2 * (2 * n ** 2 + 2 * n + 1) / 32
ratio = err[-1] / pred
check("(i-b) coefficient", np.all(np.abs(ratio - 1) <= 0.01), f"ratio {ratio.min():.5f}..{ratio.max():.5f}")
print("    errors n=0:", err[:, 0], " n=5:", err[:, 5])
small = np.array([fd_levels(3.0, h, 5)[4:] - np.array([4.5, 5.5]) for h in hs])
check("(i) small box fails", np.all(np.abs(small) >= 0.1), f"errors n=4,5 at L=3: {np.round(small, 3).tolist()}")


# ---------- (ii)(iii) 分割法 ----------
N, Lb = 512, 20.0
x = -Lb + 2 * Lb * np.arange(N) / N
dx = x[1] - x[0]
k = 2 * np.pi * np.fft.fftfreq(N, dx)
T = 2 * np.pi
NSTEP = 4000
dt = T / NSTEP
s0 = 1 / np.sqrt(2)


def gauss(q, s):
    return (2 * np.pi * s ** 2) ** -0.25 * np.exp(-(x - q) ** 2 / (4 * s ** 2)) + 0j


def run(V, psi, every):
    half = np.exp(-0.5j * V * dt)
    kin = np.exp(-0.5j * k ** 2 * dt)
    out = [psi]
    for step in range(1, NSTEP + 1):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
        if step % every == 0:
            out.append(psi)
    return np.array(out)


def stats(psis):
    p = np.abs(psis) ** 2
    norm = p.sum(axis=1) * dx
    mean = (p * x).sum(axis=1) * dx / norm
    sd = np.sqrt((p * (x[None, :] - mean[:, None]) ** 2).sum(axis=1) * dx / norm)
    edge = p[:, np.abs(x) > Lb - 2].sum(axis=1) * dx
    return mean, sd, norm, edge


V0 = 0.5 * x ** 2
times = np.linspace(0, T, 17)
motion = {}
for label, s in [("coherent", s0), ("wide", 2 * s0)]:
    out = run(V0, gauss(3.0, s), NSTEP // 16)
    motion[label] = out
    mean, sd, norm, edge = stats(out)
    mean_th = 3 * np.cos(times)
    sd_th = np.sqrt(s ** 2 * np.cos(times) ** 2 + (s0 ** 4 / s ** 2) * np.sin(times) ** 2)
    back = np.vdot(out[0], out[-1]) * dx
    d1, d2 = np.abs(mean - mean_th).max(), np.abs(sd - sd_th).max()
    ok = (d1 <= 1e-4 and d2 <= 1e-4 and np.abs(norm - 1).max() <= 1e-10
          and edge.max() <= 1e-10 and abs(back + 1) <= 1e-4)
    check(f"(ii) {label}", ok, f"center {d1:.2e}, width {d2:.2e}, norm {np.abs(norm - 1).max():.1e}, "
          f"edge {edge.max():.1e}, |<0|T>+1| {abs(back + 1):.2e}")

out = run(V0 + 0.02 * x ** 4, gauss(3.0, s0), NSTEP // 200)
mean, sd, norm, edge = stats(out)
fid = abs(np.vdot(out[0], out[-1]) * dx) ** 2
dev = np.abs(sd / s0 - 1).max()
check("(iii) quartic control", dev >= 0.1 and fid <= 0.9,
      f"max width deviation {dev:.2f}, fidelity {fid:.3g}, width range {sd.min():.3f}..{sd.max():.3f}")


# ---------- 図 ----------
plt.rcParams.update({"font.size": 9, "font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "pdf.fonttype": 42})
BLUE, RED, GREEN = "#1F4E79", "#A12A2A", "#2E6B30"


def hermite_functions(xi, nmax):
    f = [np.pi ** -0.25 * np.exp(-xi ** 2 / 2)]
    f.append(np.sqrt(2) * xi * f[0])
    for m in range(1, nmax):
        f.append(np.sqrt(2 / (m + 1)) * xi * f[m] - np.sqrt(m / (m + 1)) * f[m - 1])
    return f


xi = np.linspace(-4.3, 4.3, 801)
fig, ax = plt.subplots(figsize=(6.2, 3.7))
ax.plot(xi, xi ** 2 / 2, color="0.4", lw=1.2)
for m, f in enumerate(hermite_functions(xi, 4)):
    E = m + 0.5
    A = np.sqrt(2 * E)
    ax.plot(xi, np.full_like(xi, E), color="0.75", lw=0.6)
    ax.plot([-A, A], [E, E], color=RED, lw=1.6)
    ax.plot([-A, A], [E, E], "o", color=RED, ms=3.5)
    ax.plot(xi, E + 1.5 * f ** 2, color=BLUE, lw=1.1)
    ax.text(4.45, E, f"$n={m}$", va="center")
ax.set_xlim(-4.3, 5.1)
ax.set_ylim(0, 5.7)
ax.set_xlabel(r"$\xi=x/x_0$")
ax.set_ylabel(r"$E/\hbar\omega$")
ax.text(-2.35, 5.25, r"$V=\frac{1}{2}m\omega^2x^2$", color="0.3", ha="left")
fig.tight_layout()
fig.savefig(FIGS / "ch06_levels.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 2.4))
for eps, c, ls, lab in [(0.5, BLUE, "-", r"$\varepsilon=0.50$"), (0.49, RED, "--", r"$\varepsilon=0.49$"),
                        (0.51, GREEN, "-.", r"$\varepsilon=0.51$")]:
    sol = solve_ivp(lambda s, y: [y[1], (s ** 2 - 2 * eps) * y[0]], (0, 5.0), [1.0, 0.0],
                    rtol=1e-11, atol=1e-13, dense_output=True)
    s = np.linspace(0, 5.0, 600)
    ax.plot(s, sol.sol(s)[0], color=c, ls=ls, label=lab)
    print(f"    psi(4.5) at eps={eps}: {sol.sol(4.5)[0]:.3f}")
ax.set_xlim(0, 5)
ax.set_ylim(-1.2, 1.5)
ax.axhline(0, color="0.6", lw=0.6)
ax.set_xlabel(r"$\xi$")
ax.set_ylabel(r"$\psi(\xi)$")
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "ch06_diverge.pdf")
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
for a, label, title in zip(ax, ["coherent", "wide"], [r"幅 $x_0/\sqrt{2}$（コヒーレント）", r"幅 $\sqrt{2}\,x_0$（2倍）"]):
    for idx, ls, c, lab in [(0, "-", BLUE, "$t=0$"), (4, "--", RED, "$t=T/4$"), (8, "-.", GREEN, "$t=T/2$")]:
        a.plot(x, np.abs(motion[label][idx]) ** 2, ls=ls, color=c, lw=1.1, label=lab)
    a.set_xlim(-6.5, 6.5)
    a.set_ylim(0, 1.55)
    a.set_title(title, fontsize=8.5)
    a.set_xlabel(r"$\xi$")
    a.legend(loc="upper center", ncol=3, frameon=False, fontsize=7)
ax[0].set_ylabel(r"$x_0|\psi|^2$")
fig.tight_layout()
fig.savefig(FIGS / "ch06_motion.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 2.5))
hh = np.array(hs)
for m, mk, c in [(0, "o", BLUE), (2, "s", GREEN), (5, "^", RED)]:
    ax.loglog(hh, np.abs(err[:, m]), mk, color=c, label=f"箱 $[-12,12]$, $n={m}$")
    ax.loglog(hh, hh ** 2 * (2 * m ** 2 + 2 * m + 1) / 32, "-", color=c, lw=0.8)
ax.loglog(hh, np.abs(small[:, 0]), "x", color="0.2", ms=7, label="箱 $[-3,3]$, $n=4$")
ax.set_xticks(hs, [str(h) for h in hs])
ax.minorticks_off()
ax.set_xlabel(r"格子の幅 $h$")
ax.set_ylabel(r"固有値の誤差（$\hbar\omega$単位）")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIGS / "ch06_fd.pdf")
plt.close(fig)

# n=20 の確率密度と古典の密度
A = np.sqrt(41.0)
xi = np.linspace(-8.2, 8.2, 1601)
fig, ax = plt.subplots(figsize=(5.6, 2.4))
ax.plot(xi, hermite_functions(xi, 20)[20] ** 2, color=BLUE, lw=1.0, label=r"量子 $n=20$")
xc = np.linspace(-0.995 * A, 0.995 * A, 800)
ax.plot(xc, 1 / (np.pi * np.sqrt(A ** 2 - xc ** 2)), "--", color=RED, lw=1.2, label="古典")
ax.set_xlim(-8.2, 8.2)
ax.set_ylim(0, 0.27)
ax.set_xlabel(r"$\xi=x/x_0$")
ax.set_ylabel("確率密度")
ax.legend(loc="upper center", ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "ch06_classical.pdf")
plt.close(fig)

print("passed", sum(results), "/", len(results))
sys.exit(0 if all(results) else 1)
