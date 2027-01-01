"""第7章の数値実験と図（乱数は使わないので、種はない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
周期 2 pi の問題の格子は x_j = (j+1/2) h、h = 2 pi / N（角を格子点から外すため、半分ずらす）。
誤差は格子点での二乗平均 E = sqrt(mean(|近似 - 厳密|^2))。丸めの床：E < 1e-11 の点は次数の計算に使わない。

(i)  微分の誤差。フーリエ微分（N/2 の波は 0 にする）と2次の中心差分。N = 8,16,32,64,128,256。
     解析的 u = exp(sin x)：
       中心差分の次数（N=32..256 の両対数の最小2乗の傾き）が [-2.05, -1.95]。
       フーリエ：E(16) < 1e-4、E(32) < 1e-11（次数は求めない。床より上の点で E(2N)/E(N) が
       N を増やすほど小さくなる）。
     角のある u = |sin(x/2)|（角は x=0）：両方の方法とも、次数（N=16..256）が [-0.6, -0.4]。
(ii) 分割ステップ フーリエ法（ストラング分割）。i u_t = -u_xx/2 + V u。誤差は離散 L2 ノルム。
     (a) 自由な波束（V=0）：区間 [-20,20)、N=256、sigma0=1、k0=2、x0=0、T=2、dt=0.2 と 0.02。
         V=0 では時間の分割の誤差はないので、dt によらず厳密解との誤差 < 1e-8。
         各歩のノルムの相対的な変化 < 1e-12。
     (b) 負の対照：同じ設定で T=12（中心が右の端を越える）は、直線上の厳密解との誤差 > 0.5。
     (c) 調和振動子 V=x^2/2、x0=1 のコヒーレント状態、区間 [-10,10)、N=128、T=2、
         dt=0.2,0.1,0.05,0.025,0.0125：誤差の次数が [1.95, 2.05]。ノルムの相対的な変化 < 1e-12。
     (d) エネルギー（中心 x=2、幅 sigma0=1 のガウス型、V=x^2/2、N=128、区間 [-10,10)、T=10）：
         max |E(t)-E(0)| は、どの dt でも > 1e-8（厳密には保たれない）、
         dt=0.2,0.1,0.05,0.025 の傾きが [1.9, 2.1]。
(iii) 区分1次の有限要素法。区間 (0,1)。要素ごとの積分は5点のガウス求積。n = 8,16,32,64,128（h=1/n）。
     (a) p=1+x、q=1、厳密解 u=sin(pi x) exp(x)：H1（微分の L2）の誤差の次数 [0.97,1.03]、
         L2 の誤差の次数 [1.95,2.05]。
     (b) p=1、q=0、u=sin(pi x)、右辺を厳密に積分（8点の求積）：節点の誤差の最大 < 1e-11。
     (c) 負の対照：(b) で右辺を h f(x_j) に替えると、節点の誤差の最大の次数が [1.95,2.05]。
(iv) 負の対照。
     (a) 2/3 の規則なし：N=16、u=cos 6x の u^2 を点の値で作る。離散フーリエ係数の k=±4 が
         0.25（誤差 1e-14 以内）。N=19 では |k|<=6 の係数が u^2 の真の係数と 1e-14 以内。
     (b) 段差 q = sign(sin x) の部分和 S_K、K=2m-1、m=8,16,32,64,128,256：
         (0,pi) の最大値 - 1 がすべて [0.178, 0.190]。L2 誤差の傾き [-0.52,-0.48]。
     (c) 段差の等間隔の点からの補間（N=16..256、格子は半分ずらす）：細かい格子の上の最大値の誤差が
         すべて > 0.9。
失敗の条件：上のどれか1つでも満たさなければ FAIL と表示し、非0で終わる。基準は変えない。
図（合否に入れない）：figs/ch07_first.pdf, ch07_gibbs.pdf, ch07_packet.pdf, ch07_order.pdf。
"""
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import solve_banded

T0 = time.time()
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
results = []


def check(name, ok, value):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}")


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def rms(a):
    return float(np.sqrt(np.mean(np.abs(a) ** 2)))


print(f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}")


# ---------- (i) 微分 ----------
def freq(N):
    return np.fft.fftfreq(N, 1.0 / N)


def dspec(u):
    N = len(u)
    k = freq(N)
    k[N // 2] = 0.0
    return np.real(np.fft.ifft(1j * k * np.fft.fft(u)))


def dfd(u):
    h = 2 * np.pi / len(u)
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * h)


funcs = {
    "smooth": (lambda x: np.exp(np.sin(x)), lambda x: np.cos(x) * np.exp(np.sin(x))),
    "corner": (lambda x: np.abs(np.sin(x / 2)), lambda x: 0.5 * np.cos(x / 2) * np.sign(np.sin(x / 2))),
}
Ns = np.array([8, 16, 32, 64, 128, 256])
err = {}
for key, (f, df) in funcs.items():
    es, ef = [], []
    for N in Ns:
        x = (np.arange(N) + 0.5) * 2 * np.pi / N
        es.append(rms(dspec(f(x)) - df(x)))
        ef.append(rms(dfd(f(x)) - df(x)))
    err[key] = (np.array(es), np.array(ef))
    print(key, "spectral", " ".join(f"{v:.3e}" for v in es))
    print(key, "central ", " ".join(f"{v:.3e}" for v in ef))

es, ef = err["smooth"]
s = slope(Ns[2:], ef[2:])
check("(i) smooth central order", -2.05 <= s <= -1.95, f"{s:.4f}")
check("(i) smooth spectral E16<1e-4", es[1] < 1e-4, f"{es[1]:.3e}")
check("(i) smooth spectral E32<1e-11", es[2] < 1e-11, f"{es[2]:.3e}")
above = es[es >= 1e-11]
ratios = above[1:] / above[:-1]
check("(i) ratios decrease", len(ratios) >= 1 and np.all(np.diff(ratios) < 0), ratios)
es2, ef2 = err["corner"]
for name, e in (("spectral", es2), ("central", ef2)):
    s = slope(Ns[1:], e[1:])
    check(f"(i) corner {name} order", -0.6 <= s <= -0.4, f"{s:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.35), constrained_layout=True, sharey=True)
for a, key, title in zip(axes, ("smooth", "corner"),
                         (r"滑らか $e^{\sin x}$", r"角あり $|\sin(x/2)|$")):
    es_, ef_ = err[key]
    a.loglog(Ns, ef_, "o-", ms=3, label="中心差分")
    a.loglog(Ns, es_, "s-", ms=3, label="フーリエ")
    a.set_title(title, fontsize=9)
    a.set_xlabel(r"点の数 $N$")
    a.set_xticks(Ns, [str(n) for n in Ns])
    a.minorticks_off()
axes[0].set_ylabel("微分の誤差（二乗平均）")
axes[0].legend(frameon=False, loc="lower left", fontsize=8)
save(fig, "ch07_first.pdf")


# ---------- (ii) 分割ステップ ----------
def grid(L, N):
    dx = L / N
    x = -L / 2 + dx * np.arange(N)
    k = 2 * np.pi * np.fft.fftfreq(N, dx)
    return x, k, dx


def strang(u, V, k, dt, nsteps, rec=None):
    half = np.exp(-0.5j * dt * V)
    kin = np.exp(-0.5j * dt * k ** 2)
    for n in range(nsteps):
        u = half * np.fft.ifft(kin * np.fft.fft(half * u))
        if rec is not None:
            rec(n, u)
    return u


def free_exact(x, t, s0, k0):
    D = 0.5  # hbar/(2m)、無次元では 1/2
    z = s0 ** 2 + 1j * D * t
    return (s0 ** 2 / (2 * np.pi)) ** 0.25 / np.sqrt(z) * np.exp(
        1j * k0 * (x - k0 * t / 2) - (x - k0 * t) ** 2 / (4 * z))


def norm(u, dx):
    return float(np.sqrt(dx * np.sum(np.abs(u) ** 2)))


x, k, dx = grid(40.0, 256)
u0 = free_exact(x, 0.0, 1.0, 2.0)
for T, dts in ((2.0, (0.2, 0.02)), (12.0, (0.2,))):
    for dt in dts:
        drift = []
        n0 = norm(u0, dx)
        u = strang(u0, 0 * x, k, dt, round(T / dt), rec=lambda n, v: drift.append(abs(norm(v, dx) / n0 - 1)))
        e = norm(u - free_exact(x, T, 1.0, 2.0), dx)
        if T == 2.0:
            check(f"(ii-a) free dt={dt} error<1e-8", e < 1e-8, f"{e:.3e}")
            check(f"(ii-a) free dt={dt} norm drift<1e-12", max(drift) < 1e-12, f"{max(drift):.3e}")
        else:
            check("(ii-b) wrap-around error>0.5", e > 0.5, f"{e:.3f}")

xh, kh, dxh = grid(20.0, 128)
Vh = 0.5 * xh ** 2


def coherent(x, t, x0):
    xc, pc = x0 * np.cos(t), -x0 * np.sin(t)
    return np.pi ** -0.25 * np.exp(-(x - xc) ** 2 / 2 + 1j * pc * x - 1j * xc * pc / 2 - 0.5j * t)


dts = np.array([0.2, 0.1, 0.05, 0.025, 0.0125])
eh, dh = [], []
for dt in dts:
    u0 = coherent(xh, 0.0, 1.0)
    drift = []
    n0 = norm(u0, dxh)
    u = strang(u0, Vh, kh, dt, round(2.0 / dt), rec=lambda n, v: drift.append(abs(norm(v, dxh) / n0 - 1)))
    eh.append(norm(u - coherent(xh, 2.0, 1.0), dxh))
    dh.append(max(drift))
s = slope(dts, eh)
print("harmonic errors", " ".join(f"{v:.3e}" for v in eh))
check("(ii-c) harmonic order", 1.95 <= s <= 2.05, f"{s:.4f}")
check("(ii-c) harmonic norm drift<1e-12", max(dh) < 1e-12, f"{max(dh):.3e}")


def energy(u, V, k, dx):
    Tu = np.fft.ifft(0.5 * k ** 2 * np.fft.fft(u))
    return float(np.real(dx * np.vdot(u, Tu + V * u)))


ed = []
for dt in dts[:4]:
    u0 = free_exact(xh - 2.0, 0.0, 1.0, 0.0)
    E0 = energy(u0, Vh, kh, dxh)
    dev = []
    strang(u0, Vh, kh, dt, round(10.0 / dt), rec=lambda n, v: dev.append(abs(energy(v, Vh, kh, dxh) - E0)))
    ed.append(max(dev))
print("energy deviation", " ".join(f"{v:.3e}" for v in ed))
s = slope(dts[:4], ed)
check("(ii-d) energy not exactly conserved", min(ed) > 1e-8, f"{min(ed):.3e}")
check("(ii-d) energy deviation order", 1.9 <= s <= 2.1, f"{s:.4f}")

fig, ax = plt.subplots(figsize=(6.2, 1.9), constrained_layout=True)
xp, kp, dxp = grid(40.0, 256)
u = free_exact(xp, 0.0, 1.0, 2.0)
t = 0.0
for tt, sty in ((0.0, "-"), (3.0, "--"), (6.0, "-."), (12.0, ":")):
    if tt > t:
        u = strang(u, 0 * xp, kp, 0.1, round((tt - t) / 0.1))
        t = tt
    ax.plot(xp, np.abs(u) ** 2, sty, lw=1.2, label=f"$t={tt:g}$")
ax.set_xlim(-20, 20)
ax.set_ylim(0, 0.52)
ax.set_xlabel(r"位置 $x$（区間の両端はつながっている）")
ax.set_ylabel(r"$|u|^2$")
ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
save(fig, "ch07_packet.pdf")


# ---------- (iii) 有限要素 ----------
def gauss(m):
    s, w = np.polynomial.legendre.leggauss(m)
    return (s + 1) / 2, w / 2


def fem(n, p, q, f, mq=5, lumped=False):
    h = 1.0 / n
    s, w = gauss(mq)
    xe = (np.arange(n)[:, None] + s[None, :]) * h
    shp = np.array([1 - s, s])
    dshp = np.array([-1.0, 1.0]) / h
    Kd, Ko, F = np.zeros(n + 1), np.zeros(n), np.zeros(n + 1)
    ip = (p(xe) * w).sum(axis=1) * h
    for a in range(2):
        np.add.at(F, np.arange(n) + a, (f(xe) * shp[a] * w).sum(axis=1) * h)
        Kd[a:n + a] += ip * dshp[a] ** 2 + (q(xe) * shp[a] ** 2 * w).sum(axis=1) * h
    Ko = ip * dshp[0] * dshp[1] + (q(xe) * shp[0] * shp[1] * w).sum(axis=1) * h
    if lumped:
        F = h * f(np.linspace(0, 1, n + 1)[None, :])[0]
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = Ko[1:n - 1]
    ab[1] = Kd[1:n]
    ab[2, :-1] = Ko[1:n - 1]
    U = np.zeros(n + 1)
    U[1:n] = solve_banded((1, 1), ab, F[1:n])
    return U


def fem_errors(U, u, du):
    n = len(U) - 1
    h = 1.0 / n
    s, w = gauss(8)
    xe = (np.arange(n)[:, None] + s[None, :]) * h
    uh = U[:-1, None] * (1 - s) + U[1:, None] * s
    duh = ((U[1:] - U[:-1]) / h)[:, None]
    return (float(np.sqrt(h * ((du(xe) - duh) ** 2 * w).sum())),
            float(np.sqrt(h * ((u(xe) - uh) ** 2 * w).sum())))


pi = np.pi
uex = lambda x: np.sin(pi * x) * np.exp(x)
duex = lambda x: np.exp(x) * (pi * np.cos(pi * x) + np.sin(pi * x))
ddu = lambda x: np.exp(x) * ((1 - pi ** 2) * np.sin(pi * x) + 2 * pi * np.cos(pi * x))
pf = lambda x: 1 + x
qf = lambda x: np.ones_like(x)
ff = lambda x: -(duex(x) + (1 + x) * ddu(x)) + uex(x)
ns = np.array([8, 16, 32, 64, 128])
h1, l2 = [], []
for n in ns:
    a, b = fem_errors(fem(n, pf, qf, ff), uex, duex)
    h1.append(a)
    l2.append(b)
print("FEM H1", " ".join(f"{v:.3e}" for v in h1))
print("FEM L2", " ".join(f"{v:.3e}" for v in l2))
s1, s2 = -slope(ns, h1), -slope(ns, l2)
check("(iii-a) H1 order", 0.97 <= s1 <= 1.03, f"{s1:.4f}")
check("(iii-a) L2 order", 1.95 <= s2 <= 2.05, f"{s2:.4f}")

one = lambda x: np.ones_like(x)
zero = lambda x: np.zeros_like(x)
fs = lambda x: pi ** 2 * np.sin(pi * x)
nodal, nodal_l = [], []
for n in ns:
    xn = np.linspace(0, 1, n + 1)
    nodal.append(np.max(np.abs(fem(n, one, zero, fs, mq=8) - np.sin(pi * xn))))
    nodal_l.append(np.max(np.abs(fem(n, one, zero, fs, mq=8, lumped=True) - np.sin(pi * xn))))
print("nodal exact", " ".join(f"{v:.3e}" for v in nodal))
print("nodal lumped", " ".join(f"{v:.3e}" for v in nodal_l))
check("(iii-b) nodal exact<1e-11", max(nodal) < 1e-11, f"{max(nodal):.3e}")
s = -slope(ns, nodal_l)
check("(iii-c) lumped nodal order", 1.95 <= s <= 2.05, f"{s:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3), constrained_layout=True)
a = axes[0]
a.loglog(1 / ns, h1, "o-", ms=3, label=r"$H^1$（微分）")
a.loglog(1 / ns, l2, "s-", ms=3, label=r"$L^2$")
a.set_xlabel(r"要素の幅 $h$")
a.set_ylabel("誤差")
a.set_title("区分1次の有限要素法", fontsize=9)
a.legend(frameon=False, fontsize=8)
a = axes[1]
a.loglog(dts, eh, "o-", ms=3, label="解の誤差")
a.loglog(dts[:4], ed, "s-", ms=3, label="エネルギーのずれ")
a.set_xlabel(r"時間の刻み $\Delta t$")
a.set_title("分割ステップ法（調和振動子）", fontsize=9)
a.legend(frameon=False, fontsize=8)
save(fig, "ch07_order.pdf")


# ---------- (iv) 負の対照 ----------
def coeffs(N):
    x = 2 * np.pi * np.arange(N) / N
    return np.fft.fft(np.cos(6 * x) ** 2) / N


w16 = coeffs(16)
check("(iv-a) N=16 alias at k=±4", abs(w16[4] - 0.25) < 1e-14 and abs(w16[-4] - 0.25) < 1e-14,
      f"{w16[4].real:.6f}, {w16[-4].real:.6f}")
w19 = coeffs(19)
true = {0: 0.5}
dev = max(abs(w19[kk % 19] - true.get(kk, 0.0)) for kk in range(-6, 7))
check("(iv-a) N=19 clean for |k|<=6", dev < 1e-14, f"{dev:.2e}")

ms = np.array([8, 16, 32, 64, 128, 256])
over, l2g = [], []
xx = np.linspace(0, np.pi, 40001)
for m in ms:
    j = 2 * np.arange(1, m + 1) - 1
    S = np.zeros_like(xx)
    for jj in j:
        S += 4 / np.pi * np.sin(jj * xx) / jj
    over.append(S.max() - 1)
    l2g.append(np.sqrt(2 * np.pi - 2 * np.pi * 2 * np.sum(4 / (np.pi ** 2 * j.astype(float) ** 2))))
print("overshoot", " ".join(f"{v:.5f}" for v in over))
check("(iv-b) overshoot in [0.178,0.190]", all(0.178 <= v <= 0.190 for v in over), f"{min(over):.5f}..{max(over):.5f}")
s = slope(2 * ms, l2g)
check("(iv-b) L2 slope", -0.52 <= s <= -0.48, f"{s:.4f}")


def interp(u_nodes, x0, xs):
    N = len(u_nodes)
    c = np.fft.fft(u_nodes) / N
    out = np.zeros(len(xs), dtype=complex)
    for kk in range(-N // 2 + 1, N // 2):
        out += c[kk % N] * np.exp(1j * kk * (xs - x0))
    out += c[N // 2] * np.cos(N / 2 * (xs - x0))
    return np.real(out)


errs = []
xs = np.linspace(0.0, 2 * np.pi, 20000, endpoint=False) + 1e-7
for N in (16, 32, 64, 128, 256):
    h = 2 * np.pi / N
    xn = (np.arange(N) + 0.5) * h
    v = interp(np.sign(np.sin(xn)), h / 2, xs)
    errs.append(np.max(np.abs(v - np.sign(np.sin(xs)))))
check("(iv-c) interpolation max error>0.9", min(errs) > 0.9, " ".join(f"{v:.3f}" for v in errs))

fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3), constrained_layout=True)
a = axes[0]
xx2 = np.linspace(-0.6, 0.9, 3000)
a.plot(xx2, np.where(xx2 > 0, 1.0, -1.0), color="0.6", lw=1, label="段差")
for m, sty in ((8, "--"), (32, "-")):
    S = sum(4 / np.pi * np.sin(j * xx2) / j for j in range(1, 2 * m, 2))
    a.plot(xx2, S, sty, lw=1, label=f"$K={2 * m - 1}$")
a.axhline(1.179, color="k", lw=0.6, ls=":")
a.set_ylim(-1.35, 1.75)
a.set_xlabel(r"$x$")
a.set_title("部分和（点線は 1.179）", fontsize=9)
a.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3)
a = axes[1]
a.loglog(2 * ms - 1, over, "o-", ms=3, label="最大値の行き過ぎ")
a.loglog(2 * ms - 1, l2g, "s-", ms=3, label=r"$L^2$ 誤差")
a.set_xlabel(r"波数の上限 $K$")
a.set_title("誤差と $K$", fontsize=9)
a.legend(frameon=False, fontsize=8)
save(fig, "ch07_gibbs.pdf")

print(f"{sum(results)}/{len(results)} passed, {time.time() - T0:.1f}s")
sys.exit(0 if all(results) else 1)
