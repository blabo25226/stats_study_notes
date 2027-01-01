"""第6章の数値実験と図（乱数は使わないので、種はない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
格子はセル（幅 dx、中心 x_j）。数値解はセル平均。lambda = dt/dx、c = a dt/dx、r = D dt/dx^2。
バーガース f(u)=u^2/2：区間 [-1,2]、左の外側の値 uL、右の外側の値 uR、段差は x=0（セルの面）。
  lambda=0.5、T=1、dx=1/50, 1/100, 1/200, 1/400。ゴドゥノフ流束とラックス・フリードリヒス流束。
段差の位置 X の測り方（先に決める）：左から見て初めて値が (uL+uR)/2 以下になる所を、
  隣り合う2つのセル中心の値の線形補間で求める。

(i)  総量（uL=1, uR=0、両方の流束、4つの格子）
     (a) |dx sum U(T) - dx sum U(0) - 端の流束の時間の和| < 1e-12。
     (b) |dx sum U(T) - dx sum U(0) - 0.5| < 1e-8。
(ii) 非負性（移流拡散、周期 [0,1]、dx=0.01、a=1、200歩、初期値は [0.2,0.3] で 1 の四角）
     中心差分 D=0.01, dt=0.003（P=1, r=0.3, c=0.3）と、風上 D=0.002, dt=0.005（P=5, r=0.1, c=0.5）で、
     全ての歩の最小値 >= -1e-14、総量の変化 < 1e-12。
(iii) 衝撃波の速さ：uL=1, uR=0 で |X(1) - 0.5| <= 2 dx（両方の流束、4つの格子）。
(iv) 流束制限（minmod、ファン・レール、スーパービー）。周期 [0,1]、a=1、dx=1/200、c=0.5、T=1。
     初期値は滑らかな山 exp(-100(x-0.5)^2) と、[0.25,0.75] で 1 の四角い波。
     全ての歩で max <= 初期の max + 1e-12、min >= 初期の min - 1e-12、
     総変動（周期）が前の歩より 1e-12 を超えて増えない。
(v)  負の対照（下のとおりに「悪いことが起こる」のが合格）
     (a) 非保存形 U - lambda U (U - U_左)：uR=0 で |X(1)| <= dx（4つの格子）。
         uR=0.2 で |X(1) - 0.6| >= 0.05（dx=1/400）。同じ設定のゴドゥノフは |X(1) - 0.6| <= 2 dx。
     (b) ラックス・ウェンドロフで四角い波（J=200, c=0.5, T=1）：max > 1.05 かつ min < -0.05。
     (c) 中心差分の移流拡散 D=0.002, dt=0.002（P=5, r=0.04, c=0.2）：1歩後の最小値 < -0.05。
     (d) 流束 F = (f(uL)+f(uR))/2 - |s|(uR-uL)/2 で uL=-1, uR=1（区間[-1,1]、dx=1/100、
         lambda=0.5、T=0.5）：max|U(T)-U(0)| < 1e-14。同じ初期値のゴドゥノフは、扇形の解
         （セル平均）との L1 誤差 < 0.1。
(vi) L1 誤差の次数（格子 N=100,200,400,800 の4点を両対数で最小2乗。誤差は厳密な解のセル平均との差）
     移流 a=1、周期 [0,1]、c=0.5、T=1。
     滑らか sin(2 pi x)：風上 [0.85,1.15]、LW [1.85,2.15]、minmod [1.5,2.3]、
       ファン・レール [1.7,2.4]、スーパービー [1.3,2.3]。
     四角い波：風上 [0.40,0.60]、LW [0.57,0.77]、minmod [0.57,0.80]、ファン・レール [0.65,0.90]、
       スーパービー [0.80,1.20]。
     四角い波の最大値の誤差は、どの方法でも E(800) >= 0.7 E(100)。
     バーガースの衝撃波（uL=1, uR=0、区間[-1,2]、dx=1/50..1/400、ゴドゥノフ）：[0.85,1.15]。
失敗の条件：上のどれか1つでも満たさなければ FAIL と表示し、非0で終わる。基準は変えない。
図（合否に入れない）：figs/ch06_first.pdf, ch06_square.pdf, ch06_order.pdf。
"""
import math
import pathlib
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy
from scipy.special import erf

T0 = time.time()
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})
results = []


def check(name, ok, detail):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def save(fig, name):
    fig.savefig(FIGS / name, metadata={"CreationDate": None})
    plt.close(fig)


def f(u):
    return 0.5 * u * u


def godunov(a, b):
    # 凸な f=u^2/2：a<=b なら [a,b] の最小、a>b なら端の大きい方
    mn = np.where(a >= 0, f(a), np.where(b <= 0, f(b), 0.0))
    mx = np.maximum(f(a), f(b))
    return np.where(a <= b, mn, mx)


def lxf(lam):
    return lambda a, b: 0.5 * (f(a) + f(b)) - (b - a) / (2 * lam)


def murman(a, b):
    s = 0.5 * (a + b)
    return 0.5 * (f(a) + f(b)) - 0.5 * np.abs(s) * (b - a)


def burgers(flux, dx, uL, uR, T=1.0, lam=0.5, x0=-1.0, x1=2.0):
    N = round((x1 - x0) / dx)
    x = x0 + (np.arange(N) + 0.5) * dx
    u = np.where(x < 0, uL, uR).astype(float)
    u0 = u.copy()
    n = round(T / (lam * dx))
    boundary = 0.0
    for _ in range(n):
        g = np.concatenate(([uL], u, [uR]))
        F = flux(g[:-1], g[1:])
        u = u - lam * (F[1:] - F[:-1])
        boundary += lam * dx * (F[0] - F[-1])
    return x, u0, u, boundary


def noncons(dx, uL, uR, T=1.0, lam=0.5, x0=-1.0, x1=2.0):
    N = round((x1 - x0) / dx)
    x = x0 + (np.arange(N) + 0.5) * dx
    u = np.where(x < 0, uL, uR).astype(float)
    for _ in range(round(T / (lam * dx))):
        left = np.concatenate(([uL], u[:-1]))
        u = u - lam * u * (u - left)
    return x, u


def position(x, u, level):
    i = int(np.argmax(u <= level))
    return x[i - 1] + (u[i - 1] - level) / (u[i - 1] - u[i]) * (x[i] - x[i - 1])


# ---------- (i)(iii) ----------
dxs = [1 / 50, 1 / 100, 1 / 200, 1 / 400]
godL1 = []
for dx in dxs:
    for name, fl in (("godunov", godunov), ("LF", lxf(0.5))):
        x, u0, u, bd = burgers(fl, dx, 1.0, 0.0)
        dm = dx * (u.sum() - u0.sum())
        check(f"(i) {name} dx={dx:.4g}", abs(dm - bd) < 1e-12 and abs(dm - 0.5) < 1e-8,
              f"dm-bd={dm-bd:.1e} dm-0.5={dm-0.5:.1e}")
        X = position(x, u, 0.5)
        check(f"(iii) {name} dx={dx:.4g}", abs(X - 0.5) <= 2 * dx, f"X={X:.5f} |X-0.5|/dx={abs(X-0.5)/dx:.3f}")
        if name == "godunov":
            exact = np.clip((0.5 - (x - dx / 2)) / dx, 0, 1)
            godL1.append(dx * np.abs(u - exact).sum())

# ---------- (ii)(v-c) ----------
J = 100
dx = 1 / J
xc = (np.arange(J) + 0.5) * dx
pulse = ((xc > 0.2) & (xc < 0.3)).astype(float)


def ad_step(u, a, D, dt, kind):
    up = np.roll(u, -1)
    adv = a * (u + up) / 2 if kind == "central" else a * u
    F = adv - D * (up - u) / dx  # 面 j+1/2
    return u - dt / dx * (F - np.roll(F, 1))


for kind, D, dt in (("central", 0.01, 0.003), ("upwind", 0.002, 0.005)):
    u = pulse.copy()
    mins = []
    for _ in range(200):
        u = ad_step(u, 1.0, D, dt, kind)
        mins.append(u.min())
    dm = dx * (u.sum() - pulse.sum())
    check(f"(ii) {kind}", min(mins) >= -1e-14 and abs(dm) < 1e-12, f"min={min(mins):.2e} dm={dm:.1e}")
u1 = ad_step(pulse, 1.0, 0.002, 0.002, "central")
check("(v-c) central P=5", u1.min() < -0.05, f"min={u1.min():.4f}")


# ---------- 移流（周期）と流束制限 ----------
def phi_up(r):
    return np.zeros_like(r)


def phi_lw(r):
    return np.ones_like(r)


def phi_minmod(r):
    return np.maximum(0, np.minimum(1, r))


def phi_vl(r):
    return (r + np.abs(r)) / (1 + np.abs(r))


def phi_sb(r):
    return np.maximum.reduce([np.zeros_like(r), np.minimum(2 * r, 1), np.minimum(r, 2)])


def step_lim(u, c, phi):
    d = np.roll(u, -1) - u            # Delta_{j+1/2}
    dm = np.roll(d, 1)                # Delta_{j-1/2}
    safe = np.where(d == 0, 1.0, d)
    r = np.where(d == 0, 0.0, dm / safe)
    flux = u + 0.5 * (1 - c) * phi(r) * d   # F/a
    return u - c * (flux - np.roll(flux, 1))


LIMS = {"minmod": phi_minmod, "van Leer": phi_vl, "superbee": phi_sb}
SCHEMES = {"upwind": phi_up, "LW": phi_lw, **LIMS}


def cells(J):
    dx = 1 / J
    return np.arange(J) * dx, dx  # 左の面


def avg_sin(J, shift):
    xl, dx = cells(J)
    return (np.cos(2 * np.pi * (xl - shift)) - np.cos(2 * np.pi * (xl + dx - shift))) / (2 * np.pi * dx)


def avg_square(J, shift):
    xl, dx = cells(J)
    tot = np.zeros(J)
    for k in (-2, -1, 0, 1, 2):
        lo, hi = 0.25 + shift + k, 0.75 + shift + k
        tot += np.clip(np.minimum(xl + dx, hi) - np.maximum(xl, lo), 0, None) / dx
    return tot


def avg_hump(J):
    xl, dx = cells(J)
    return math.sqrt(math.pi) / 20 * (erf(10 * (xl + dx - 0.5)) - erf(10 * (xl - 0.5))) / dx


def tv(u):
    return np.abs(np.roll(u, -1) - u).sum()


for iname, u0 in (("hump", avg_hump(200)), ("square", avg_square(200, 0.0))):
    for name, phi in LIMS.items():
        u = u0.copy()
        t = tv(u)
        worst = [0.0, 0.0, 0.0]
        for _ in range(400):
            u = step_lim(u, 0.5, phi)
            t2 = tv(u)
            worst = [max(worst[0], u.max() - u0.max()), max(worst[1], u0.min() - u.min()), max(worst[2], t2 - t)]
            t = t2
        check(f"(iv) {iname} {name}", max(worst) <= 1e-12,
              f"over={worst[0]:.1e} under={worst[1]:.1e} dTV={worst[2]:.1e}")

u = avg_square(200, 0.0)
for _ in range(400):
    u = step_lim(u, 0.5, phi_lw)
check("(v-b) LW square", u.max() > 1.05 and u.min() < -0.05, f"max={u.max():.4f} min={u.min():.4f}")

# ---------- (v-a)(v-d) ----------
for dx in dxs:
    x, u = noncons(dx, 1.0, 0.0)
    X = position(x, u, 0.5)
    check(f"(v-a) noncons uR=0 dx={dx:.4g}", abs(X) <= dx, f"X={X:.5f}")
noncons_pos = []
for dx in dxs:
    x, u = noncons(dx, 1.0, 0.2)
    noncons_pos.append(position(x, u, 0.6))
check("(v-a) noncons uR=0.2", abs(noncons_pos[-1] - 0.6) >= 0.05,
      "X=" + " ".join(f"{v:.4f}" for v in noncons_pos))
x, _, u, _ = burgers(godunov, 1 / 400, 1.0, 0.2)
X = position(x, u, 0.6)
check("(v-a) godunov uR=0.2", abs(X - 0.6) <= 2 / 400, f"X={X:.5f}")

dx = 1 / 100
x, u0, u, _ = burgers(murman, dx, -1.0, 1.0, T=0.5, x0=-1.0, x1=1.0)
check("(v-d) Murman stationary", np.abs(u - u0).max() < 1e-14, f"max={np.abs(u-u0).max():.1e}")
x, u0, u, _ = burgers(godunov, dx, -1.0, 1.0, T=0.5, x0=-1.0, x1=1.0)


def prim(z, t):  # 扇形の解の原始関数
    return np.where(z < -t, -z - t / 2, np.where(z > t, z - t / 2, z * z / (2 * t)))


exact = (prim(x + dx / 2, 0.5) - prim(x - dx / 2, 0.5)) / dx
e = dx * np.abs(u - exact).sum()
check("(v-d) godunov fan", e < 0.1, f"L1={e:.4f}")

# ---------- (vi) ----------
Ns = [100, 200, 400, 800]
bounds = {
    "sin": {"upwind": (0.85, 1.15), "LW": (1.85, 2.15), "minmod": (1.5, 2.3), "van Leer": (1.7, 2.4), "superbee": (1.3, 2.3)},
    "square": {"upwind": (0.40, 0.60), "LW": (0.57, 0.77), "minmod": (0.57, 0.80), "van Leer": (0.65, 0.90), "superbee": (0.80, 1.20)},
}
errs = {}
for prob, ini in (("sin", avg_sin), ("square", avg_square)):
    for name, phi in SCHEMES.items():
        l1, li = [], []
        for N in Ns:
            u = ini(N, 0.0)
            for _ in range(2 * N):
                u = step_lim(u, 0.5, phi)
            d = np.abs(u - ini(N, 1.0))
            l1.append(d.sum() / N)
            li.append(d.max())
        errs[prob, name] = (l1, li)
        p = -np.polyfit(np.log(Ns), np.log(l1), 1)[0]
        lo, hi = bounds[prob][name]
        check(f"(vi) {prob} {name}", lo <= p <= hi,
              f"order={p:.3f} L1=" + " ".join(f"{v:.3e}" for v in l1) + " Linf=" + " ".join(f"{v:.3f}" for v in li))
        if prob == "square":
            check(f"(vi) Linf {name}", li[-1] >= 0.7 * li[0], f"ratio={li[-1]/li[0]:.3f}")
p = np.polyfit(np.log(dxs), np.log(godL1), 1)[0]
check("(vi) burgers godunov", 0.85 <= p <= 1.15, f"order={p:.3f} L1=" + " ".join(f"{v:.3e}" for v in godL1))

# ---------- 図 ----------
dx = 1 / 50
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
x, _, ug, _ = burgers(godunov, dx, 1.0, 0.0)
_, un = noncons(dx, 1.0, 0.0)
for a, (u, title, col) in zip(ax, ((ug, "保存形（ゴドゥノフ流束）", "C0"), (un, "非保存形", "C3"))):
    a.plot([-0.5, 0.5, 0.5, 1.2], [1, 1, 0, 0], "k--", lw=1, label="正しい解")
    a.plot(x, u, "o", ms=2.8, color=col, label="数値解")
    a.set_xlim(-0.5, 1.2)
    a.set_ylim(-0.1, 1.25)
    a.set_title(title, fontsize=9)
    a.set_xlabel("$x$")
    a.legend(loc="upper right", frameon=False, fontsize=8)
ax[0].set_ylabel("$u\\,(x,1)$")
fig.tight_layout()
save(fig, "ch06_first.pdf")

N = 200
x = (np.arange(N) + 0.5) / N
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.2), sharey=True)
for a, name, title in zip(ax, ("upwind", "LW", "superbee"), ("風上（1次）", "ラックス・ウェンドロフ", "流束制限（スーパービー）")):
    u = avg_square(N, 0.0)
    for _ in range(2 * N):
        u = step_lim(u, 0.5, SCHEMES[name])
    a.plot(x, avg_square(N, 1.0), "k--", lw=0.8)
    a.plot(x, u, color="C0", lw=1.3)
    a.set_title(title, fontsize=9)
    a.set_xlabel("$x$")
    a.set_ylim(-0.35, 1.4)
ax[0].set_ylabel("$u$")
fig.tight_layout()
save(fig, "ch06_square.pdf")

fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.9))
style = {"upwind": ("風上", "o-"), "LW": ("LW", "s-"), "minmod": ("minmod", "^-"),
         "van Leer": ("ファン・レール", "v-"), "superbee": ("スーパービー", "d-")}
for a, prob, title in zip(ax, ("sin", "square"), ("滑らかな波", "四角い波")):
    for name, (lab, st) in style.items():
        a.loglog(Ns, errs[prob, name][0], st, ms=3.5, lw=1, label=lab)
    a.set_title(title, fontsize=9)
    a.set_xlabel("セルの数 $N$")
    a.set_xticks(Ns, [str(n) for n in Ns])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_ylabel("$L^1$ 誤差")
h, lab = ax[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.09, 1, 1))
save(fig, "ch06_order.pdf")

print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__,
      "matplotlib", matplotlib.__version__)
print(f"{sum(results)}/{len(results)} PASS, {time.time()-T0:.1f}s")
sys.exit(0 if all(results) else 1)
