"""第2章の数値実験と図。

(1) 図（乱数を使わない）：ch02_basins.pdf（a=b=2, n=4 の吸引域）、
    ch02_bif.pdf（分岐図と、(a,b) 平面の安定な平衡点の数。数値）。
(2) 乱数の実験：状態が移る時刻の分布を2つの仕組みで比べる（ch02_times.pdf）。

== 実験の計画（実行の前に固定した） ==
A（分岐で状態が消える）: dX = (X - X^3 + kappa t) dt + sqrt(eps) dW, X0=-1, kappa=0.005, eps=0.001。
B（雑音で移る）        : dX = (X - X^3) dt + sqrt(eps) dW,       X0=-1, eps=0.15。
移る時刻 tau_tr は X が初めて 0.5 以上になる時刻。オイラー・丸山法、刻み dt=0.01 と 0.005。
シード 101, 202, 303（独立な3個）、各 N=4000 本。打ち切りの上限は t=4000。
合格の基準（どれか1つでも破れたら失敗）:
  C0  すべての道が t=4000 までに 0.5 に達する。
  C1  A の変動係数 < 0.2（全シード、全刻み）。
  C2  B の変動係数が 0.9 と 1.1 の間（全シード、全刻み）。
  C3  B の標本平均と、平均初到達時刻の積分公式（数値積分）の値との差が、
      3 x 標準誤差 + 公式の値の 2% 以内（全シード、全刻み）。
  C4  B の tau_tr/標本平均 と平均1の指数分布とのコルモゴロフ距離 < 0.04。
  C5  3シードをまとめた平均の、dt=0.01 と 0.005 の差が、
      3 x（差の標準誤差）+ 0.01 x 平均 以内（A, B とも）。
"""
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                     "axes.unicode_minus": False, "mathtext.fontset": "cm"})

N4 = 4


def h(x):
    x4 = x * x
    x4 = x4 * x4
    return x4 / (1 + x4)


def dh(x):
    x2 = x * x
    d = 1 + x2 * x2
    return N4 * x2 * x / (d * d)


def vel(u, v, a, b):
    return a * h(u) + b * (1 - h(v)) - u, a * h(v) + b * (1 - h(u)) - v


def equilibria(a, b, N=30):
    """格子点から出発するニュートン法で平衡点を探す（数値。漏れがないことの証明ではない）。"""
    g = np.linspace(1e-4, a + b + 0.2, N)
    U, V = np.meshgrid(g, g)
    u, v = U.ravel().copy(), V.ravel().copy()
    for _ in range(60):
        f, gg = vel(u, v, a, b)
        j11, j12 = a * dh(u) - 1, -b * dh(v)
        j21, j22 = -b * dh(u), a * dh(v) - 1
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        su = (j22 * f - j12 * gg) / det
        sv = (j11 * gg - j21 * f) / det
        u = np.clip(u - np.clip(su, -0.3, 0.3), 0, 50)
        v = np.clip(v - np.clip(sv, -0.3, 0.3), 0, 50)
    f, gg = vel(u, v, a, b)
    ok = np.abs(f) + np.abs(gg) < 1e-10
    pts = []
    for x, y in zip(u[ok], v[ok]):
        if not any(abs(x - p) + abs(y - q) < 1e-4 for p, q, _ in pts):
            J = np.array([[a * dh(x) - 1, -b * dh(y)], [-b * dh(x), a * dh(y) - 1]])
            pts.append((float(x), float(y), bool(np.all(np.linalg.eigvals(J).real < 0))))
    return pts


def rk4(u, v, a, b, dt, sign=1.0):
    def F(p, q):
        f, g = vel(np.maximum(p, 0), np.maximum(q, 0), a, b)
        return sign * f, sign * g
    k1 = F(u, v)
    k2 = F(u + dt / 2 * k1[0], v + dt / 2 * k1[1])
    k3 = F(u + dt / 2 * k2[0], v + dt / 2 * k2[1])
    k4 = F(u + dt * k3[0], v + dt * k3[1])
    return (u + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def fig_basins():
    a = b = 2.0
    eq = equilibria(a, b)
    assert len(eq) == 5
    stable = sorted([(x, y) for x, y, s in eq if s])
    saddle = [(x, y) for x, y, s in eq if not s]
    g = np.linspace(0, 4.6, 321)
    U, V = np.meshgrid(g, g)
    u, v = U.copy(), V.copy()
    for _ in range(400):
        u, v = rk4(u, v, a, b, 0.1)
    dist = np.stack([np.hypot(u - p, v - q) for p, q in stable])
    lab = np.argmin(dist, axis=0)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(U, V, lab, cmap=ListedColormap(["#d5e8d4", "#dae8fc", "#f8cecc"]),
                  shading="auto", rasterized=True)
    gs = np.linspace(0, 4.6, 24)
    P, Q = np.meshgrid(gs, gs)
    f, gg = vel(P, Q, a, b)
    ax.streamplot(P, Q, f, gg, color="0.55", linewidth=0.5, density=0.9, arrowsize=0.7)
    ax.plot([0, 4.6], [0, 4.6], ls=":", color="0.3", lw=0.8)
    # 鞍点の安定集合：安定な固有方向 (h'(v), h'(u)) から時間を逆にたどる
    for x, y in saddle:
        for s in (+1, -1):
            d = np.array([dh(y), dh(x)])
            d /= np.linalg.norm(d)
            p, q = x + s * 1e-4 * d[0], y + s * 1e-4 * d[1]
            path = [(x, y)]
            for _ in range(20000):
                p, q = rk4(p, q, a, b, 0.002, sign=-1.0)
                if not (0 <= p <= 4.6 and 0 <= q <= 4.6):
                    break
                path.append((float(p), float(q)))
            path = np.array(path)
            ax.plot(path[:, 0], path[:, 1], color="black", lw=1.4)
    for p, q in stable:
        ax.plot(p, q, "o", ms=7, color="black")
    for p, q in saddle:
        ax.plot(p, q, "o", ms=7, mfc="white", mec="black")
    ax.annotate("前駆状態", (2, 2), (2.25, 2.55), arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("分化状態 A", (stable[2][0], stable[2][1]), (3.0, 0.45),
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("分化状態 B", (stable[0][0], stable[0][1]), (1.25, 4.3),
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_xlim(-0.18, 4.6)
    ax.set_ylim(-0.18, 4.6)
    ax.set_xlabel(r"$u=x_1/S$")
    ax.set_ylabel(r"$v=x_2/S$")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_basins.pdf", dpi=200)
    plt.close(fig)


def phi_roots(m):
    d = np.linspace(1e-6, m - 1e-9, 20001)
    f = m * (h(m + d) - h(m - d)) - d
    idx = np.where(np.sign(f[1:]) != np.sign(f[:-1]))[0]
    return [brentq(lambda z: m * (h(m + z) - h(m - z)) - z, d[i], d[i + 1]) for i in idx]


def fig_bif():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for m in np.linspace(0.3, 3.0, 541):
        st0 = 2 * m * dh(m) - 1 < 0
        ax.plot(m, 0, ".", ms=1.2, color="black" if st0 else "#c0504d")
        for d in phi_roots(m):
            st = m * (dh(m + d) + dh(m - d)) - 1 < 0
            ax.plot([m, m], [d, -d], ".", ms=1.2, color="black" if st else "#c0504d")
    for mc in (np.sqrt(np.sqrt(2) - 1), np.sqrt(np.sqrt(2) + 1)):
        ax.axvline(mc, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel(r"$m=a=b$")
    ax.set_ylabel(r"$d=(u-v)/2$")
    ax.set_title("黒：安定、赤：不安定", fontsize=8)
    avals = np.linspace(0.05, 4.0, 80)
    bvals = np.linspace(0.05, 4.0, 80)
    args = [(a, b) for b in bvals for a in avals]
    with ProcessPoolExecutor(max_workers=8) as ex:
        counts = list(ex.map(count_stable, args, chunksize=80))
    Z = np.array(counts).reshape(80, 80)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(["#eeeeee", "#f8cecc", "#82b366", "#9673a6"])
    im = ax2.pcolormesh(avals, bvals, Z, cmap=cmap, norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], 4),
                        shading="auto", rasterized=True)
    fig.colorbar(im, ax=ax2, ticks=[1, 2, 3, 4], label="安定な平衡点の数")
    ax2.plot(2, 2, "k*", ms=8)
    ax2.plot([0.05, 4], [0.05, 4], color="black", lw=0.6, ls=":")
    ax2.set_xlabel(r"$a=\alpha/(kS)$")
    ax2.set_ylabel(r"$b=\beta/(kS)$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_bif.pdf", dpi=200)
    plt.close(fig)
    print("counts of stable equilibria found on the grid:", sorted(set(counts)))


def count_stable(ab):
    return sum(s for *_, s in equilibria(*ab, N=24))


# ---------- 乱数の実験 ----------
R_RAMP, EPS_A, EPS_B, LEVEL, TMAX, NPATH = 0.005, 0.001, 0.15, 0.5, 4000.0, 4000
SEEDS = (101, 202, 303)
DTS = (0.01, 0.005)


def passage(job):
    kind, seed, dt = job
    rng = np.random.default_rng(seed)
    eps, r = (EPS_A, R_RAMP) if kind == "A" else (EPS_B, 0.0)
    x = np.full(NPATH, -1.0)
    ids = np.arange(NPATH)
    tau = np.full(NPATH, np.nan)
    sd = np.sqrt(eps * dt)
    step = 0
    while ids.size and step * dt < TMAX:
        x += (x - x * x * x + r * step * dt) * dt + sd * rng.standard_normal(ids.size)
        step += 1
        hit = x >= LEVEL
        if hit.any():
            tau[ids[hit]] = step * dt
            keep = ~hit
            x, ids = x[keep], ids[keep]
    return tau


def exact_mfpt():
    U = lambda z: z**4 / 4 - z**2 / 2
    e = EPS_B
    inner = lambda y: quad(lambda z: np.exp(-2 * U(z) / e), -np.inf, y)[0]
    return 2 / e * quad(lambda y: np.exp(2 * U(y) / e) * inner(y), -1, LEVEL)[0]


def experiment():
    jobs = [(k, s, dt) for k in "AB" for s in SEEDS for dt in DTS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = dict(zip(jobs, ex.map(passage, jobs)))
    T = exact_mfpt()
    print(f"exact mean first passage (B): {T:.2f}")
    fails = []
    for job, tau in res.items():
        k, s, dt = job
        if np.isnan(tau).any():
            fails.append(f"C0 {job}")
            continue
        mean, sd = tau.mean(), tau.std(ddof=1)
        se, cv = sd / np.sqrt(tau.size), sd / mean
        line = f"{k} seed={s} dt={dt}: mean={mean:.2f} se={se:.2f} cv={cv:.3f} min={tau.min():.1f}"
        if k == "A":
            if not cv < 0.2:
                fails.append(f"C1 {job}")
        else:
            z = np.sort(tau / mean)
            F = 1 - np.exp(-z)
            i = np.arange(1, z.size + 1)
            ks = max(np.max(i / z.size - F), np.max(F - (i - 1) / z.size))
            line += f" ks={ks:.4f}"
            if not 0.9 < cv < 1.1:
                fails.append(f"C2 {job}")
            if not abs(mean - T) <= 3 * se + 0.02 * T:
                fails.append(f"C3 {job}")
            if not ks < 0.04:
                fails.append(f"C4 {job}")
        print(line)
    for k in "AB":
        p = [np.concatenate([res[(k, s, dt)] for s in SEEDS]) for dt in DTS]
        diff = p[0].mean() - p[1].mean()
        se = np.sqrt(sum(x.var(ddof=1) / x.size for x in p))
        print(f"{k} pooled mean dt=0.01 {p[0].mean():.3f} / dt=0.005 {p[1].mean():.3f} "
              f"diff={diff:.3f} se={se:.3f} cv={p[1].std(ddof=1) / p[1].mean():.3f}")
        if not abs(diff) <= 3 * se + 0.01 * p[1].mean():
            fails.append(f"C5 {k}")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for ax, k, title in zip(axes, "AB", ["A：分岐で左の状態が消える", "B：雑音で山を越える"]):
        tau = np.concatenate([res[(k, s, 0.005)] for s in SEEDS])
        ax.hist(tau / tau.mean(), bins=np.linspace(0, 5, 101), density=True, color="#6c8ebf")
        if k == "B":
            z = np.linspace(0, 5, 200)
            ax.plot(z, np.exp(-z), color="black", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$\tau_{\mathrm{tr}}/$標本平均")
    axes[0].set_ylabel("密度")
    fig.tight_layout()
    fig.savefig(FIGS / "ch02_times.pdf")
    plt.close(fig)
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("all criteria C0-C5 passed")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    for f in (fig_basins, fig_bif, experiment):
        t0 = time.time()
        f()
        print(f"{f.__name__}: {time.time() - t0:.0f} s", flush=True)
