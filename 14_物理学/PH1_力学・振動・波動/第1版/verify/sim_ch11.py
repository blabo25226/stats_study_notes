"""第11章の数値実験と図。

使い方: python verify/sim_ch11.py   （不合格なら非0で終了）

以下の (A)(B) の基準は、実行する前に書いた。

(A) 差分法（決定論）。phi(x) = sin^3(pi x) exp(-20 (x-0.4)^2)、psi = 0、L = c = 1。
    - C = 0.5、J = 200, 400, 800、時刻 0.7 の最大誤差の次数が 2 から 0.2 以内。
    - C = 1、J = 200、時刻 0.7 の最大誤差が 1e-12 以下。
    - C = 1.02、J = 200、400ステップ以内に最大値が 1e3 を超える。
(B) 向きを変える粒子（乱数あり）。c = lambda = 1、シード 20261225、道の本数 N = 400000。
    時刻 t = 1, 3 で次の3つを理論値と比べる（6個の比較）。
      E[cos X_t] = (1+t) e^{-t}（f = cos の電信方程式の解）、
      E[X_t^2] = t - (1 - e^{-2t})/2、 P(一度も反転しない) = e^{-t}。
    合格の条件は、|推定値 - 理論値| <= z SE（z は両側確率 0.005/6）かつ SE <= 0.02 |理論値|。
(C) 離散エネルギー（決定論）。(C) は、(A)(B) を一度実行した後で、図と一緒に加えた。
    E^{n+1/2} = (dx/2) sum ((u^{n+1}-u^n)/dt)^2 + (dx/2) sum (D u^{n+1})(D u^n)。
    J = 200、C = 0.5 と 1、時刻 4（2周期）まで、相対変化の最大が 1e-10 以下。
(D) 角のある初期値（決定論）。(D) は独立検証の指摘を受けて後で加えた。値を一度見た後の基準である。
    高さ 1、頂点 x = 0.4 の三角形、psi = 0。時刻 0.7。
    - C = 0.5、J = 200, 400, 800 の最大誤差の次数が 0.5 以上 1.0 以下。
    - C = 1、同じ J で最大誤差が 1e-12 以下。
"""
import pathlib
import sys

import numpy as np
from scipy.stats import norm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
SEED = 20261225
N_PATHS = 400_000
ok = True


def check(cond, msg):
    global ok
    print(("OK " if cond else "NG ") + msg)
    ok = ok and bool(cond)


def phi(x):
    """奇の周期2拡張"""
    y = np.mod(x + 1.0, 2.0) - 1.0
    a = np.abs(y)
    return np.sign(y) * np.sin(np.pi * a) ** 3 * np.exp(-20 * (a - 0.4) ** 2)


def scheme(J, C, steps, record=False):
    x = np.linspace(0, 1, J + 1)
    dt = C / J
    u0 = phi(x)
    u0[0] = u0[-1] = 0
    # 最初の1歩：psi = 0 のときのテイラー展開（C = 1 では厳密）
    u1 = u0.copy()
    u1[1:-1] = u0[1:-1] + 0.5 * C**2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
    hist = [np.abs(u0).max(), np.abs(u1).max()]
    for _ in range(steps - 1):
        u2 = np.zeros_like(u1)
        u2[1:-1] = 2 * u1[1:-1] - u0[1:-1] + C**2 * (u1[2:] - 2 * u1[1:-1] + u1[:-2])
        u0, u1 = u1, u2
        if record:
            hist.append(np.abs(u1).max())
            if hist[-1] > 1e8:
                break
    exact = 0.5 * (phi(x + steps * dt) + phi(x - steps * dt))
    return np.abs(u1 - exact).max(), np.array(hist)


def part_a():
    Js = [200, 400, 800]
    errs = [scheme(J, 0.5, round(0.7 * J / 0.5))[0] for J in Js]
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    check(all(abs(p - 2) <= 0.2 for p in orders), f"C=0.5 errors {errs} orders {orders}")
    e1 = scheme(200, 1.0, 140)[0]
    check(e1 <= 1e-12, f"C=1 error {e1:.2e}")
    _, hist = scheme(200, 1.02, 400, record=True)
    n_big = int(np.argmax(hist > 1e3)) if (hist > 1e3).any() else None
    ratio = (hist[-1] / hist[-11]) ** 0.1
    check(n_big is not None and n_big <= 400, f"C=1.02 exceeds 1e3 at step {n_big}, ratio/step {ratio:.3f}")
    return Js, errs, hist


def triangle(x):
    """奇の周期2拡張（高さ1、頂点0.4の三角形）"""
    y = np.mod(x + 1.0, 2.0) - 1.0
    a = np.abs(y)
    return np.sign(y) * np.where(a <= 0.4, a / 0.4, (1 - a) / 0.6)


def part_d():
    Js = [200, 400, 800]
    for C in (0.5, 1.0):
        errs = []
        for J in Js:
            x = np.linspace(0, 1, J + 1)
            u0 = triangle(x)
            u0[0] = u0[-1] = 0
            u1 = u0.copy()
            u1[1:-1] = u0[1:-1] + 0.5 * C**2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
            n = round(0.7 * J / C)
            for _ in range(n - 1):
                u2 = np.zeros_like(u1)
                u2[1:-1] = 2 * u1[1:-1] - u0[1:-1] + C**2 * (u1[2:] - 2 * u1[1:-1] + u1[:-2])
                u0, u1 = u1, u2
            t = n * C / J
            errs.append(np.abs(u1 - 0.5 * (triangle(x + t) + triangle(x - t))).max())
        txt = ", ".join(f"{e:.2e}" for e in errs)
        if C == 1.0:
            check(max(errs) <= 1e-12, f"corner C=1 errors {txt}")
        else:
            orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
            check(all(0.5 <= p <= 1.0 for p in orders),
                  f"corner C=0.5 errors {txt} orders {orders[0]:.2f}, {orders[1]:.2f}")


def energy_history(J, C, T=4.0):
    x = np.linspace(0, 1, J + 1)
    dx, dt = 1 / J, C / J
    u0 = phi(x)
    u0[0] = u0[-1] = 0
    u1 = u0.copy()
    u1[1:-1] = u0[1:-1] + 0.5 * C**2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
    out = []
    for _ in range(round(T / dt)):
        kin = 0.5 * dx * np.sum(((u1 - u0) / dt) ** 2)
        pot = 0.5 * dx * np.sum(np.diff(u1) / dx * (np.diff(u0) / dx))
        out.append(kin + pot)
        u2 = np.zeros_like(u1)
        u2[1:-1] = 2 * u1[1:-1] - u0[1:-1] + C**2 * (u1[2:] - 2 * u1[1:-1] + u1[:-2])
        u0, u1 = u1, u2
    E = np.array(out)
    return dt * (np.arange(len(E)) + 0.5), E / E[0] - 1


def part_c():
    res = {}
    for C in (0.5, 1.0):
        t, rel = energy_history(200, C)
        check(np.abs(rel).max() <= 1e-10, f"energy C={C:g}: max relative change {np.abs(rel).max():.2e}")
        res[C] = (t, rel)
    return res


def walk(rng, t, n, K=60, chunk=50_000):
    """X_t と反転回数 0 の判定（c = lambda = 1）"""
    X, noflip = [], []
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        T = np.cumsum(rng.exponential(1.0, size=(m, K)), axis=1)
        assert (T[:, -1] > t).all()
        edges = np.concatenate([np.zeros((m, 1)), np.minimum(T, t)], axis=1)
        lengths = np.diff(edges, axis=1)
        sign = (-1.0) ** np.arange(K)
        v0 = rng.choice([-1.0, 1.0], size=m)
        X.append(v0 * (lengths @ sign))
        noflip.append(T[:, 0] > t)
    return np.concatenate(X), np.concatenate(noflip)


def part_b():
    ss = np.random.SeedSequence(SEED).spawn(3)
    z = norm.ppf(1 - 0.005 / 6 / 2)
    data = {}
    for t, s in zip([1.0, 3.0, 10.0], ss):
        X, nf = walk(np.random.default_rng(s), t, N_PATHS)
        data[t] = (X, nf)
        if t == 10.0:
            continue  # 図にだけ使う
        for name, sample, m in [
            ("E cos X", np.cos(X), (1 + t) * np.exp(-t)),
            ("E X^2", X**2, t - (1 - np.exp(-2 * t)) / 2),
            ("P no flip", nf.astype(float), np.exp(-t)),
        ]:
            mean, se = sample.mean(), sample.std(ddof=1) / np.sqrt(len(sample))
            check(abs(mean - m) <= z * se and se <= 0.02 * abs(m),
                  f"t={t} {name}: {mean:.5f} vs {m:.5f}, {(mean - m) / se:+.2f} SE, SE/m={se / m:.4f}")
    return data


def figures(a, data, energy):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": ["Yu Gothic", "MS Gothic"], "axes.unicode_minus": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for k, t in enumerate([1.0, 10.0]):
        atom = np.exp(-t) / 2
        ex = int(np.floor(np.log10(atom)))
        atom_txt = f"{atom:.2g}" if ex >= -2 else rf"{atom / 10**ex:.1f}\times10^{{{ex}}}"
        X, nf = data[t]
        cont = X[~nf]
        width = 2 * t / 60
        h, edges = np.histogram(cont, bins=60, range=(-t, t))
        ax[k].bar(edges[:-1], h / (len(X) * width), width=width, align="edge", color="#9bb7d9")
        xs = np.linspace(-max(t, 3.2 * np.sqrt(t)), max(t, 3.2 * np.sqrt(t)), 400)
        ax[k].plot(xs, norm.pdf(xs, 0, np.sqrt(t)), color="#c0392b", lw=1.3)
        for s in (-t, t):
            ax[k].axvline(s, color="k", lw=0.8, ls="--")
        ax[k].set_title(rf"$t={t:g}$、点質量（$\pm ct$の各点）$e^{{-t}}/2={atom_txt}$", fontsize=9)
        ax[k].set_xlabel(r"$x$")
    ax[0].set_ylabel("密度")
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_telegraph.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    Js, errs, hist = a
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4))
    ax = axs.ravel()
    dx = 1 / np.array(Js)
    ax[0].loglog(dx, errs, "o")
    ax[0].loglog(dx, errs[0] * (dx / dx[0]) ** 2, color="k", lw=0.8)
    ax[0].set_xticks(dx, [r"$1/200$", r"$1/400$", r"$1/800$"])
    ax[0].set_yticks(errs, [rf"${e / 10 ** np.floor(np.log10(e)):.1f}\times10^{{{int(np.floor(np.log10(e)))}}}$" for e in errs])
    ax[0].minorticks_off()
    ax[0].set_xlabel(r"$\Delta x$")
    ax[0].set_ylabel("最大誤差")
    th = np.linspace(0, np.pi, 200)
    for C, ls in [(0.5, ":"), (0.9, "--"), (1.0, "-")]:
        ax[1].plot(th, 2 * np.arcsin(np.minimum(C * np.sin(th / 2), 1)), ls=ls, label=rf"$C={C:g}$")
    ax[1].set_xlabel(r"$\theta$")
    ax[1].set_ylabel(r"$\omega\Delta t$")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].semilogy(hist, color="#c0392b")
    ax[2].set_xlabel("ステップ")
    ax[2].set_ylabel(r"$\max|u|$")
    for C, ls in [(0.5, "-"), (1.0, "--")]:
        t, rel = energy[C]
        ax[3].plot(t, rel, ls=ls, lw=0.9, label=rf"$C={C:g}$")
    ax[3].set_xlabel(r"$t$")
    ax[3].set_ylabel(r"$E^{n+1/2}/E^{1/2}-1$")
    ax[3].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch11_scheme.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    print("python", sys.version.split()[0], "numpy", np.__version__, "matplotlib", matplotlib.__version__)
    a = part_a()
    part_d()
    data = part_b()
    figures(a, data, part_c())
    sys.exit(0 if ok else 1)
