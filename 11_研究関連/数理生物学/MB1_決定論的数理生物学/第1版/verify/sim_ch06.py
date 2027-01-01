"""MB1 第6章の数値実験と図（figs/ch06_toggle.pdf, figs/ch06_rep.pdf）。乱数は使わない。

方法: 4次のルンゲ・クッタ法、固定刻み。刻みを半分にした結果との差で離散化の誤差を示す。
理論値: トグルの平衡点は G(u)=F(F(u))-u の零点（定理 thm:06-bi）。
        リプレッシレーターの境目は alpha_H = 3*2^(1/3)（n=3）、6変数（r=1, n=3）は q_c=4/3。
合否の基準（実行の前に固定。以後変えない）:
  (T1) n=2,3、alpha を分岐点から 0.05 以上離して、(alpha,0) と (0,alpha) から t=600 まで積分した
       u と理論の零点（最大と最小）の差が 1e-6 以下。
  (T2) (T1) の結果と、刻みを半分 (0.05 -> 0.025) にした結果の差が 1e-6 以下。
  (R1) たんぱく質だけ n=3: alpha=0.8*alpha_H で t∈[300,400] の x1 の振れ幅が 1e-3 以下、
       alpha=1.3*alpha_H で 0.1 以上。
  (R2) alpha=1.3*alpha_H の振れ幅が、刻み 0.02 と 0.01 で相対差 1e-3 以下。
  (R3) alpha=2.5, n=3: たんぱく質だけ（alpha_H≈3.78 より小さい）は振れ幅 1e-3 以下、
       mRNA 込み r=1（境目 alpha≈1.67）は 0.1 以上。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"


def rk4(f, y, h, nstep, keep_from=None):
    out = []
    for i in range(nstep):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if keep_from is not None and (i + 1) * h >= keep_from:
            out.append(y.copy())
    return (y, np.array(out)) if keep_from is not None else (y, None)


def toggle_limit(n, alphas, h):
    a = np.concatenate([alphas, alphas])
    zero = np.zeros_like(alphas)
    y0 = np.array([np.concatenate([alphas, zero]), np.concatenate([zero, alphas])])
    f = lambda y: np.array([a / (1 + y[1] ** n), a / (1 + y[0] ** n)]) - y
    y, _ = rk4(f, y0, h, int(round(600 / h)))
    m = len(alphas)
    return y[0, :m], y[0, m:]


def theory(n, a):
    F = lambda v: a / (1 + v**n)
    u = np.linspace(0, a * 1.0001, 4001)
    G = F(F(u)) - u
    idx = np.nonzero(np.sign(G[1:]) != np.sign(G[:-1]))[0]
    return [u[i] - G[i] * (u[i + 1] - u[i]) / (G[i + 1] - G[i]) for i in idx]


def ac(n):
    return n / (n - 1) * (n - 1) ** (-1 / n)


def toggle_job(n):
    alphas = np.linspace(0.3, 4.0, 38)
    alphas = alphas[np.abs(alphas - ac(n)) >= 0.05]
    hi, lo = toggle_limit(n, alphas, 0.05)
    hi2, lo2 = toggle_limit(n, alphas, 0.025)
    ref = [theory(n, a) for a in alphas]
    refh = np.array([r[-1] for r in ref])
    refl = np.array([r[0] for r in ref])
    # 二分法で零点の精度を上げる
    for arr in (refh, refl):
        for k, a in enumerate(alphas):
            x = arr[k]
            F = lambda v: a / (1 + v**n)
            for _ in range(8):
                G = F(F(x)) - x
                d = (F(F(x + 1e-6)) - F(F(x - 1e-6))) / 2e-6 - 1
                x -= G / d
            arr[k] = x
    e1 = max(np.max(np.abs(hi - refh)), np.max(np.abs(lo - refl)))
    e2 = max(np.max(np.abs(hi - hi2)), np.max(np.abs(lo - lo2)))
    return n, alphas, hi, lo, e1, e2


def rep3(alpha, n):
    return lambda y: alpha / (1 + y[[2, 0, 1]] ** n) - y


def rep6(alpha, n, r):
    def f(y):
        m, p = y[:3], y[3:]
        return np.concatenate([alpha / (1 + p[[2, 0, 1]] ** n) - m, r * (m - p)])
    return f


def series(kind, alpha, h, tmax=400, keep=0):
    if kind == 3:
        f, y0 = rep3(alpha, 3), np.array([0.2, 0.4, 0.9])
    else:
        f, y0 = rep6(alpha, 3, 1.0), np.array([0.2, 0.4, 0.9, 0.2, 0.4, 0.9])
    _, out = rk4(f, y0, h, int(round(tmax / h)), keep_from=keep)
    return out


def amp(args):
    kind, alpha, h = args
    out = series(kind, alpha, h, keep=300)
    x = out[:, 0] if kind == 3 else out[:, 3]
    return float(x.max() - x.min())


def main():
    print("numpy", np.__version__, "matplotlib", matplotlib.__version__, sys.version.split()[0])
    FIG.mkdir(exist_ok=True)
    aH = 3 * 2 ** (1 / 3)
    jobs = [(3, 0.8 * aH, 0.02), (3, 1.3 * aH, 0.02), (3, 1.3 * aH, 0.01), (3, 2.5, 0.02), (6, 2.5, 0.02)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        tf = list(ex.map(toggle_job, [2, 3]))
        amps = list(ex.map(amp, jobs))
    ok = True
    for n, alphas, hi, lo, e1, e2 in tf:
        print(f"toggle n={n}: {len(alphas)} alphas, |num-theory|={e1:.2e}, |h - h/2|={e2:.2e}")
        ok &= e1 <= 1e-6 and e2 <= 1e-6
    a_lo, a_hi, a_hi2, p3, p6 = amps
    print(f"rep amp: 0.8aH={a_lo:.2e}, 1.3aH={a_hi:.4f} (h/2: {a_hi2:.4f}), alpha=2.5 protein={p3:.2e}, mRNA={p6:.4f}")
    ok &= a_lo <= 1e-3 and a_hi >= 0.1 and abs(a_hi - a_hi2) / a_hi2 <= 1e-3 and p3 <= 1e-3 and p6 >= 0.1

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    for ax, (n, alphas, hi, lo, *_) in zip(axes, tf):
        a_c = ac(n)
        grid = np.linspace(0.3, 4, 500)
        sym = np.array([theory(n, a)[len(theory(n, a)) // 2] for a in grid])
        ax.plot(grid[grid <= a_c], sym[grid <= a_c], "k-")
        ax.plot(grid[grid >= a_c], sym[grid >= a_c], "k--")
        g2 = a_c + np.linspace(1e-4, np.sqrt(4 - a_c), 200) ** 2
        z = [theory(n, a) for a in g2]
        ax.plot(g2, [x[0] for x in z], "k-")
        ax.plot(g2, [x[-1] for x in z], "k-")
        ax.plot(alphas, hi, "o", ms=3, color="C0")
        ax.plot(alphas, lo, "s", ms=3, color="C3")
        ax.axvline(a_c, color="gray", ls=":")
        ax.set_title(f"$n={n}$")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel("$u$")
    fig.tight_layout()
    fig.savefig(FIG / "ch06_toggle.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.6), sharey=True)
    for ax, a in zip(axes, (3.0, 6.0)):
        out = series(3, a, 0.02, tmax=50)
        t = 0.02 * np.arange(1, len(out) + 1)
        ax.plot(t, out[:, 0], lw=1)
        ax.set_title(rf"$\alpha={a:g}$")
        ax.set_xlabel("$t$")
    axes[0].set_ylabel("$x_1$")
    fig.tight_layout()
    fig.savefig(FIG / "ch06_rep.pdf")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
