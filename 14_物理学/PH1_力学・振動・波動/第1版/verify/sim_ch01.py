"""第1章の数値実験（乱数は使わない）と、本文に載せる2枚の図を作る。

使い方: python verify/sim_ch01.py   （合否の基準を外れたら AssertionError で非0終了）

実験: eps*x'' + x' + x = 0, x(0)=1, x'(0)=0
  E1  max_t |x(t)-exp(-t)| は eps に比例する（命題の主張は O(eps) の上界）
  E2  陽的オイラー法の誤差は刻み幅 h に比例する（理論次数1）
  E3  陽的オイラー法は h < 2/|lam_-|（約 2*eps）を超えると発散する

合否の基準（結果を見る前に固定）:
  E1, E2: 隣り合う2点から求めた次数と理論次数 1 との差が 0.2 以内
  E3: h=0.015 では |x|<=2 のまま、h=0.025 では t=5 までに |x| が 1e6 を超える
これとは別に、本文に載せた数値（表と文中）が計算値を丸めたものと一致することも確かめる。
本文では、この x、刻み幅 h を y、Δτ と書く。
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
ORDER_TOL = 0.2
EPS_LIST = [0.1, 0.05, 0.025, 0.0125]
H_LIST = [0.004, 0.002, 0.001, 0.0005]
EPS_E = 0.01
T_END = 5.0


def exact(t, eps, beta=0.0):
    """特性根による厳密解。(x, x') を返す。"""
    r = math.sqrt(1 - 4 * eps)
    lp, lm = (-1 + r) / (2 * eps), (-1 - r) / (2 * eps)
    cm = (lp - beta) / (lp - lm)
    cp = 1 - cm
    a, b = np.exp(lp * t), np.exp(lm * t)
    return cp * a + cm * b, cp * lp * a + cm * lm * b


def euler(eps, h, t_end=T_END):
    n = round(t_end / h)
    x, v = 1.0, 0.0
    xs = np.empty(n + 1)
    xs[0] = x
    for i in range(n):
        x, v = x + h * v, v - h * (v + x) / eps
        xs[i + 1] = x
    return np.arange(n + 1) * h, xs


def near(value, printed, digits):
    """value を有効数字 digits 桁に丸めると printed になるか。"""
    assert math.isclose(float(f"{value:.{digits - 1}e}"), printed, rel_tol=1e-9), (value, printed)


def orders(hs, es):
    return [math.log(es[i] / es[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(hs) - 1)]


# Taylor (1950) 表1 の t [ms], R [m]
BLAST = np.array([
    (0.10, 11.1), (0.24, 19.9), (0.38, 25.4), (0.52, 28.8), (0.66, 31.9), (0.80, 34.2),
    (0.94, 36.3), (1.08, 38.9), (1.22, 41.0), (1.36, 42.8), (1.50, 44.4), (1.65, 46.0),
    (1.79, 46.9), (1.93, 48.7), (3.26, 59.0), (3.53, 61.1), (3.80, 62.9), (4.07, 64.3),
    (4.34, 65.6), (4.61, 67.3), (15.0, 106.5), (25.0, 130.0), (34.0, 145.0), (53.0, 175.0),
    (62.0, 185.0)])


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    t = np.linspace(0, 12, 1_200_001)
    e1 = [float(np.max(np.abs(exact(t, e)[0] - np.exp(-t)))) for e in EPS_LIST]
    o1 = orders(EPS_LIST, e1)
    print("E1 eps, max|x-e^-t|, ratio/eps:")
    for e, m in zip(EPS_LIST, e1):
        print(f"   {e:7.4f} {m:.5f} {m/e:.3f}")
    print("   orders", [f"{o:.3f}" for o in o1])

    e2 = []
    for h in H_LIST:
        tt, xs = euler(EPS_E, h)
        e2.append(float(np.max(np.abs(xs - exact(tt, EPS_E)[0]))))
    o2 = orders(H_LIST, e2)
    print("E2 h, error:", [(h, f"{e:.3e}") for h, e in zip(H_LIST, e2)], "orders", [f"{o:.3f}" for o in o2])

    lam_minus = -(1 + math.sqrt(1 - 4 * EPS_E)) / (2 * EPS_E)
    print(f"E3 limit h = {2/abs(lam_minus):.5f}")
    big_ok = np.max(np.abs(euler(EPS_E, 0.015)[1]))
    big_ng = np.max(np.abs(euler(EPS_E, 0.025)[1]))
    print(f"   h=0.015 max|x|={big_ok:.3f}   h=0.025 max|x|={big_ng:.3e}")

    lt, lr = np.log10(BLAST[:, 0] * 1e-3), np.log10(BLAST[:, 1])
    slope, icpt = np.polyfit(lt, lr, 1)
    fixed = float(np.mean(lr - 0.4 * lt))
    print(f"blast: free slope {slope:.4f}, fixed-slope constant 10^{fixed:.4f}={10**fixed:.1f} m/s^0.4")
    print(f"   rho*C^5 = {1.25*10**(5*fixed):.3e} J")
    ratio = BLAST[:, 1] / (10 ** fixed * (BLAST[:, 0] * 1e-3) ** 0.4)
    print(f"   R/line: first point {ratio[0]:.3f}, others {ratio[1:].min():.3f}..{ratio[1:].max():.3f}")
    # 本文: 最初の点だけ2割あまり下、残り(時刻は約260倍、R=20〜185 m)は4%以内
    near(slope, 0.406, 3)
    assert 0.20 < 1 - ratio[0] < 0.25 and np.max(np.abs(ratio[1:] - 1)) < 0.04
    near(BLAST[-1, 0] / BLAST[1, 0], 260, 2)
    # 本文の表の数値
    for e, m, p, q in zip(EPS_LIST, e1, [0.0709, 0.0401, 0.0218, 0.0115], [0.71, 0.80, 0.87, 0.92]):
        near(m, p, 3)
        near(m / e, q, 2)
    for o, p in zip(o1, [0.82, 0.88, 0.92]):
        near(o, p, 2)
    for m, p in zip(e2, [8.9e-4, 4.0e-4, 1.9e-4, 9.4e-5]):
        near(m, p, 2)
    for o, p in zip(o2, [1.16, 1.07, 1.02]):
        near(o, p, 3)
    near(2 / abs(lam_minus), 0.0202, 3)
    assert big_ng > 1e31

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    col = ["#B35C00", "#2E6B30", "#1F4E79"]
    sty = ["-.", "--", "-"]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    s = np.linspace(0, 2.0, 4001)
    for eps, c, ls in zip([0.15, 0.05, 0.01], col, sty):
        x, v = exact(s, eps)
        ax[0].plot(s, x, color=c, ls=ls, lw=1.3, label=rf"$\varepsilon={eps}$")
        ax[1].plot(s, v, color=c, ls=ls, lw=1.3)
    ax[0].plot(s, np.exp(-s), color="black", lw=0.9, ls=":", label=r"$e^{-\tau}$")
    ax[1].plot(s, -np.exp(-s), color="black", lw=0.9, ls=":")
    ax[0].set_xlabel(r"$\tau$"); ax[1].set_xlabel(r"$\tau$")
    ax[0].set_ylabel(r"$y(\tau)$"); ax[1].set_ylabel(r"$y'(\tau)$")
    ax[0].set_ylim(0, 1.05); ax[1].set_ylim(-1.05, 0.05)
    ax[0].legend(frameon=False)
    ax[1].annotate(r"$-e^{-\tau}$", (0.12, -np.exp(-0.12)), (0.30, -0.97), fontsize=9,
                   arrowprops=dict(arrowstyle="-", lw=0.6))
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_layer.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, a = plt.subplots(figsize=(4.0, 2.7))
    tt = np.array([7e-5, 9e-2])
    a.loglog(tt, 10 ** fixed * tt ** 0.4, color="#1F4E79", lw=1.2)
    a.loglog(BLAST[:, 0] * 1e-3, BLAST[:, 1], "o", ms=3.6, color="#B35C00")
    a.set_xlabel(r"$t\ [\mathrm{s}]$"); a.set_ylabel(r"$R_{\mathrm{b}}\ [\mathrm{m}]$")
    a.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    a.minorticks_off()
    a.text(6e-3, 45, r"$R_{\mathrm{b}}\propto t^{2/5}$", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_blast.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    assert all(abs(o - 1) <= ORDER_TOL for o in o1), o1
    assert all(abs(o - 1) <= ORDER_TOL for o in o2), o2
    assert big_ok <= 2 and big_ng > 1e6
    print("sim_ch01: OK")


if __name__ == "__main__":
    main()
