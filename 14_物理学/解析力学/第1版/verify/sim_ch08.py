"""第8章の数値実験（本文の表・図 figs/ch08_hull.pdf）と、演習 D1 の解答の例。乱数は (V) の D4 だけで使う（種は 1）。

使い方: python verify/sim_ch08.py   （合否の基準を外れたら AssertionError で非0終了）

題材は2つの谷をもつエネルギー W(x)=(x^2-1)^2/4（無次元）。
理論: W*(p) = p x_p - W(x_p)、x_p は p>0 のとき x^3-x=p の最大の実根、W*(-p)=W*(p)、W*(0)=0
      W**(x) = 0 (|x|<=1), W(x) (|x|>1)

(I) 格子の上で共役を2回とる。x の格子は [-2,2]、傾き p の格子は [-6,6]、どちらも刻み h=0.04, 0.02, 0.01
    1回目 W*_h(p)=max_j{p x_j-W(x_j)}、2回目 W**_h(x)=max_k{p_k x-W*_h(p_k)} を、|x|<=1.5 の 3001 点で W** と比べる
    合否の基準（結果を見る前に決めた。W'' が 1<=|x|<=1.5 の近くで 2 と 6 の間にあることから導いた）:
      A1 -h^2/16 <= W**_h - W** <= 0.75 h^2
      A2 最大誤差の、h を半分にしたときの次数と 2 の差が 0.2 以内
(II) 失敗条件: 傾きの格子を [-1,1] に狭める。x=1.5 での値は W(1.5) ではなく 1.5-W*(1) になるはずである
      A3 h=0.01 の値と 1.5-W*(1) の差が 1e-4 以下で、W(1.5) との差は 0.05 以上
(III) 2通りに落ち着くひだを N 個直列につなぐ。平均の長さを X に固定したときの、1個あたりの最小エネルギー
      E_N(X)=min{(1/N) sum W(x_i): (1/N) sum x_i = X}。x_i を [-1.6,1.6] の刻み g=0.005 の格子に置き、
      N を倍々にして動的計画法で求める。N=1,2,4,8,16,32
    合否の基準（結果を見る前に決めた）:
      B1 |X|<=1 で E_N(X) >= W**(X)=0（丸め誤差 1e-12 まで許す）
      B2 max_{|X|<=1} E_N(X) <= (1+1/(2N))^2/N^2 + g^2（本文の評価）
      B3 N=16, 32 で N^2 max E_N と 1 の差が 0.1 以内（谷底の近くで W が (|x|-1)^2 に近いことからの予想）
(IV) 演習 D1 の例: 隣どうしに (rho/2)(x_{i+1}-x_i)^2 を加え、X=0、左半分が -1、右半分が +1 から最小化する
    合否の基準（結果を見る前に決めた）:
      C1 rho=0.01、N=64 で、合計のエネルギーと 2 rho の相対差が 5% 以内
      C2 rho=4、N=64, 128 で、合計のエネルギーと (2/3)sqrt(2 rho) の相対差が 5% 以内
      C3 N を 64 から 128 にしたときの、合計のエネルギーの相対変化が 1% 以内（1個あたりは 1/N に比例）
(V) 演習 D1 の、rho が大きい場合と、長さを増減する場合。独立検証の指摘を受けて足した
    （基準は理論から決めたが、検証者の計算値を見た後なので、結果を知らずに決めた基準ではない）:
      D1 lam=2-2cos(pi/N) として、N=20、rho>=1/lam では、左右に分けた並びから出発しても合計が N/4 になる（差 1e-6 以内）。
         rho=0.7/lam では N/4 より小さい
      D2 N=10、rho=0.02 で X を -1.4 から 1.4 まで 0.02 ずつ増やし、直前の並びから勾配に沿って下る。|X|<0.9 での力（1個あたり
         (1/N) sum W'(x_i)）の最大値と 2/(3 sqrt 3) の差が 0.02 以内で、力が下がる段が N 回以上ある
         （一度 N-1 回以上に緩めたが、2個がまとめて移ったのは L-BFGS が山を飛び越えたためだったので、
         小さい歩幅の勾配降下に替え、初めの基準に戻した）
      D3 増やす経路と減らす経路の力の差の最大が、rho=0.02 で 0.5 以上、rho=1.2/lam で 1e-3 以下
      D4 rho=0.02 で、ひだは1個ずつ移り、移る直前の力は1個目が 0.385（差 0.005 以内）、2個目からは 0.34 以上 0.355 以下。
         ずれを乱数で決めた形に変えても、移る X は同じ。ずれが 0 なら、力は W'(X) に等しく（差 1e-12 以内）、
         行きと帰りの差もない（基準は計算値を見た後に決めた）
    全部が同じ並びは、対称性のために不安定でも動かないので、1e-5 cos(pi(i+1/2)/N) のずれを毎回加える
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import brentq, minimize

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555"


def W(x):
    return (x * x - 1) ** 2 / 4


def hull(x):
    return np.where(np.abs(x) <= 1, 0.0, W(x))


def conj(p):
    p = abs(p)
    if p == 0:
        return 0.0
    x = brentq(lambda y: y**3 - y - p, 1.0, 2.0 + p)
    return p * x - W(x)


def conjugate(x, fx, p):
    """max_j {p x_j - f(x_j)} を p の各点で求める"""
    return np.max(np.outer(p, x) - fx[None, :], axis=1)


def part1():
    xe = np.linspace(-1.5, 1.5, 3001)
    errs = []
    for n in (50, 100, 200):
        h = 2 / n
        x = np.arange(-n, n + 1) * h
        p = np.arange(-3 * n, 3 * n + 1) * h
        ws = conjugate(x, W(x), p)
        e = conjugate(p, ws, xe) - hull(xe)
        assert e.min() >= -h * h / 16 - 1e-12 and e.max() <= 0.75 * h * h + 1e-12, (h, e.min(), e.max())
        errs.append(np.abs(e).max())
        print(f"(I) h={h:.2f}: 誤差の範囲 [{e.min():.3e}, {e.max():.3e}], max|e|/h^2={errs[-1]/h**2:.3f}")
    orders = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
    print("    次数", orders)
    assert all(abs(o - 2) < 0.2 for o in orders)
    # 失敗条件
    p = np.arange(-100, 101) * 0.01
    v = conjugate(p, conjugate(x, W(x), p), np.array([1.5]))[0]
    print(f"(II) 傾きを [-1,1] に限ると x=1.5 で {v:.4f}（予想 {1.5-conj(1):.4f}、正しい値 {W(1.5):.4f}）")
    assert abs(v - (1.5 - conj(1))) < 1e-4 and abs(v - W(1.5)) > 0.05
    return errs


def chain(gn=200, xmax=1.6):
    """E_N を (X, N 個の合計の最小エネルギー/N) の辞書で返す。gn=1/g"""
    m = round(xmax * gn)
    e = W(np.arange(-m, m + 1) / gn)
    out, N = {}, 1
    while True:
        M = (len(e) - 1) // 2
        out[N] = (np.arange(-M, M + 1) / gn / N, e / N)
        if N == 32:
            return out
        tot = np.full(2 * len(e) - 1, np.inf)
        for i, ei in enumerate(e):
            np.minimum(tot[i:i + len(e)], ei + e, out=tot[i:i + len(e)])
        e, N = tot, 2 * N


def part3():
    g, res = 0.005, chain()
    for N, (X, E) in res.items():
        k = np.abs(X) <= 1 + 1e-12
        mx = E[k].max()
        print(f"(III) N={N:2d}: max E_N={mx:.5f}, N^2 max={N*N*mx:.4f}, 上からの評価 {(1+1/(2*N))**2/N**2:.5f}")
        assert E[k].min() >= -1e-12 and mx <= (1 + 1 / (2 * N)) ** 2 / N**2 + g * g
        if N >= 16:
            assert abs(N * N * mx - 1) < 0.1
    return res


def relax(x0, X, rho):
    """平均を X に固定し、x0 から L-BFGS で極小点を1つ求める。山を飛び越えることがあるので、長さを増減する計算には descend を使う"""
    def fun(y):
        x = y - y.mean() + X
        d = np.diff(x)
        gr = x**3 - x
        gr[1:] += rho * d
        gr[:-1] -= rho * d
        return W(x).sum() + rho / 2 * (d**2).sum(), gr - gr.mean()

    r = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10})
    return r.fun, r.x - r.x.mean() + X


def descend(x, X, rho):
    """平均を X に固定し、x から勾配に沿って小さい歩幅で下る。山を飛び越えないので、近くの極小点に着く"""
    dt = 0.5 / (6 + 4 * rho)  # |x|<=1.5 で、ヘッセ行列の固有値は 6+4rho より小さい
    x = x - x.mean() + X
    for _ in range(200000):
        d = np.diff(x)
        g = x**3 - x
        g[1:] += rho * d
        g[:-1] -= rho * d
        g -= g.mean()
        if np.abs(g).max() < 1e-10:
            return x
        x = x - dt * g
    raise AssertionError("descend: 収束しない")


def wall(rho, N):
    return relax(np.where(np.arange(N) < N // 2, -1.0, 1.0), 0.0, rho)[0]


def part4():
    a = wall(0.01, 64)
    b, c = wall(4.0, 64), wall(4.0, 128)
    th = 2 / 3 * math.sqrt(8)
    print(f"(IV) rho=0.01: {a:.5f}（2rho=0.02）; rho=4: N=64 {b:.4f}, N=128 {c:.4f}（予想 {th:.4f}）")
    assert abs(a / 0.02 - 1) < 0.05 and abs(b / th - 1) < 0.05 and abs(c / th - 1) < 0.05 and abs(c / b - 1) < 0.01


def part5():
    N = 20
    lam = 2 - 2 * math.cos(math.pi / N)
    for c in (0.7, 1.05, 2.0):
        e = wall(c / lam, N)
        print(f"(V) N={N}, rho={c/lam:.1f}: 合計 {e:.6f}（N/4={N/4}、(2/3)sqrt(2rho)={2/3*math.sqrt(2*c/lam):.3f}）")
        assert abs(e - N / 4) < 1e-6 if c > 1 else e < N / 4 - 0.01
    N = 10
    lam = 2 - 2 * math.cos(math.pi / N)
    Xs = np.linspace(-1.4, 1.4, 141)
    tilt = 1e-5 * np.cos(np.pi * (np.arange(N) + 0.5) / N)

    def sweep(X, rho, tilt=tilt):
        x, f, n = np.full(N, X[0]), [], []
        for a in X:
            x = descend(x + tilt, a, rho)
            f.append(np.mean(x**3 - x))  # 隣どうしの力は合計すると 0
            n.append(int((x > 0).sum()))
        return np.array(f), np.array(n)
    k = np.abs(Xs) < 0.9
    for rho in (0.02, 1.2 / lam):
        (up, n), dn = sweep(Xs, rho), sweep(Xs[::-1], rho)[0][::-1]
        gap = np.abs(up - dn).max()
        print(f"    N={N}, rho={rho:.2f}: |X|<0.9 で増やすときの力 [{up[k].min():.3f}, {up[k].max():.3f}], "
              f"下がる段 {int((np.diff(up) < -0.05).sum())} 回, 行きと帰りの差の最大 {gap:.4f}")
        if rho == 0.02:
            assert abs(up[k].max() - 2 / (3 * math.sqrt(3))) < 0.02 and gap > 0.5 and (np.diff(up) < -0.05).sum() >= N
            j = np.nonzero(np.diff(n))[0]
            print("    移る直前の X と力:", [(round(float(Xs[q]), 2), round(float(up[q]), 4)) for q in j])
            assert len(j) == N and (np.diff(n)[j] == 1).all() and abs(up[j[0]] - 0.385) < 0.005
            assert up[j[1:]].min() >= 0.34 and up[j[1:]].max() <= 0.355
            r = np.random.default_rng(1).standard_normal(N)
            assert (sweep(Xs, rho, 1e-5 * (r - r.mean()) / np.abs(r).max())[1] == n).all()
            u0, d0 = sweep(Xs, rho, 0.0)[0], sweep(Xs[::-1], rho, 0.0)[0][::-1]
            assert np.abs(u0 - (Xs**3 - Xs)).max() < 1e-12 and np.abs(u0 - d0).max() < 1e-12
        else:
            assert gap < 1e-3


def figure(res):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)
    x = np.linspace(-1.7, 1.7, 681)
    ax[0].plot(x, W(x), color=GRAY, lw=1.2, ls="--", label=r"$W$")
    ax[0].plot(x, hull(x), color=BLUE, lw=2, label=r"$W^{**}$")
    ax[0].set(xlabel=r"$x$", ylim=(-0.03, 0.6), xlim=(-1.75, 1.75))
    ax[0].legend(frameon=False, loc="upper center")
    p = np.linspace(-1, 1, 401)
    ax[1].plot(p, [conj(q) for q in p], color=BLUE, lw=2)
    ax[1].plot(p, abs(p), color=ORANGE, lw=1, ls=":")
    ax[1].text(0.60, 0.42, r"$|p|$", color=ORANGE)
    ax[1].text(-0.62, 0.95, r"$W^*(p)$", color=BLUE)
    ax[1].set(xlabel=r"$p$", ylim=(-0.05, 1.25))
    for N, c, ls in ((1, GRAY, "--"), (2, ORANGE, "-."), (4, GREEN, "-"), (8, RED, "-")):
        X, E = res[N]
        k = np.abs(X) <= 1.35
        ax[2].plot(X[k], E[k], color=c, lw=1.2, ls=ls, label=f"$N={N}$")
    ax[2].plot(x[np.abs(x) <= 1.35], hull(x[np.abs(x) <= 1.35]), color=BLUE, lw=2, label=r"$W^{**}$")
    ax[2].set(xlabel=r"$X$", ylabel=r"$E_N(X)$", ylim=(-0.012, 0.42))
    ax[2].legend(frameon=False, ncol=2, loc="upper center", fontsize=8, handlelength=1.6, columnspacing=0.8)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch08_hull.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__)
    part1()
    r = part3()
    part4()
    part5()
    figure(r)
    print("sim_ch08: すべて基準内")
