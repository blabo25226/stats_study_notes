"""第9章の数値実験 E3（本文の表・図 figs/ch09_modes.pdf）と、演習 D2 の解答の例。

使い方: python verify/sim_ch09.py   （合否の基準を外れたら AssertionError で非0終了）

(I) 一般化固有値問題を scipy.linalg.eigh(K, M) で解き、本文の公式と比べる
    (I-a) 両端固定の一様な鎖。m=2、k=3、N=5, 50, 500。理論: omega_r = 2 sqrt(k/m) sin(r pi/(2(N+1)))
    (I-b) 直線3原子分子。m=16、mC=12、k=1。理論: omega^2 = 0, k/m, k(1/m+2/mC)
    合否の基準（結果を見る前に決めた）:
      A1 (I-a) の omega の相対誤差の最大値が、どの N でも 1e-10 以下
      A2 Phi^T M Phi - I の成分の絶対値の最大値が、どの N でも 1e-10 以下
      A3 (I-b) の omega^2 と理論値の差が 1e-10 以下
(II) 両端固定の鎖（N=8、m=k=1）を、乱数の初期条件（シード 20261224、u と du/dt の各成分は独立な標準正規）から
    速度ベレ法で t=200 まで進め、基準振動ごとのエネルギー E_r(t) が保存するかを見る。刻み幅 h=0.1, 0.05, 0.025
    合否の基準（結果を見る前に決めた）:
      B1 max_{t,r} |E_r(t)-E_r(0)| / (全エネルギー) の、h を半分にしたときの次数と 2 の差が 0.2 以内
      B2 h=0.025 で、その値が 1e-3 以下
(III) 失敗条件（線形でない場合）: 同じ鎖のばねの力を r + 1.0 r^3（r は伸び）に変え、第1の基準振動だけを
    u = 1.5 phi_1（phi_1^T M phi_1 = 1）で始める。h=0.025、t=200 まで
    初めに決めた基準:
      C1 第1以外の基準振動のエネルギー（2次の部分だけで計算）の合計が、途中で初めの全エネルギーの 5% を超える
         → 不合格。最大でも 0.71% だった。この振幅では、混ざり方が予想よりずっと弱い。結果はそのまま残し、下の (III') を追加した
      C2 ばねの3乗の項をなくした同じ計算では、その割合が 1e-6 以下のままである → 合格
(III') (III) の結果を見た後で追加した計算。初めの振幅 A を 0.75, 1.5, 3, 6 と変え、混ざる割合が振幅でどう変わるかを見る
    合否の基準（A=1.5 の結果だけを見た段階で、ほかの振幅を計算する前に決めた）:
      C3 弱い非線形の範囲（A=0.75 と 1.5）では、割合が A^4 に比例する（比が 8 から 32 の間）。
         力の補正が A^3、混ざる振動の振幅も A^3 に比例し、エネルギーの割合は A^6/A^2 になるからである
      C4 A=6 では、割合の最大値が 5% を超える
    独立検証の後で追加した確認（値を見た後で決めた）:
      C5 刻み幅を半分（h=0.0125）にしても、割合の最大値の変化が 1% 以内
      C6 偶数番目の基準振動の割合が 1e-12 以下（左右対称の初期値と、奇関数の力から予想される）
      本文の表の値（4.3e-4, 7.1e-3, 0.12, 1.0）と「17倍」を、表示した桁で照合する
(IV) 演習 D2 の例: 4つの質点の両端固定の鎖（k=1、k_B T=1）の揺らぎ u ~ N(0, K^{-1}) を独立に n=50 回測り、
    S=(1/n) sum u u^T から K^=S^{-1} とする。20000回くり返す。シード 20261225
    理論: E[K^] = n/(n-p-1) K（p=4、n=50 なら 1.1111 倍。逆ウィシャート分布の平均）
    合否の基準（結果を見る前に決めた。z=3.48 は両側確率 0.005/10 に対応）:
      D1 K^ の異なる10成分の平均が、どれも理論値から標準誤差の 3.48 倍以内
      D2 対角成分の平均の標準誤差が、理論値の 2% 以下
"""
import math
import pathlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import eigh

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1F4E79", "#B35C00", "#2E6B30", "#A12A2A", "#555555", "#5B3A8C"


def chain(N, k=1.0):
    return k * (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))


def part1():
    pts = {}
    for N in (5, 50, 500):
        m, k = 2.0, 3.0
        M, K = m * np.eye(N), chain(N, k)
        lam, Phi = eigh(K, M)
        r = np.arange(1, N + 1)
        th = 2 * math.sqrt(k / m) * np.sin(r * math.pi / (2 * (N + 1)))
        rel = np.max(np.abs(np.sqrt(lam) / th - 1))
        orth = np.max(np.abs(Phi.T @ M @ Phi - np.eye(N)))
        print(f"(I-a) N={N}: max rel err of omega {rel:.1e}, max |Phi^T M Phi - I| {orth:.1e}")
        assert rel <= 1e-10 and orth <= 1e-10                                   # A1, A2
        pts[N] = (r / (N + 1), np.sqrt(lam) / math.sqrt(k / m))
    m, mC, k = 16.0, 12.0, 1.0
    lam = eigh(k * np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1.0]]), np.diag([m, mC, m]), eigvals_only=True)
    err = np.max(np.abs(lam - np.array([0, k / m, k * (1 / m + 2 / mC)])))
    print(f"(I-b) max abs err of omega^2 {err:.1e}")
    assert err <= 1e-10                                                         # A3
    return pts


def verlet(u, v, h, T, beta, lam, Phi):
    """速度ベレ法。戻り値は時刻と、各時刻の基準振動ごとのエネルギー。"""
    def force(u):
        r = np.diff(np.concatenate(([0.0], u, [0.0])))
        t = r + beta * r**3
        return t[1:] - t[:-1]
    n = round(T / h)
    E = np.empty((n + 1, len(u)))
    f = force(u)
    for i in range(n + 1):
        E[i] = 0.5 * ((Phi.T @ v) ** 2 + lam * (Phi.T @ u) ** 2)
        v = v + 0.5 * h * f
        u = u + h * v
        f = force(u)
        v = v + 0.5 * h * f
    return h * np.arange(n + 1), E


def part2():
    N, T = 8, 200.0
    lam, Phi = eigh(chain(N))
    rng = np.random.default_rng(20261224)
    u0, v0 = rng.standard_normal(N), rng.standard_normal(N)
    dev, keep = [], None
    for h in (0.1, 0.05, 0.025):
        t, E = verlet(u0, v0, h, T, 0.0, lam, Phi)
        dev.append(np.max(np.abs(E - E[0])) / E[0].sum())
        keep = (t, E)
    order = [math.log2(dev[i] / dev[i + 1]) for i in range(2)]
    print("(II) max deviation of modal energy / total:", ["%.2e" % d for d in dev], "order", ["%.3f" % o for o in order])
    assert all(abs(o - 2) <= 0.2 for o in order) and dev[-1] <= 1e-3            # B1, B2

    s0 = Phi[:, 0] * np.sign(Phi[0, 0])
    share = {}
    for beta, A in ((0.0, 1.5), (1.0, 0.75), (1.0, 1.5), (1.0, 3.0), (1.0, 6.0)):
        t, E = verlet(A * s0, np.zeros(N), 0.025, T, beta, lam, Phi)
        share[beta, A] = (E[:, 1:].sum(axis=1) / E[0].sum()).max()
        print(f"(III) cubic term {beta}, amplitude {A}: max share of modes 2..8 = {share[beta, A]:.2e}")
        assert E[:, 1::2].max() / E[0].sum() <= 1e-12                           # C6
        if beta:
            _, F = verlet(A * s0, np.zeros(N), 0.0125, T, beta, lam, Phi)
            half = (F[:, 1:].sum(axis=1) / F[0].sum()).max()
            print(f"      with half the step: {half:.4e} (relative change {half / share[beta, A] - 1:.1e})")
            assert abs(half / share[beta, A] - 1) <= 0.01                       # C5
    print("      criterion C1 (share at A=1.5 over 5%):", "pass" if share[1.0, 1.5] > 0.05 else "FAIL (recorded in the docstring and the text)")
    assert share[0.0, 1.5] <= 1e-6                                              # C2
    assert 8 <= share[1.0, 1.5] / share[1.0, 0.75] <= 32                        # C3
    assert share[1.0, 6.0] > 0.05                                               # C4
    for A, v, tol in ((0.75, 4.3e-4, 5e-6), (1.5, 7.1e-3, 5e-5), (3.0, 0.12, 5e-3), (6.0, 1.0, 0.05)):
        assert abs(share[1.0, A] - v) <= tol
    assert abs(share[1.0, 1.5] / share[1.0, 0.75] - 17) <= 0.5
    assert all(abs(d - v) <= t for d, v, t in zip(dev, (1.4e-3, 3.5e-4, 8.7e-5), (5e-5, 5e-6, 5e-7)))
    return keep, (t, E)


def part4():
    p, n, reps = 4, 50, 20000
    K = chain(p)
    L = np.linalg.cholesky(np.linalg.inv(K))
    rng = np.random.default_rng(20261225)
    X = rng.standard_normal((reps, n, p)) @ L.T
    S = np.einsum("rni,rnj->rij", X, X) / n
    Kh = np.linalg.inv(S)
    mean, se = Kh.mean(axis=0), Kh.std(axis=0, ddof=1) / math.sqrt(reps)
    th = n / (n - p - 1) * K
    iu = np.triu_indices(p)
    z = (mean - th)[iu] / se[iu]
    print("(IV) mean K^ row1:", np.round(mean[0], 4), "theory:", np.round(th[0], 4), "SE:", np.round(se[0], 4))
    print("     SD of a single K^_11:", round(float(Kh[:, 0, 0].std(ddof=1)), 3), " max |z| =", round(float(np.max(np.abs(z))), 2))
    sd = float(Kh[:, 0, 0].std(ddof=1))
    assert abs(mean[0, 0] - 2.219) <= 5e-4 and abs(se[0, 0] - 0.003) <= 5e-4 and abs(sd - 0.48) <= 5e-3   # 解答の値
    assert np.max(np.abs(z)) <= 3.48                                            # D1
    assert np.max(np.diag(se) / np.diag(th)) <= 0.02                            # D2


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")
    pts = part1()
    lin, non = part2()
    part4()

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1, 1.05, 1.05]})
    s = np.linspace(0, 1, 300)
    ax[0].plot(s, 2 * np.sin(math.pi * s / 2), color=GRAY, lw=1)
    ax[0].plot(*pts[50], ".", color=BLUE, ms=3)
    ax[0].plot(*pts[5], "o", color=ORANGE, ms=5, mfc="none", mew=1.4)
    ax[0].set_xlabel(r"$r/(N+1)$"); ax[0].set_ylabel(r"$\omega_r/\omega_0$"); ax[0].set_xlim(0, 1.02); ax[0].set_ylim(0, 2.1)
    ax[0].text(0.52, 0.95, r"$N=5$", color=ORANGE); ax[0].text(0.52, 0.65, r"$N=50$", color=BLUE)
    cols = [BLUE, ORANGE, GREEN, RED, PURPLE, GRAY, "#2A8C8C", "#8C6D2A"]
    for a, (t, E) in ((ax[1], lin), (ax[2], non)):
        for r in range(E.shape[1]):
            a.plot(t[::8], E[::8, r] / E[0].sum(), color=cols[r], lw=1)
        a.set_xlabel(r"$\omega_0t$"); a.set_xlim(0, 200)
    ax[1].set_ylabel(r"$E_r/E(0)$"); ax[1].set_ylim(0, None)
    # 中央の図の右端に番号を付ける。値が近い線は、番号が重ならないように上下へずらす
    top = ax[1].get_ylim()[1]
    end = lin[1][-1] / lin[1][0].sum()
    pos, last = {}, -1.0
    for r in np.argsort(end):
        last = pos[r] = max(end[r], last + 0.062 * top)
    for r, y in pos.items():
        ax[1].text(204, y, rf"${r + 1}$", color=cols[r], va="center", fontsize=8, clip_on=False)
    ax[1].text(204, max(pos.values()) + 0.075 * top, r"$r$", va="center", fontsize=8, clip_on=False)
    ax[2].set_ylim(0, 1.6); ax[2].set_yticks([0, 0.5, 1.0])
    for i, r in enumerate((1, 3, 5, 7)):
        ax[2].text(0.05 + 0.25 * i, 1.03, rf"$r={r}$", color=cols[r - 1], transform=ax[2].transAxes, va="top")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIGS / "ch09_modes.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    np.set_printoptions(precision=3, suppress=True)
    print("initial shares of modal energies (II):", lin[1][0] / lin[1][0].sum())
    tt, EE = non
    print("(III) max share by mode:", (EE.max(axis=0) / EE[0].sum()))
    print("sim_ch09: OK")


if __name__ == "__main__":
    main()
