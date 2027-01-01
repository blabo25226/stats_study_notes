"""第5章の数値実験。numpy と scipy だけを使う（図には matplotlib）。乱数は使わないので乱数の種はない。

無次元化：長さの尺度 ell、時間の尺度 m ell^2/hbar（hbar = m = 1）。エネルギーは hbar^2/(m ell^2) 倍で物理の量へ戻す。
波束：運動量の振幅 |phi(k)|^2 は平均 k0=1.5、標準偏差 s=0.4 の正規分布。初めの中心は x=-40。
分割法（第4章の sim_ch04.py と同じ）：dx=1/32、N=2^16（区間 [-1024,1024)）、dt=0.02、終わりの時刻 160。
段の端の格子点には高さの半分を置く。

合格基準と失敗条件（実行する前に書いた。結果を見て変えない）
(iii の予告) 時間発展の前に、式から A=int T(k)|phi|^2 dk と B=T(k0) を計算して表示する（壁の場合の見込み：A と B の差は約 0.03）。
(i)  壁（V0=2, 0<x<1）と細い壁（高さ16, 0<x<1/8。面積2）。各壁の正確な T(k) で A を作り、
     時刻160の x>（壁の右端）の確率 P との差 |P-A| が 0.003 以下。
     同時に、|x|<10 の確率が 0.003 以下、端から20の範囲の確率が 1e-6 以下、ノルムの2乗と1の差が 1e-9 以下。
     どれかが外れたら失敗。細い壁の A とデルタ関数の式 T=1/(1+(2/k)^2) の平均との差は、近似の誤差として
     報告するだけで、合否に使わない。
(ii) 有限の井戸（a=1, V0=xi0^2/2, xi0=1.4,1.8,3.0,3.3）。差分法（h=0.01、区間[-40,40]、端で0）の
     負の固有値の個数が ceil(2 xi0/pi) に一致し、各固有値と超越方程式の根の差が 2e-3 以下。外れたら失敗。
(iii) 負の対照：壁の P と B=T(k0) の差が 0.01 を超える（超えなければ、この比較は平均をとる必要を
     見分けられないので失敗）。

後から足した診断（結果を見た後に追加。合否には使わない）：上の設定で (i) が不合格になった原因を切り分ける。
`python sim_ch05.py --diag` は、他の設定を変えずに刻みだけを dt=0.005 にして2つの壁を解き直す。
"""
import functools
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
K0, S, X0 = 1.5, 0.4, -40.0
DX, N, DT, TEND = 1 / 32, 2 ** 16, 0.02, 160.0


def T_square(k, V0, L):
    E = k ** 2 / 2
    kap = np.sqrt(2 * (V0 - E) + 0j)
    return 1 / (1 + np.real(V0 ** 2 * np.sinh(kap * L) ** 2 / (4 * E * (V0 - E))))


def average(Tfun):
    k = np.linspace(1e-6, 8, 200001) + 3e-7
    w = np.exp(-(k - K0) ** 2 / (2 * S ** 2))
    return float(np.sum(w * Tfun(k)) / np.sum(w))


def evolve(args, dt=DT):
    V0, L, snaps = args
    x = (np.arange(N) - N // 2) * DX
    V = np.where((x > 0) & (x < L), V0, 0.0)
    V[np.isclose(x, 0) | np.isclose(x, L)] = V0 / 2
    sx = 1 / (2 * S)
    psi = (2 * np.pi * sx ** 2) ** -0.25 * np.exp(-(x - X0) ** 2 / (4 * sx ** 2) + 1j * K0 * x)
    k = 2 * np.pi * np.fft.fftfreq(N, DX)
    half = np.exp(-0.5j * V * dt)
    kin = np.exp(-0.5j * k ** 2 * dt)
    saved = {}
    want = {int(round(t / dt)): t for t in snaps}
    keep = np.abs(x) <= 100
    if 0 in want:
        saved[want[0]] = np.abs(psi[keep]) ** 2
    for i in range(1, int(round(TEND / dt)) + 1):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
        if i in want:
            saved[want[i]] = np.abs(psi[keep]) ** 2
    p = np.abs(psi) ** 2 * DX
    info = dict(P=float(p[x > L].sum()), mid=float(p[np.abs(x) < 10].sum()),
                edge=float(p[(x < x[0] + 20) | (x > x[-1] - 20)].sum()), norm=float(abs(p.sum() - 1)))
    return info, x[keep], saved


def well(xi0, h=0.01, X=40.0):
    V0 = xi0 ** 2 / 2
    x = np.arange(-int(round(X / h)) + 1, int(round(X / h))) * h
    V = np.where(np.abs(x) < 1, -V0, 0.0)
    V[np.isclose(np.abs(x), 1)] = -V0 / 2
    ev = eigh_tridiagonal(1 / h ** 2 + V, np.full(x.size - 1, -0.5 / h ** 2),
                          select="v", select_range=(-V0 - 1, 0))[0]
    roots = []
    for j in range(int(np.ceil(2 * xi0 / np.pi))):
        f = (lambda z: z * np.tan(z) - np.sqrt(xi0 ** 2 - z ** 2)) if j % 2 == 0 else \
            (lambda z: -z / np.tan(z) - np.sqrt(xi0 ** 2 - z ** 2))
        z = brentq(f, j * np.pi / 2 + 1e-12, min((j + 1) * np.pi / 2 - 1e-12, xi0))
        roots.append(z ** 2 / 2 - V0)
    return ev, np.array(roots)


def diag():
    with ProcessPoolExecutor(2) as pool:
        runs = list(pool.map(functools.partial(evolve, dt=0.005), [(2.0, 1.0, ()), (16.0, 0.125, ())]))
    for name, (V0, L), (info, _, _) in zip(("wall", "narrow"), [(2.0, 1.0), (16.0, 0.125)], runs):
        A = average(lambda k: T_square(k, V0, L))
        print(f"[diag dt=0.005] {name}: P={info['P']:.5f} A={A:.5f} diff={info['P'] - A:.2e} "
              f"mid={info['mid']:.1e} edge={info['edge']:.1e} norm={info['norm']:.1e}")


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    if "--diag" in sys.argv:
        diag()
        return
    walls = [(2.0, 1.0), (16.0, 0.125)]
    preds = [average(lambda k, V=V, L=L: T_square(k, V, L)) for V, L in walls]
    B = float(T_square(np.array(K0), 2.0, 1.0))
    print(f"prediction: wall A={preds[0]:.5f}  B=T(k0)={B:.5f}  A-B={preds[0] - B:.5f}; narrow A={preds[1]:.5f}")
    results = []
    with ProcessPoolExecutor(2) as pool:
        runs = list(pool.map(evolve, [(2.0, 1.0, (0.0, 28.0, 60.0)), (16.0, 0.125, ())]))
    for name, A, (info, _, _) in zip(("wall", "narrow"), preds, runs):
        ok = (abs(info["P"] - A) <= 0.003 and info["mid"] <= 0.003 and info["edge"] <= 1e-6 and info["norm"] <= 1e-9)
        results.append(ok)
        print(f"[{'OK' if ok else 'NG'}] (i) {name}: P={info['P']:.5f} A={A:.5f} diff={info['P'] - A:.2e} "
              f"mid={info['mid']:.1e} edge={info['edge']:.1e} norm={info['norm']:.1e}")
    Adelta = average(lambda k: 1 / (1 + (2 / k) ** 2))
    print(f"     delta formula average={Adelta:.5f} (narrow A - delta = {preds[1] - Adelta:.4f})")
    for xi0 in (1.4, 1.8, 3.0, 3.3):
        ev, roots = well(xi0)
        same = len(ev) == len(roots)
        d = float(np.max(np.abs(ev - roots))) if same else np.inf
        ok = same and d <= 2e-3
        results.append(ok)
        print(f"[{'OK' if ok else 'NG'}] (ii) xi0={xi0}: count fd={len(ev)} formula={len(roots)} maxdiff={d:.1e}")
    ok = abs(runs[0][0]["P"] - B) > 0.01
    results.append(ok)
    print(f"[{'OK' if ok else 'NG'}] (iii) |P - T(k0)| = {abs(runs[0][0]['P'] - B):.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, x, saved = runs[0]
    plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.3), sharex=True, sharey=True)
    for ax, t in zip(axes, sorted(saved)):
        ax.plot(x, saved[t], lw=0.8, color="#1F4E79")
        ax.axvspan(0, 1, color="#B35C00", alpha=0.6, lw=0)
        ax.set_title(rf"$t={t:.0f}$")
        ax.set_xlim(-90, 70)
        ax.set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$|\psi|^2$")
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch05_packet.pdf", metadata={"CreationDate": None})
    print("ALL OK" if all(results) else "SOME NG")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
