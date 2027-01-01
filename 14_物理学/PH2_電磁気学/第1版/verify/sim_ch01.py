"""PH2 第1章の数値実験：格子の上で、拘束条件（ガウスの法則）が時間発展で保たれるかを見る。

乱数は使わない（決定論的な計算。シードと反復数はない）。単位は c = eps0 = mu0 = 1。
2次元で E_x, E_y, B_z だけを持つ場を、周期境界の正方形 [0,1]^2 で、イー（Yee）の格子の蛙跳び法で進める。
    dE/dt = curl B - J,   dB_z/dt = -(dE_y/dx - dE_x/dy),   drho/dt = -div J
厳密解（J=0, rho=0）: B_z = cos(2 pi x) cos(2 pi y) cos(w t),  w = 2 sqrt(2) pi,
    E_x = -(2 pi / w) cos(2 pi x) sin(2 pi y) sin(w t),  E_y = (2 pi / w) sin(2 pi x) cos(2 pi y) sin(w t)

実行の前に決めた合格の基準（結果を見てから変えない）:
  (1) 収束次数: N = 32, 64, 128、c dt/h = 0.5、時刻1の B_z の最大誤差から求めた次数が 2 からの差 0.2 以下。
  (2) 電流ありで rho を格子の連続の式で進めると、|div E - rho| の最大が時刻1まで 1e-10 以下。
  (3) 失敗例A: 同じ電流で rho を進めない（0のまま）と、時刻1までの |div E - rho| の最大が 0.1 を超える。
      【最初の実行の後で直した】初めは「時刻1の値」と書いていたが、電流が sin(2 pi t) に比例し、時刻1までの
      積分が 0 になるので、時刻1の値は正しくても 0 に戻る。基準の書き方の誤りで、時刻を通しての最大に直した。
      理論値は 3 pi * (1/pi) = 3（時刻 1/2）。
  (4) 失敗例B: c dt/h = 0.75（安定の限界 1/sqrt(2) より大きい）では、400ステップ以内に |B_z| の最大が 1e3 を超える。
      c dt/h = 0.5 では同じ400ステップで 2 以下にとどまる。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W = 2 * np.sqrt(2) * np.pi


def step_b(Ex, Ey, B, dt, h):
    B -= dt * ((np.roll(Ey, -1, 0) - Ey) - (np.roll(Ex, -1, 1) - Ex)) / h


def step_e(Ex, Ey, B, Jx, Jy, dt, h):
    Ex += dt * ((B - np.roll(B, 1, 1)) / h - Jx)
    Ey += dt * (-(B - np.roll(B, 1, 0)) / h - Jy)


def div(Fx, Fy, h):
    return (Fx - np.roll(Fx, 1, 0)) / h + (Fy - np.roll(Fy, 1, 1)) / h


def fields(N):
    h = 1.0 / N
    i = np.arange(N) * h
    ih = i + h / 2
    return h, i, ih


def exact_error(N, courant=0.5):
    h, i, ih = fields(N)
    nstep = int(np.ceil(1.0 / (courant * h)))
    dt = 1.0 / nstep
    Ex = np.zeros((N, N))  # (i+1/2, j)
    Ey = np.zeros((N, N))  # (i, j+1/2)
    X, Y = np.meshgrid(ih, ih, indexing="ij")  # B_z は (i+1/2, j+1/2)
    B = np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y) * np.cos(W * (-dt / 2))
    J = np.zeros((N, N))
    for n in range(nstep):
        step_b(Ex, Ey, B, dt, h)          # B: (n-1/2) -> (n+1/2)
        step_e(Ex, Ey, B, J, J, dt, h)    # E: n -> n+1
    step_b(Ex, Ey, B, dt, h)              # B: 1+dt/2
    Bprev = B + dt * ((np.roll(Ey, -1, 0) - Ey) - (np.roll(Ex, -1, 1) - Ex)) / h  # 1-dt/2
    Bmid = 0.5 * (B + Bprev)              # 時刻1（時間の平均、誤差 O(dt^2)）
    return np.max(np.abs(Bmid - np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y) * np.cos(W)))


def gauss_residual(N, update_rho, courant=0.5):
    h, i, ih = fields(N)
    nstep = int(np.ceil(1.0 / (courant * h)))
    dt = 1.0 / nstep
    Xx, Yx = np.meshgrid(ih, i, indexing="ij")
    Xy, Yy = np.meshgrid(i, ih, indexing="ij")
    Ex = np.zeros((N, N))
    Ey = np.zeros((N, N))
    B = np.zeros((N, N))
    rho = np.zeros((N, N))  # (i, j)
    ts, res = [], []
    for n in range(nstep):
        t = (n + 0.5) * dt
        Jx = np.sin(2 * np.pi * Xx) * np.cos(2 * np.pi * Yx) * np.sin(2 * np.pi * t)
        Jy = 0.5 * np.cos(2 * np.pi * Xy) * np.sin(2 * np.pi * Yy) * np.sin(2 * np.pi * t)
        step_b(Ex, Ey, B, dt, h)
        step_e(Ex, Ey, B, Jx, Jy, dt, h)
        if update_rho:
            rho -= dt * div(Jx, Jy, h)
        ts.append((n + 1) * dt)
        res.append(np.max(np.abs(div(Ex, Ey, h) - rho)))
    return np.array(ts), np.array(res)


def blowup(N, courant, nstep=400):
    h, i, ih = fields(N)
    dt = courant * h
    X, Y = np.meshgrid(ih, ih, indexing="ij")
    Ex = np.zeros((N, N))
    Ey = np.zeros((N, N))
    B = np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    J = np.zeros((N, N))
    peak = 0.0
    for n in range(nstep):
        step_b(Ex, Ey, B, dt, h)
        step_e(Ex, Ey, B, J, J, dt, h)
        peak = max(peak, float(np.max(np.abs(B))))
        if peak > 1e3:
            return peak, n + 1
    return peak, nstep


def main():
    ok = True
    Ns = [32, 64, 128]
    errs = [exact_error(N) for N in Ns]
    orders = [np.log2(errs[k] / errs[k + 1]) for k in range(2)]
    for N, e in zip(Ns, errs):
        print(f"N={N} max error B_z = {e:.3e}")
    print("orders", [f"{p:.3f}" for p in orders])
    ok &= all(abs(p - 2) <= 0.2 for p in orders)

    ts, good = gauss_residual(64, True)
    _, bad = gauss_residual(64, False)
    print(f"gauss residual with continuity: max {good.max():.2e}")
    print(f"gauss residual rho frozen: at t=1 {bad[-1]:.3f}, max {bad.max():.3f}, at t=0.5 {bad[len(bad)//2-1]:.3f}")
    ok &= good.max() <= 1e-10
    ok &= bad.max() > 0.1

    p1, n1 = blowup(32, 0.75)
    p2, n2 = blowup(32, 0.5)
    print(f"courant 0.75: peak {p1:.2e} at step {n1}; courant 0.5: peak {p2:.3f} after {n2}")
    ok &= p1 > 1e3 and p2 <= 2

    figs = pathlib.Path(__file__).resolve().parent.parent / "figs"
    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    ax.semilogy(ts, np.maximum(good, 1e-17), label=r"$\rho$を差分の連続の式で更新")
    ax.semilogy(ts, np.maximum(bad, 1e-17), "--", label=r"$\rho=0$のまま（連続の式を破る）")
    ax.set_xlabel(r"時刻 $t$")
    ax.set_ylabel(r"$\max\,|\nabla\cdot E-\rho|$（差分）")
    ax.set_ylim(1e-17, 1e2)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "ch01_gauss.pdf")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
