"""第17章の数値実験（弦を玉の列で解く、拡散方程式の汎関数の減り方）。

以下は実行の前に書いて固定した。結果を見た後で、条件も基準も変えない。

設定（無次元。長さ 1、張力 1、線密度 1、波の速さ 1）
  弦：両端固定。玉の間隔 a=1/N、N=200,400,800。時間の刻み dt=0.5a（速度ベレ法）、終わりの時刻 0.5。
  初期値：u0=A exp(-((x-x0)/w)^2) cos(k(x-x0))、v0=-du0/dx（右へ進む波束）。
    A=0.01、x0 は [0.2,0.3]、w は [0.05,0.08]、k は [20,40] の一様乱数。種は 1,2,3。
  拡散：u_t=D u_xx（D=0.01）を周期区間 [0,1) で、N=256 の中心差分（線の方法、solve_ivp の RK45、
    rtol=1e-10, atol=1e-12）で解く。初期値は波数 1〜8 のフーリエ成分の和（係数は N(0,1)/n）。種は 1,2,3。

比べる量と合格の基準
  (i)  点 x*=0.6 を通るエネルギーの流れ -T u_t u_x の時間積分 J と、右側 [x*,1] のエネルギーの変化 dE_R。
       e_N=|J-dE_R|/E_total。合格：各種で、観測次数 log2(e_200/e_400)、log2(e_400/e_800) が
       [1.7, 2.3] に入り、かつ e_800<1e-3。
  (ii) F=(D/2)∫u_x^2（u_x はフーリエ微分で計算し、時間発展の差分とは別の方法にする）。
       合格：時刻 0.01 きざみの列（0〜1）で F が増える区間が 0 個。時刻 0.01〜1 の中心差分 dF/dt
       （幅 2e-4）と -∫(D u_xx)^2（フーリエ微分）の相対差の最大値が 2e-2 未満。
  (iii) 負の対照。弦の位置エネルギー U=∫T u_x^2/2 だけは単調に減らない：
       U が増える幅の合計が E_total の 10% を超える。一方、全エネルギーの相対変動は 1e-3 未満。
       N=800、種 1,2,3。弦の初期値は (i) と同じ。ただし終わりの時刻は 2.0（端での反射を含める）。

失敗の条件（この条件では合わなくて正しい）
  波束の波長 2π/k が格子の間隔の数倍しかないと、(i) の次数は 2 からずれる（ここでは 2π/40≈0.16 で、
  a≤0.005 なので当てはまらない）。
不合格が出たら、基準を変えずにそのまま報告する。
"""
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp

XSTAR, TEND, AMP = 0.6, 0.5, 0.01


def initial(seed, x):
    rng = np.random.default_rng(seed)
    x0, w, k = rng.uniform(0.2, 0.3), rng.uniform(0.05, 0.08), rng.uniform(20, 40)
    s = x - x0
    g = AMP * np.exp(-(s / w) ** 2)
    u = g * np.cos(k * s)
    du = g * (-2 * s / w**2 * np.cos(k * s) - k * np.sin(k * s))
    u[0] = u[-1] = 0.0
    v = -du
    v[0] = v[-1] = 0.0
    return u, v


def acc(u, a):
    r = np.zeros_like(u)
    r[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / a**2
    return r


def total_energy(u, v, a):
    return 0.5 * a * np.sum(v**2) + 0.5 * np.sum(np.diff(u) ** 2) / a


def right_energy(u, v, a, i):
    kin = 0.5 * a * (np.sum(v[i:] ** 2) - 0.5 * v[i] ** 2 - 0.5 * v[-1] ** 2)
    pot = 0.5 * np.sum(np.diff(u[i:]) ** 2) / a
    return kin + pot


def string_run(seed, N, tend):
    a = 1.0 / N
    x = np.linspace(0, 1, N + 1)
    u, v = initial(seed, x)
    i = int(round(XSTAR * N))
    dt = 0.5 * a
    nstep = int(round(tend / dt))
    flux = np.empty(nstep + 1)
    U = np.empty(nstep + 1)
    E = np.empty(nstep + 1)
    er0 = right_energy(u, v, a, i)
    f = acc(u, a)
    for n in range(nstep + 1):
        flux[n] = -v[i] * (u[i + 1] - u[i - 1]) / (2 * a)
        U[n] = 0.5 * np.sum(np.diff(u) ** 2) / a
        E[n] = total_energy(u, v, a)
        if n == nstep:
            break
        v = v + 0.5 * dt * f
        u = u + dt * v
        f = acc(u, a)
        v = v + 0.5 * dt * f
    J = dt * (flux.sum() - 0.5 * (flux[0] + flux[-1]))
    return J, right_energy(u, v, a, i) - er0, U, E


def diffusion_run(seed, D=0.01, N=256):
    rng = np.random.default_rng(seed)
    x = np.arange(N) / N
    u0 = sum((rng.standard_normal() * np.cos(2 * np.pi * n * x)
              + rng.standard_normal() * np.sin(2 * np.pi * n * x)) / n for n in range(1, 9))
    h = 1.0 / N
    rhs = lambda t, u: D * (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / h**2
    base = np.linspace(0, 1, 101)
    d = 1e-4
    times = np.unique(np.concatenate([base, base[1:-1] - d, base[1:-1] + d, [1 - d, 1 + d]]))
    sol = solve_ivp(rhs, (0, times[-1]), u0, t_eval=times, method="RK45", rtol=1e-10, atol=1e-12)
    k = 2j * np.pi * np.fft.fftfreq(N, d=h)

    def F(u):
        ux = np.real(np.fft.ifft(k * np.fft.fft(u)))
        return 0.5 * D * np.mean(ux**2)

    def rate(u):
        uxx = np.real(np.fft.ifft(k**2 * np.fft.fft(u)))
        return -np.mean((D * uxx) ** 2)

    at = lambda t: sol.y[:, int(np.argmin(np.abs(times - t)))]
    Fs = np.array([F(at(t)) for t in base])
    rel = max(abs((F(at(t + d)) - F(at(t - d))) / (2 * d) - rate(at(t))) / abs(rate(at(t)))
              for t in base[1:])
    return int(np.sum(np.diff(Fs) > 0)), rel, Fs[0], Fs[-1]


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    ok = True
    for seed in (1, 2, 3):
        errs = []
        for N in (200, 400, 800):
            J, dE, _, E = string_run(seed, N, TEND)
            errs.append(abs(J - dE) / E[0])
        o1, o2 = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
        p1 = 1.7 <= o1 <= 2.3 and 1.7 <= o2 <= 2.3 and errs[2] < 1e-3
        print(f"(i) seed {seed}: J/E={J/E[0]:.4f} dE/E={dE/E[0]:.4f} e={errs[0]:.2e},{errs[1]:.2e},{errs[2]:.2e} "
              f"order={o1:.2f},{o2:.2f} {'PASS' if p1 else 'FAIL'}")
        ninc, rel, F0, F1 = diffusion_run(seed)
        p2 = ninc == 0 and rel < 2e-2
        print(f"(ii) seed {seed}: increases={ninc} max_rel={rel:.2e} F {F0:.4f}->{F1:.4f} {'PASS' if p2 else 'FAIL'}")
        _, _, U, E = string_run(seed, 800, 2.0)
        up = np.sum(np.clip(np.diff(U), 0, None)) / E[0]
        var = np.max(np.abs(E / E[0] - 1))
        p3 = up > 0.10 and var < 1e-3
        print(f"(iii) seed {seed}: U increase total/E={up:.3f} energy variation={var:.2e} {'PASS' if p3 else 'FAIL'}")
        ok = ok and p1 and p2 and p3
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
