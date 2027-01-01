"""第7章の数値実験（乱数は使わない）。合格の基準と失敗の条件は、実行の前に下に書き、結果を見た後で変えない。

(i) 円管の拍動流（無次元：R=1, nu=1, rho=1, K=1, omega=alpha**2）
    静止から始め、半径方向の2次中心差分とクランク・ニコルソン法で解く。alpha=1, 4, 12。
    格子 N=50, 100, 200、1周期の刻み数 M=2N。待つ周期の数 P=max(6, ceil(0.7*alpha**2))。
    最後の1周期の流量を式 Q(t)=Re[Qhat*exp(i omega t)] と比べ、err=max|Q_num-Q|/|Qhat| を測る。
    合格：各 alpha で、隣り合う格子の観測次数が [1.8, 2.2]、N=200 の err が 1e-3 未満。
(ii) ストークスの第1問題（nu=1, U=1, t=1）
    高さ H の箱（y=H で u=0）をクランク・ニコルソン法で解く。t=0 の不連続は、
    はじめの2ステップを刻み半分の後退オイラー法4回に置き換えて扱う。H=8, N=200, 400, 800, dt=dy/2。
    合格：erfc(y/2) との最大誤差の観測次数が [1.8, 2.2]、N=800 で 1e-3 未満。
    失敗するはずの条件：H=2（N=200, 同じ dy）では最大誤差が 0.05 を超える。
(iii) 負の対照
    正方形の管（一辺1, G/mu=1）を5点差分で解く。n=32, 64, 128 分割。
    合格：級数の値との相対誤差の観測次数が [1.8, 2.2]、n=128 で 1e-3 未満。
    水力半径を合わせた円管の式 Q_h=1/32 との相対差がどの格子でも 0.10 を超え、n=64 と 128 の Q の相対差が 1e-3 未満。
    alpha=12 で、各時刻にポアズイユ流の式を使った流量の振幅 pi/8 が、(i) の N=200 の振幅の 10 倍を超える。
不合格が出たら、基準を変えずにそのまま本文に書く。
"""
import math
import sys

import numpy as np
import scipy
from scipy.sparse import diags, identity, kron, csc_matrix
from scipy.sparse.linalg import splu, spsolve
from scipy.special import erfc, jv

print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
results = {}


def qhat_exact(alpha):
    z = alpha * np.exp(0.75j * np.pi)
    return np.pi / (1j * alpha**2) * (1 - 2 * jv(1, z) / (z * jv(0, z)))


def pipe_operator(n):
    dr = 1.0 / n
    r = dr * np.arange(n)
    lo = np.zeros(n - 1)
    up = np.zeros(n - 1)
    main = np.full(n, -2.0 / dr**2)
    main[0] = -4.0 / dr**2
    up[0] = 4.0 / dr**2
    for j in range(1, n):
        lo[j - 1] = 1 / dr**2 - 1 / (2 * r[j] * dr)
        if j < n - 1:
            up[j] = 1 / dr**2 + 1 / (2 * r[j] * dr)
    return diags([lo, main, up], [-1, 0, 1], format="csc"), r, dr


def pipe_run(alpha, n):
    omega = alpha**2
    m = 2 * n
    periods = max(6, math.ceil(0.7 * alpha**2))
    dt = 2 * math.pi / omega / m
    A, r, dr = pipe_operator(n)
    I = identity(n, format="csc")
    lu = splu(csc_matrix(I - 0.5 * dt * A))
    B = (I + 0.5 * dt * A).tocsr()
    u = np.zeros(n)
    w = 2 * np.pi * r * dr
    Q = qhat_exact(alpha)
    err = 0.0
    amp = 0.0
    for step in range(periods * m):
        t0, t1 = step * dt, (step + 1) * dt
        f = 0.5 * (math.cos(omega * t0) + math.cos(omega * t1))
        u = lu.solve(B @ u + dt * f)
        if step >= (periods - 1) * m:
            q = w @ u
            err = max(err, abs(q - (Q * np.exp(1j * omega * t1)).real))
            amp = max(amp, abs(q))
    return err / abs(Q), amp, periods


ok_i = True
amp12 = None
for alpha in (1.0, 4.0, 12.0):
    errs = []
    for n in (50, 100, 200):
        e, amp, P = pipe_run(alpha, n)
        errs.append(e)
        if alpha == 12.0 and n == 200:
            amp12 = amp
    orders = [math.log2(errs[k] / errs[k + 1]) for k in range(2)]
    ok = all(1.8 <= o <= 2.2 for o in orders) and errs[-1] < 1e-3
    ok_i &= ok
    print(f"(i) alpha={alpha:g} P={P} err=" + " ".join(f"{e:.3e}" for e in errs)
          + " order=" + " ".join(f"{o:.3f}" for o in orders) + f" pass={ok}")
results["i"] = ok_i


def stokes1(n, H):
    dy = H / n
    dt = dy / 2
    steps = round(1.0 / dt)
    m = n - 1  # 内部の節点
    L = diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)], [-1, 0, 1], format="csc") / dy**2
    b = np.zeros(m)
    b[0] = 1.0 / dy**2  # u(0,t)=1
    I = identity(m, format="csc")
    u = np.zeros(m)
    be = splu(csc_matrix(I - 0.5 * dt * L))
    for _ in range(4):
        u = be.solve(u + 0.5 * dt * b)
    cn = splu(csc_matrix(I - 0.5 * dt * L))
    B = (I + 0.5 * dt * L).tocsr()
    for _ in range(steps - 2):
        u = cn.solve(B @ u + dt * b)
    y = dy * np.arange(1, n)
    return float(np.max(np.abs(u - erfc(y / 2))))


errs = [stokes1(n, 8.0) for n in (200, 400, 800)]
orders = [math.log2(errs[k] / errs[k + 1]) for k in range(2)]
ok_ii = all(1.8 <= o <= 2.2 for o in orders) and errs[-1] < 1e-3
short = stokes1(200, 2.0)
print("(ii) H=8 err=" + " ".join(f"{e:.3e}" for e in errs) + " order=" + " ".join(f"{o:.3f}" for o in orders) + f" pass={ok_ii}")
print(f"(ii) H=2 err={short:.3e} expected>0.05 pass={short > 0.05}")
results["ii"] = ok_ii and short > 0.05


def square_flow(n):
    h = 1.0 / n
    m = n - 1
    D = diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1], format="csc") / h**2
    I = identity(m, format="csc")
    A = csc_matrix(kron(I, D) + kron(D, I))
    u = spsolve(A, np.ones(m * m))
    return float(h * h * u.sum())


k = np.arange(1, 600, 2, dtype=float)
M, N = np.meshgrid(k, k)
series = 64 / np.pi**6 * float(np.sum(1 / (M**2 * N**2 * (M**2 + N**2))))
qs = [square_flow(n) for n in (32, 64, 128)]
errs = [abs(q - series) / series for q in qs]
orders = [math.log2(errs[k_] / errs[k_ + 1]) for k_ in range(2)]
qh = 1.0 / 32
dev = [abs(q - qh) / qh for q in qs]
ok_sq = (all(1.8 <= o <= 2.2 for o in orders) and errs[-1] < 1e-3 and min(dev) > 0.10
         and abs(qs[2] - qs[1]) / qs[2] < 1e-3)
print(f"(iii) series={series:.7f} Q=" + " ".join(f"{q:.7f}" for q in qs)
      + " order=" + " ".join(f"{o:.3f}" for o in orders) + " dev_from_Qh=" + " ".join(f"{d:.4f}" for d in dev) + f" pass={ok_sq}")
ratio = (np.pi / 8) / amp12
print(f"(iii) alpha=12 quasi-steady/numeric amplitude={ratio:.2f} pass={ratio > 10}")
results["iii"] = ok_sq and ratio > 10

print("summary:", results)
sys.exit(0 if all(results.values()) else 1)
