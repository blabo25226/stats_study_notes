# -*- coding: utf-8 -*-
"""設計書 S8（SPDE）の検算 2: モンテカルロ計算（シード固定）。

A: 確率Allen-Cahn方程式（(0,pi)、Dirichlet）の時間強誤差。指数Eulerと線形陰的Euler
B: 同じノイズで駆動した2つの解の差 ||X-Y||^2 <= 2pi/t
C: F(u)=u^2、加法的ノイズの爆発時間と1次元SDEによる上界
D: 輸送ノイズの確率的放物性
E: スペクトルMLE（拡散係数と反応率）
使い方: python s8_check2.py A   （引数なしなら全部）
"""
import sys
import numpy as np

pi = np.pi
SEED = 20261224
which = sys.argv[1] if len(sys.argv) > 1 else "ABCDE"
streams = dict(zip("ABCDE", np.random.SeedSequence(SEED).spawn(5)))


def modes(N, J, L=pi):
    k = np.arange(1, N + 1)
    x = np.arange(1, J) * L / J
    E = np.sqrt(2 / L) * np.sin(np.outer(k, x) * pi / L)
    return (k * pi / L) ** 2, E, L / J


if "A" in which:
    rng = np.random.default_rng(streams["A"])
    N, J, R, T = 128, 192, 48, 0.5
    lam, E, dx = modes(N, J)
    F = lambda X: ((lambda u: u - u ** 3)(X @ E)) @ E.T * dx
    nf = 2 ** 12                      # 全区間の細かい刻みの数
    dtf = T / nf
    levels = [2 ** 3, 2 ** 4, 2 ** 5, 2 ** 6, 2 ** 7]
    X0 = rng.standard_normal((R, N)) / np.sqrt(2 * lam)
    ref = X0.copy()
    ee = {m: X0.copy() for m in levels}
    ie = {m: X0.copy() for m in levels}
    conv = {m: np.zeros((R, N)) for m in levels}
    inc = {m: np.zeros((R, N)) for m in levels}
    ef = np.exp(-lam * dtf)
    ph = -np.expm1(-lam * dtf) / lam
    # (dB, ∫e^{-lam(dt-s)}dB) の同時分布
    v12, v22 = ph, -np.expm1(-2 * lam * dtf) / (2 * lam)
    l21 = v12 / np.sqrt(dtf)
    l22 = np.sqrt(np.maximum(v22 - l21 ** 2, 0))
    for n in range(1, nf + 1):
        z1, z2 = rng.standard_normal((2, R, N))
        dB = np.sqrt(dtf) * z1
        I = l21 * z1 + l22 * z2
        ref = ef * ref + ph * F(ref) + I
        for m in levels:
            conv[m] = ef * conv[m] + I
            inc[m] += dB
            if n % (nf // m) == 0:
                h = T / m
                ee[m] = np.exp(-lam * h) * ee[m] - np.expm1(-lam * h) / lam * F(ee[m]) + conv[m]
                ie[m] = (ie[m] + h * F(ie[m]) + inc[m]) / (1 + lam * h)
                conv[m] = np.zeros((R, N))
                inc[m] = np.zeros((R, N))
    print(f"[A] N={N}, R={R}, 参照解の刻み {dtf:.2e}")
    h = np.array([T / m for m in levels])
    eE = np.array([np.sqrt(np.mean(np.sum((ee[m] - ref) ** 2, 1))) for m in levels])
    eI = np.array([np.sqrt(np.mean(np.sum((ie[m] - ref) ** 2, 1))) for m in levels])
    for a in zip(h, eE, eI):
        print("  h=%.5f  指数Euler %.3e  陰的Euler %.3e" % a)
    sE, sI = np.polyfit(np.log(h), np.log(eE), 1)[0], np.polyfit(np.log(h), np.log(eI), 1)[0]
    print(f"  傾き 指数Euler {sE:.3f}（期待 1 近く）  陰的Euler {sI:.3f}（期待 1/4）")
    assert abs(sI - 0.25) < 0.06 and sE > 0.75

if "B" in which:
    rng = np.random.default_rng(streams["B"])
    N, J = 32, 96
    lam, E, dx = modes(N, J)
    dt = 1e-3
    e, ph = np.exp(-lam * dt), -np.expm1(-lam * dt) / lam
    s = np.sqrt(-np.expm1(-2 * lam * dt) / (2 * lam))
    R = 32
    X = np.zeros((R, N)); Y = np.zeros((R, N))
    X[:, 0], Y[:, 0] = 4.0, -4.0
    F = lambda X: ((lambda u: u - u ** 3)(X @ E)) @ E.T * dx
    print("[B] 同じノイズの2解の距離の2乗と上界 1/(1/d0+t/(2pi))")
    d0 = 64.0
    for n in range(1, 20001):
        dW = s * rng.standard_normal((R, N))
        X = e * X + ph * F(X) + dW
        Y = e * Y + ph * F(Y) + dW
        t = n * dt
        if n in (100, 1000, 5000, 10000, 20000):
            d = np.sum((X - Y) ** 2, 1)
            bd = 1 / (1 / d0 + t / (2 * pi))
            print(f"  t={t:5.1f}  max={d.max():.3e}  平均={d.mean():.3e}  上界={bd:.3e}")
            assert d.max() <= bd * 1.02

if "C" in which:
    rng = np.random.default_rng(streams["C"])
    M, R = 24, 400
    dx = pi / M
    dt = 0.1 * dx ** 2
    x = np.arange(1, M) * dx
    phi = 0.5 * np.sin(x)
    u = np.zeros((R, M - 1))
    z = np.zeros(R)
    Tu = np.full(R, np.nan); Tz = np.full(R, np.nan)
    lam1 = 4 / dx ** 2 * np.sin(dx / 2) ** 2
    t = 0.0
    while (np.isnan(Tu).any() or np.isnan(Tz).any()) and t < 400:
        dW = np.sqrt(dt / dx) * rng.standard_normal((R, M - 1))
        au = np.isnan(Tu)
        v = np.pad(u[au], ((0, 0), (1, 1)))
        u[au] = u[au] + dt * ((v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / dx ** 2 + u[au] ** 2) + dW[au]
        az = np.isnan(Tz)
        z[az] = z[az] + dt * (z[az] ** 2 - lam1 * z[az]) + (dW[az] @ phi) * dx
        t += dt
        yb = (u @ phi) * dx
        Tu[au & (yb > 100)] = t
        Tz[az & (z > 100)] = t
    print("[C] 爆発時刻（第1モードの加重平均 >100 で判定）")
    print(f"  打ち切り: SPDE {np.isnan(Tu).sum()}本, 比較SDE {np.isnan(Tz).sum()}本 / {R}")
    print(f"  平均: SPDE {np.nanmean(Tu):.3f}±{np.nanstd(Tu)/np.sqrt(R):.3f}, 比較SDE {np.nanmean(Tz):.3f}±{np.nanstd(Tz)/np.sqrt(R):.3f}")
    print("  道ごとに T_SPDE<=T_SDE:", bool(np.all(Tu[~np.isnan(Tz)] <= Tz[~np.isnan(Tz)] + 1e-9)))
    assert not np.isnan(Tu).any() and not np.isnan(Tz).any()
    assert np.all(Tu <= Tz + 1e-9)

if "D" in which:
    rng = np.random.default_rng(streams["D"])
    print("[D] du=u_xx dt+g u_x dB のモード |u_k(t)|^2=exp((g^2-2)k^2 t)（ノイズによらない）")
    kk, T = 3, 0.2
    for g in (1.0, 1.8):
        n, R = 200000, 20
        dt = T / n
        dB = np.sqrt(dt) * rng.standard_normal((n, R))
        logu = np.sum(np.log(1 - kk ** 2 * dt + 1j * kk * g * dB), axis=0)
        a = np.exp(2 * logu.real)
        th = np.exp((g * g - 2) * kk ** 2 * T)
        se = a.std(ddof=1) / np.sqrt(R)
        print(f"  g={g}: EM {a.mean():.4f}±{se:.4f}  公式 {th:.4f}")
        assert abs(a.mean() - th) < 4 * se + 0.005 * th and a.std() / a.mean() < 0.05

if "E" in which:
    rng = np.random.default_rng(streams["E"])
    print("[E] スペクトルMLE。T=1、theta=1（拡散係数）、rho=0（反応率）")
    T, dt, R = 1.0, 2.5e-4, 2000
    Ns = (2, 4, 8, 16)
    k = np.arange(1, Ns[-1] + 1)
    lam = k ** 2.0
    e = np.exp(-lam * dt)
    # 観測は離散だが、∫x dx=(x_T^2-x_0^2-T)/2（二次変分 T は既知）、∫x^2dt は台形則で近似
    s = np.sqrt(-np.expm1(-2 * lam * dt) / (2 * lam))
    x = rng.standard_normal((R, len(k))) / np.sqrt(2 * lam)
    x0 = x.copy()
    S = 0.5 * x ** 2 * dt
    n = int(round(T / dt))
    for i in range(1, n + 1):
        x = e * x + s * rng.standard_normal(x.shape)
        S += x ** 2 * dt * (0.5 if i == n else 1.0)
    xi = (x ** 2 - x0 ** 2 - T) / 2
    sd1, sd2 = [], []
    for N in Ns:
        th = -np.sum(lam[:N] * xi[:, :N], 1) / np.sum(lam[:N] ** 2 * S[:, :N], 1)
        rho = np.sum(xi[:, :N] + lam[:N] * S[:, :N], 1) / np.sum(S[:, :N], 1)
        I1, I2 = T / 2 * lam[:N].sum(), T * np.sum(1 / (2 * lam[:N]))
        sd1.append(th.std()); sd2.append(rho.std())
        print(f"  N={N:2d}: sd(theta)={th.std():.4f} (I^-1/2={I1**-0.5:.4f})  sd(rho)={rho.std():.3f} (I^-1/2={I2**-0.5:.3f})")
    print("  theta の sd の比 N=8→16:", round(sd1[3] / sd1[2], 3), "（2^{-3/2}=0.354）  rho の比:", round(sd2[3] / sd2[2], 3))
    assert abs(sd1[3] / sd1[2] - 0.354) < 0.05 and sd2[3] / sd2[2] > 0.9
print("指定した項目はすべて合格")
