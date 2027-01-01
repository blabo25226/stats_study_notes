# -*- coding: utf-8 -*-
"""PR7 設計書の数値実験 D22（平均場模型）と D23（線形BSDEと二次増大BSDE）。

実行: python -u s7_sim_c.py （D23だけなら引数 d23）
"""
import sys
import time
import numpy as np
from math import sqrt, exp, gamma, log
from scipy.integrate import quad
from scipy.optimize import brentq
from numba import njit


def seq(e):
    return np.random.SeedSequence(20261223, spawn_key=(3, e))


def report(name, est, se, th, B=0.0, wrong=None):
    z = (est - th) / se
    line = f"  {name:40s} est={est: .5f} SE={se:.5f} theory={th: .5f} z={z:+.2f} {'OK' if abs(est - th) <= 4 * se + B else 'NG'}"
    if wrong is not None:
        line += f" | wrong={wrong:.5f} {'rejected' if abs(est - wrong) > 4 * se + B else 'NOT rejected'}"
    print(line)


# ---------------------------------------------------------------- D22
# dX^i = (X^i-(X^i)^3-theta(X^i-mean))dt + sigma dW^i, theta=1。V0+theta x^2/2 = x^4/4
def single(m, sg, theta=1.0, k=0):
    b = 2 / sg ** 2
    f = lambda x: exp(-b * (x ** 4 / 4 - x ** 2 / 2 + theta * x ** 2 / 2 - theta * m * x))
    return quad(lambda x: x ** k * f(x), -6, 6, limit=200)[0]


def mstar(sg):
    g = lambda m: single(m, sg, k=1) / single(m, sg) - m
    return brentq(g, 1e-3, 2) if g(1e-3) > 0 else 0.0


def finiteN(sg, N, theta=1.0):
    """Gibbs分布 exp(-beta(sum V - theta/(2N)(sum x)^2)) の E[(mean)^2] を Gauss積分の線形化で厳密に求める。"""
    b = 2 / sg ** 2
    ms = np.linspace(-2.5, 2.5, 2001)
    lz = np.array([log(single(m, sg, theta)) for m in ms])
    lw = N * (lz - b * theta * ms ** 2 / 2)
    w = np.exp(lw - lw.max())
    return (w * ms ** 2).sum() / w.sum() - 1 / (N * b * theta)


@njit
def mf(rng, N, sg, h, nb, ns, x0):
    """Leimkuhler–Matthews法（加法的雑音の定常分布に対して2次精度）。"""
    x = np.full(N, x0)
    xi = rng.standard_normal(N)
    s2 = 0.0
    c = sg * np.sqrt(h) / 2
    for k in range(nb + ns):
        m = x.mean()
        for i in range(N):
            e = rng.standard_normal()
            x[i] += h * (x[i] - x[i] ** 3 - (x[i] - m)) + c * (xi[i] + e)
            xi[i] = e
        if k >= nb:
            s2 += x.mean() ** 2
    return s2 / ns


def d22():
    sc = 2 * sqrt(2) * gamma(0.75) / gamma(0.25)
    print("D22 mean-field model theta=1: sigma_c = %.6f" % sc)
    for s_ in (0.7, 0.9, 0.95, 0.96, 1.3):
        print("   sigma=%.2f  m*=%.5f  2Var_0/sigma^2=%.4f" % (s_, mstar(s_), 2 / s_ ** 2 * single(0, s_, k=2) / single(0, s_)))
    kids = seq(22).spawn(6)
    N, h, R = 64, 0.02, 200
    for (sg, sd) in zip((0.7, sc, 1.3), kids):
        rng = np.random.default_rng(sd)
        r = np.array([mf(rng, N, sg, h, 2000, 5000, 0.5) for _ in range(R)])
        v0 = single(0, sg, k=2) / single(0, sg)
        th = finiteN(sg, N)
        report(f"sigma={sg:.3f}, N=64: E mean^2", r.mean(), r.std(ddof=1) / sqrt(R), th, h ** 2, v0 / N)
        chi = v0 / (1 - 2 * v0 / sg ** 2) if 2 * v0 / sg ** 2 < 1 - 1e-9 else float('nan')
        print("      N->inf: m*^2=%.5f, v0/(1-2 v0/sg^2)/N=%.5f ; exact N=256,1024: %.5f %.5f" % (mstar(sg) ** 2, chi / N, finiteN(sg, 256), finiteN(sg, 1024)))
    a, b_ = finiteN(sc, 1024), finiteN(sc, 4096)
    print("   at sigma_c: E mean^2 ~ N^(-p), p=%.3f (mean-field critical value 1/2)" % (log(a / b_) / log(4)))
    # 失敗条件: 閉じ込めなし（線形の引力だけ）では重心が自由拡散
    rng = np.random.default_rng(kids[5])
    x = np.zeros((4000, 50))
    for _ in range(1000):
        x += -(x - x.mean(1, keepdims=True)) * 0.01 + 0.1 * rng.standard_normal(x.shape)
    v = x.mean(1).var()
    report("no confinement: Var mean at T=10, N=50", v, 10 / 50 * sqrt(2 / 4000), 10 / 50)


# ---------------------------------------------------------------- D23
def lsmc(rng, M, n, T, gT, f, deg):
    """陽的な後ろ向きEuler法。W の多項式への最小二乗回帰。1本の推定値 Y_0, Z_0 を返す。"""
    h = T / n
    dW = sqrt(h) * rng.standard_normal((n, M))
    W = np.vstack([np.zeros(M), np.cumsum(dW, 0)])
    Y = gT(W[-1])
    for i in range(n - 1, 0, -1):
        A = np.vander(W[i], deg + 1)
        G = A.T @ A                          # 基底は3個以下なので正規方程式で足りる
        Z = A @ np.linalg.solve(G, A.T @ (Y * dW[i] / h))
        Y = A @ np.linalg.solve(G, A.T @ (Y + h * f(Y, Z)))
    z0 = np.mean(Y * dW[0]) / h
    return np.mean(Y + h * f(Y, z0)), z0


def d23():
    a, b, c, T = 0.3, 0.7, 0.5, 1.0
    cont = b * T * exp(a * T) + c * (exp(a * T) - 1) / a
    print("D23 linear BSDE a=.3 b=.7 c=.5 xi=W_T: Y0=%.6f, Z0=e^{aT}=%.6f" % (cont, exp(a * T)))
    kids = seq(23).spawn(4)
    n, M, R = 20, 10000, 60
    h = T / n
    al, be = 1.0, 0.0                       # Y_i = al*W_i + be（離散化した方程式の厳密解）
    for _ in range(n):
        al, be = al * (1 + a * h), be * (1 + a * h) + h * (b * al + c)
    rng = np.random.default_rng(kids[0])
    r = np.array([lsmc(rng, M, n, T, lambda w: w, lambda y, z: a * y + b * z + c, 1) for _ in range(R)])
    m, se = r.mean(0), r.std(0, ddof=1) / sqrt(R)
    report("n=20 Y0 (discrete exact)", m[0], se[0], be, 0.0, c * (exp(a * T) - 1) / a)
    report("n=20 Z0 (discrete exact)", m[1], se[1], al, 0.0, 1.0)
    for k in (10, 20, 40, 80):
        al, be, h = 1.0, 0.0, T / k
        for _ in range(k):
            al, be = al * (1 + a * h), be * (1 + a * h) + h * (b * al + c)
        print("   discrete Y0 n=%d: %.6f  error %.5f" % (k, be, be - cont))
    # 二次増大 f=z^2/2, xi=lam*W_T^2 : Y0=-(1/2)log(1-2 lam T)
    # Zの回帰係数の標本誤差は f=z^2/2 を上に偏らせる。1段あたり (h/2)*(基底数)*E[Y^2]/(hM)。
    # これを事前の系統誤差の見積もり B とする（分布の裾による高次の項は無視）。
    M2 = 40000
    for lam, sd in zip((0.1, 0.25), seq(231).spawn(2)):
        n = 40
        h = T / n
        A, B, bias = lam, 0.0, 0.0
        for i in range(n, 0, -1):
            t = i * h
            bias += 3 * (3 * A * A * t * t + 2 * A * B * t + B * B) / (2 * M2)
            A, B = A + 2 * h * A * A, B + A * h
        rng = np.random.default_rng(sd)
        r = np.array([lsmc(rng, M2, n, T, lambda w: lam * w * w, lambda y, z: 0.5 * z * z, 2) for _ in range(R)])
        m, se = r.mean(0), r.std(0, ddof=1) / sqrt(R)
        report(f"quadratic lam={lam}: Y0 (cont {-0.5 * log(1 - 2 * lam):.4f})", m[0], se[0], B, bias, lam * T)
        print("      B=%.5f" % bias)
    for lam in (0.45, 0.6):
        for n in (40, 160, 640):
            A, B, h = lam, 0.0, T / n
            for _ in range(n):
                A, B = A + 2 * h * A * A, B + A * h
            print("   failure: lam=%.2f n=%d discrete Y0=%.4g  (連続: %s)" % (lam, n, B, '%.4f' % (-0.5 * log(1 - 2 * lam)) if lam < 0.5 else 'no solution'))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "d23" not in sys.argv:
        t = time.time(); d22(); print("  time %.1fs" % (time.time() - t))
    t = time.time(); d23(); print("  time %.1fs" % (time.time() - t))
