# -*- coding: utf-8 -*-
"""PR7 設計書の数値実験 D24（反射Brown運動）と D25（Kalman–Bucyフィルタ）。

実行: python -u s7_sim_d.py
"""
import sys
import time
import numpy as np
from math import sqrt, pi
from scipy.special import erfc
from numba import njit


def seq(e):
    return np.random.SeedSequence(20261223, spawn_key=(3, e))


def report(name, est, se, th, B=0.0, wrong=None):
    z = (est - th) / se
    line = f"  {name:44s} est={est: .5f} SE={se:.5f} theory={th: .5f} z={z:+.2f} {'OK' if abs(est - th) <= 4 * se + B else 'NG'}"
    if wrong is not None:
        line += f" | wrong={wrong:.5f} {'rejected' if abs(est - wrong) > 4 * se + B else 'NOT rejected'}"
    print(line)


@njit
def reflect(rng, mu, sg, h, n, R, bridge):
    """0で反射する dX=-mu dt+sg dW+dl。bridge=True なら刻み内の最小値を厳密に生成。"""
    X = np.empty(R); Lt = np.empty(R)
    for r in range(R):
        x = 0.0; l = 0.0
        for k in range(n):
            d = -mu * h + sg * np.sqrt(h) * rng.standard_normal()
            y = x + d
            if bridge:
                u = 1.0 - rng.random()
                mn = 0.5 * (x + y - np.sqrt((y - x) ** 2 - 2 * sg * sg * h * np.log(u)))
            else:
                mn = y
            dl = max(0.0, -mn)
            l += dl
            x = y + dl
        X[r] = x; Lt[r] = l
    return X, Lt


def d24():
    print("D24 reflected BM: E l_1 = sqrt(2/pi) = %.6f" % sqrt(2 / pi))
    kids = seq(24).spawn(8)
    i = 0
    for h in (0.04, 0.01, 0.0025):
        n = int(round(1 / h))
        th = sqrt(h / (2 * pi)) * np.sum(1 / np.sqrt(np.arange(1, n + 1)))        # Spitzerの恒等式
        rng = np.random.default_rng(kids[i]); i += 1
        _, L = reflect(rng, 0.0, 1.0, h, n, 200000, False)
        report(f"projected Euler h={h}: E l_1 (Spitzer)", L.mean(), L.std() / sqrt(L.size), th, 0.0, sqrt(2 / pi))
        print("      bias=%.5f, zeta(1/2)sqrt(h/2pi)=%.5f" % (th - sqrt(2 / pi), -1.4603545 * sqrt(h / 2 / pi)))
    rng = np.random.default_rng(kids[i]); i += 1
    X, L = reflect(rng, 0.0, 1.0, 0.04, 25, 200000, True)
    report("bridge scheme h=0.04: E l_1", L.mean(), L.std() / sqrt(L.size), sqrt(2 / pi))
    # ドリフト -1: 定常分布は率 2 の指数分布
    h, T = 0.05, 20
    n = int(T / h)
    rng = np.random.default_rng(kids[i]); i += 1
    X, _ = reflect(rng, 1.0, 1.0, h, n, 200000, True)
    report("drift -1, bridge: E X (Exp(2))", X.mean(), X.std() / sqrt(X.size), 0.5, 0.0, 1.0)
    report("drift -1, bridge: P(X>1)", np.mean(X > 1), sqrt(np.exp(-2) * (1 - np.exp(-2)) / X.size), np.exp(-2))
    k = np.arange(1, 20001)
    m, s = -h * k, np.sqrt(h * k)                                                 # E S_k^+/k の和
    Phi = lambda z: 0.5 * erfc(-z / sqrt(2)); ph = lambda z: np.exp(-z * z / 2) / sqrt(2 * pi)
    thE = np.sum((m * Phi(m / s) + s * ph(m / s)) / k)
    rng = np.random.default_rng(kids[i]); i += 1
    X, _ = reflect(rng, 1.0, 1.0, h, n, 200000, False)
    report(f"drift -1, projected h={h}: E X (Spitzer)", X.mean(), X.std() / sqrt(X.size), thE, 0.0, 0.5)
    print("      P(X=0): projected %.4f, continuous 0" % np.mean(X == 0))


@njit
def kbf(rng, a, b, c, r, K, h, nb, ns, M):
    out = np.empty(M); inn = np.empty(M)
    sh = np.sqrt(h); sr = np.sqrt(r)
    for j in range(M):
        x = 0.0; m = 0.0; s = 0.0; prev = 0.0; ac = 0.0; v = 0.0
        for k in range(nb + ns):
            dy = c * x * h + sr * sh * rng.standard_normal()
            nu = dy - c * m * h
            if k >= nb:
                e = x - m; s += e * e
                ac += nu * prev; v += nu * nu
            prev = nu
            x += a * x * h + b * sh * rng.standard_normal()
            m += a * m * h + K * nu
        out[j] = s / ns; inn[j] = ac / v
    return out, inn


def d25():
    a, b, c, r = -1.0, 1.0, 2.0, 0.5
    P = (a * r + sqrt(a * a * r * r + b * b * c * c * r)) / c ** 2
    print("D25 Kalman-Bucy a=-1,b=1,c=2,r=.5: P_inf=%.6f, no-observation variance=%.4f" % (P, b * b / (-2 * a)))
    kids = seq(25).spawn(6)
    i = 0
    h = 0.01
    for name, K in (("optimal gain", P * c / r), ("gain x2", 2 * P * c / r), ("gain /2", P * c / r / 2)):
        g = a - K * c
        th = (b * b + K * K * r) / (-2 * g - g * g * h)                           # 離散化した誤差方程式の厳密な定常分散
        rng = np.random.default_rng(kids[i]); i += 1
        e, inn = kbf(rng, a, b, c, r, K, h, 1000, 50000, 200)
        report(f"{name}: MSE (cont {(b * b + K * K * r) / (-2 * g):.4f})", e.mean(), e.std(ddof=1) / sqrt(200), th, 0.0,
               None if name == "optimal gain" else P / (1 - 1.5 * h))
        print("      lag-1 innovation correlation = %.5f (SE %.5f)" % (inn.mean(), inn.std(ddof=1) / sqrt(200)))
    for rr in (1e-4, 1e-2, 1, 1e2, 1e4):
        print("   r=%g: P_inf=%.6f, |b|sqrt(r)/|c|=%.6f" % (rr, (a * rr + sqrt(a * a * rr * rr + b * b * c * c * rr)) / c ** 2, b * sqrt(rr) / c))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t = time.time(); d24(); print("  time %.1fs" % (time.time() - t))
    t = time.time(); d25(); print("  time %.1fs" % (time.time() - t))
