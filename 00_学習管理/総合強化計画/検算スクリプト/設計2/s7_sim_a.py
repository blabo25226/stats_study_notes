# -*- coding: utf-8 -*-
"""PR7 設計書の数値実験 D18（分数OU過程・分数Brown運動）と D19（線形遅延SDE）。

実行: python -u s7_sim_a.py
判定: |推定 - 理論| <= 4 SE + B。理論値には「離散化した方程式の厳密値」を使うので B=0。
乱数: SeedSequence(20261223, spawn_key=(3, 実験番号))  （3 = 確率解析。割当は設計書 S7 の提案）
"""
import time
import numpy as np
from math import gamma, sin, cos, pi, sqrt
from numba import njit


def seq(exp):
    return np.random.SeedSequence(20261223, spawn_key=(3, exp))


def report(name, est, se, th, wrong=None):
    z = (est - th) / se
    line = f"  {name:44s} est={est: .5f} SE={se:.5f} theory={th: .5f} z={z:+.2f} {'OK' if abs(z) <= 4 else 'NG'}"
    if wrong is not None:
        zw = (est - wrong) / se
        line += f" | wrong={wrong:.5f} z={zw:+.1f} {'rejected' if abs(zw) > 4 else 'NOT rejected'}"
    print(line)


# ---------------------------------------------------------------- D18
def rho(k, H):
    k = np.abs(k).astype(float)
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def fgn(rng, H, n, m):
    """長さ n の分数Gaussノイズ（分散1）を m 本。巡回埋め込み法（厳密）。"""
    r = rho(np.arange(n + 1), H)
    c = np.concatenate([r, r[n - 1:0:-1]])          # 長さ 2n
    lam = np.fft.fft(c).real
    assert lam.min() > -1e-10
    lam = np.clip(lam, 0, None)
    N = 2 * n
    z = rng.standard_normal((m, N)) + 1j * rng.standard_normal((m, N))
    x = np.fft.fft(np.sqrt(lam / N) * z, axis=1)
    return x.real[:, :n]


def d18():
    print("D18 fractional OU: dX=-theta X dt+sigma dB^H, theta=sigma=1, h=0.025, n=512 steps, 4e4 paths")
    ch = seq(18).spawn(3)
    theta, h, n = 1.0, 0.025, 512
    for H, s in zip((0.3, 0.5, 0.7), ch):
        rng = np.random.default_rng(s)
        w = (1 - theta * h) ** np.arange(n - 1, -1, -1)
        G = rho(np.subtract.outer(np.arange(n), np.arange(n)), H)
        th = h ** (2 * H) * w @ G @ w
        xs = np.concatenate([h ** H * fgn(rng, H, n, 4000) @ w for _ in range(10)])
        R = xs.size
        v = np.mean(xs ** 2)
        cont = gamma(2 * H + 1) / (2 * theta ** (2 * H))
        report(f"H={H} Var X (cont. limit {cont:.4f})", v, th * sqrt(2 / R), th,
               None if H == 0.5 else 1 / (2 * theta))
    # 増分相関・二次変分・左端点和
    rng = np.random.default_rng(seq(1018))
    for H in (0.3, 0.7):
        n, R = 1024, 8000
        x = fgn(rng, H, n, R) * (1 / n) ** H
        B = np.cumsum(x, axis=1)
        qv = (x ** 2).sum(1)
        report(f"H={H} E sum dB^2 = n^(1-2H)", qv.mean(), qv.std() / sqrt(R), n ** (1 - 2 * H), 1.0)
        left = (np.concatenate([np.zeros((R, 1)), B[:, :-1]], axis=1) * x).sum(1)
        report(f"H={H} E left Riemann sum", left.mean(), left.std() / sqrt(R), 0.5 * (1 - n ** (1 - 2 * H)), 0.0)
        c = B[:, n // 2 - 1] * (B[:, -1] - B[:, n // 2 - 1])
        report(f"H={H} Cov(B_.5, B_1-B_.5)", c.mean(), c.std() / sqrt(R), 0.5 * (1 - 2 * 0.5 ** (2 * H)), 0.0)


# ---------------------------------------------------------------- D19
def delay_discrete(b, tau, h, sigma=1.0):
    """X_{n+1}=X_n-b h X_{n-L}+sigma sqrt(h) xi の定常共分散 K_0..K_L を線形方程式で解く。"""
    L = int(round(tau / h))
    A = np.zeros((L + 1, L + 1))
    r = np.zeros(L + 1)
    for j in range(L):                       # K_{j+1}-K_j+bh K_{|j-L|}=0
        A[j, j + 1] += 1
        A[j, j] -= 1
        A[j, abs(j - L)] += b * h
    A[L, 0] = b * b * h
    A[L, L] += -2 * b
    r[L] = -sigma ** 2
    K = np.linalg.solve(A, r)
    return K[0], K[L]


@njit
def delay_path(rng, b, L, h, nb, ns):
    buf = np.zeros(L + 1)
    i = 0
    s0 = 0.0
    s1 = 0.0
    sq = np.sqrt(h)
    for k in range(nb + ns):
        x = buf[i]
        xd = buf[(i + 1) % (L + 1)]
        if k >= nb:
            s0 += x * x
            s1 += x * xd
        i = (i + 1) % (L + 1)
        buf[i] = x - b * h * xd + sq * rng.standard_normal()
    return s0 / ns, s1 / ns, buf[i]


def d19():
    print("D19 delay SDE: dX=-b X(t-tau)dt+dW, b=1, h=0.01, 200 paths x T=500 (burn-in 100)")
    b, h = 1.0, 0.01
    kids = seq(19).spawn(3)
    for tau, s in zip((0.5, 1.0, 1.2), kids):
        rng = np.random.default_rng(s)
        L = int(round(tau / h))
        res = np.array([delay_path(rng, b, L, h, 10000, 50000)[:2] for _ in range(200)])
        k0, kL = delay_discrete(b, tau, h)
        cont = (1 + sin(b * tau)) / (2 * b * cos(b * tau))
        small = 1 / (2 * b * (1 - b * tau)) if b * tau < 1 else None
        m, se = res.mean(0), res.std(0, ddof=1) / sqrt(200)
        report(f"tau={tau} Var (cont. {cont:.4f})", m[0], se[0], k0, small if small else 0.5)
        report(f"tau={tau} K(tau) (cont. 0.5)", m[1], se[1], kL)
    for hh in (0.02, 0.01, 0.005):
        print("   discrete exact Var at tau=1, h=%.3f: %.5f  (cont. %.5f)" % (hh, delay_discrete(1, 1, hh)[0], (1 + sin(1)) / (2 * cos(1))))
    rng = np.random.default_rng(seq(1019))
    for T in (20, 40, 80):
        v = np.mean([delay_path(rng, 1.0, 170, h, int(T / h), 1)[2] ** 2 for _ in range(2000)])
        print(f"   failure condition b tau=1.7>pi/2: E X_T^2 at T={T}: {v:.1f}")


if __name__ == "__main__":
    t = time.time(); d18(); print("  time %.1fs" % (time.time() - t))
    t = time.time(); d19(); print("  time %.1fs" % (time.time() - t))
