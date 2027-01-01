# -*- coding: utf-8 -*-
"""PR7 設計書の数値実験 D20（Cauchyノイズと4次ポテンシャル）と D21（切替拡散）。

実行: python -u s7_sim_b.py
"""
import time
import numpy as np
from math import sqrt, exp, cos, sin
from scipy.integrate import quad
from numba import njit


def seq(exp_):
    return np.random.SeedSequence(20261223, spawn_key=(3, exp_))


def report(name, est, se, th, B=0.0, wrong=None):
    z = (est - th) / se
    ok = abs(est - th) <= 4 * se + B
    line = f"  {name:42s} est={est: .5f} SE={se:.5f} theory={th: .5f} z={z:+.2f} {'OK' if ok else 'NG'}"
    if wrong is not None:
        bad = abs(est - wrong) > 4 * se + B
        line += f" | wrong={wrong:.5f} {'rejected' if bad else 'NOT rejected'}"
    print(line)


# ---------------------------------------------------------------- D20
@njit
def cubic(rng, h, nb, ns, thin, cauchy):
    """Strang分割: x'=-x^3 の厳密な流れ(h/2) → 雑音(h) → 流れ(h/2)。分割後の点を観測。
    1刻みに 1/sqrt(h) を超えるジャンプが来る確率は約 (2/pi)h^1.5 で、その直後の観測点は
    ジャンプの大きさによらず ±1/sqrt(h) に集まる。偏りの見積もりを B=h^1.5 とする根拠。
    合否は h=0.02 で判定し、h=0.1, 0.05 は偏りの大きさを見るために走らせる。"""
    x = 0.0
    c1 = 0.0; c2 = 0.0; p1 = 0.0; near0 = 0.0; near7 = 0.0; m = 0
    for k in range(nb + ns):
        x = x / np.sqrt(1 + x * x * h)
        if cauchy:
            x += h * np.tan(np.pi * (rng.random() - 0.5))
        else:
            x += np.sqrt(2 * h) * rng.standard_normal()
        x = x / np.sqrt(1 + x * x * h)
        if k >= nb and k % thin == 0:
            c1 += np.cos(x); c2 += np.cos(2 * x)
            a = abs(x)
            p1 += a > 1
            near0 += a < 0.1
            near7 += abs(a - 1 / np.sqrt(2)) < 0.05
            m += 1
    return c1 / m, c2 / m, p1 / m, near0 / m, near7 / m


def d20():
    p = lambda x: 1 / (np.pi * (1 - x ** 2 + x ** 4))
    phi = lambda k: exp(-k / 2) * (cos(sqrt(3) / 2 * k) + sin(sqrt(3) / 2 * k) / sqrt(3))
    P1 = 2 * quad(p, 1, np.inf)[0]
    n0 = quad(p, -0.1, 0.1)[0]
    a = 1 / sqrt(2)
    n7 = 2 * quad(p, a - 0.05, a + 0.05)[0]
    print("D20 dX=-X^3dt+dL (Cauchy). p=1/(pi(1-x^2+x^4)).  p(1/sqrt2)/p(0)=%.4f, E X^2=%.6f, P(|X|>1)=%.5f"
          % (p(a) / p(0), 2 * quad(lambda x: x * x * p(x), 0, np.inf)[0], P1))
    Z = quad(lambda x: exp(-x ** 4 / 4), -np.inf, np.inf)[0]
    g = lambda f, lo, hi: quad(lambda x: f(x) * exp(-x ** 4 / 4) / Z, lo, hi)[0]
    boltz = (g(np.cos, -np.inf, np.inf), g(lambda x: np.cos(2 * x), -np.inf, np.inf), 2 * g(lambda x: 1, 1, np.inf),
             g(lambda x: 1, -0.1, 0.1), 2 * g(lambda x: 1, a - 0.05, a + 0.05))
    th = (phi(1), phi(2), P1, n0, n7)
    names = ("E cos X", "E cos 2X", "P(|X|>1)", "P(|X|<0.1)", "P(||X|-0.707|<0.05)")
    kids = seq(20).spawn(4)
    for h, s in zip((0.1, 0.05, 0.02), kids):
        rng = np.random.default_rng(s)
        R, T = 100, 4000
        r = np.array([cubic(rng, h, int(20 / h), int(T / h), max(1, int(0.2 / h)), True) for _ in range(R)])
        m, se = r.mean(0), r.std(0, ddof=1) / sqrt(R)
        print(f"  h={h}  (B=h^1.5={h ** 1.5:.5f})")
        for j in range(5):
            report(names[j], m[j], se[j], th[j], h ** 1.5, boltz[j])
        print("   ratio of densities near 0.707 and 0: %.4f (theory window ratio %.4f)" % (m[4] / m[3], n7 / n0))
    rng = np.random.default_rng(kids[3])
    r = np.array([cubic(rng, 0.02, 1000, 100000, 10, False) for _ in range(50)])
    print("  negative control (sqrt2 dW): ratio near 0.707 / 0 = %.4f (Boltzmann %.4f)" % (r[:, 4].mean() / r[:, 3].mean(), boltz[4] / boltz[3]))
    # 失敗条件: 陽的Euler
    rng = np.random.default_rng(seq(1020))
    for h in (0.1, 0.02):
        x = np.zeros(20000);
        with np.errstate(all='ignore'):
            for _ in range(int(10 / h)):
                x = x - h * x ** 3 + h * np.tan(np.pi * (rng.random(x.size) - 0.5))
        print(f"  explicit Euler h={h}, T=10: fraction of non-finite paths = {np.mean(~np.isfinite(x)):.3f}")


# ---------------------------------------------------------------- D21
@njit
def switch(rng, s, d, kon, koff, sig, T, m):
    out = np.empty(m)
    for i in range(m):
        on = rng.random() < kon / (kon + koff)
        x = 0.0
        t = 0.0
        while t < T:
            w = rng.standard_exponential() / (koff if on else kon)
            u = min(w, T - t)
            tar = s / d if on else 0.0
            e = np.exp(-d * u)
            x = tar + (x - tar) * e + sig * np.sqrt((1 - e * e) / (2 * d)) * rng.standard_normal()
            t += u
            on = not on
        out[i] = x
    return out


def sw_theory(s, d, kon, koff, sig):
    pi = kon / (kon + koff)
    K = kon + koff
    v = sig ** 2 / (2 * d) + (s / d) ** 2 * pi * (1 - pi) * d / (d + K)
    white = sig ** 2 / (2 * d) + s ** 2 * pi * (1 - pi) / (d * K)
    return s * pi / d, v, white


def d21():
    print("D21 switching diffusion dX=(sI-dX)dt+sigma dW, exact simulation, T=25, 4e5 samples (B=0)")
    s, d, sig = 4.0, 1.0, 0.5
    kids = seq(21).spawn(3)
    for (kon, koff), sd in zip(((0.3, 0.6), (3.0, 6.0), (0.05, 0.1)), kids):
        rng = np.random.default_rng(sd)
        T = 25.0
        x = switch(rng, s, d, kon, koff, sig, T, 400000)
        m, v, white = sw_theory(s, d, kon, koff, sig)
        n = x.size
        vv = x.var()
        se = sqrt((np.mean((x - x.mean()) ** 4) - vv ** 2) / n)
        report(f"kon={kon},koff={koff}: mean", x.mean(), sqrt(vv / n), m)
        report("   variance", vv, se, v, 0.0, white)
        hist, e = np.histogram(x, bins=np.arange(-2, 6.4, 0.4), density=True)
        pk = [round(float((e[i] + e[i + 1]) / 2), 1) for i in range(1, len(hist) - 1) if hist[i] > hist[i - 1] and hist[i] > hist[i + 1]]
        print("   local maxima of histogram:", pk)


if __name__ == "__main__":
    t = time.time(); d20(); print("  time %.1fs" % (time.time() - t))
    t = time.time(); d21(); print("  time %.1fs" % (time.time() - t))
