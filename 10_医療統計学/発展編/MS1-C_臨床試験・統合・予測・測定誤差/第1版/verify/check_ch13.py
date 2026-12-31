"""第13章の本文・解答の数値と恒等式。再帰積分は台形則、2回のぞく場合は2変量正規でも確かめる。"""
import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

Phi = norm.cdf
phi = norm.pdf
fails = []


def chk(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def exit_prob(bounds, times, n=3001):
    t = np.asarray(times, float)
    exit_p = 0.0
    xs = dens = None
    for k, tk in enumerate(t):
        lo, hi = bounds[k]
        if k == 0:
            sd = math.sqrt(tk)
            exit_p += float(Phi(lo / sd) + 1.0 - Phi(hi / sd))
            xs = np.linspace(lo, hi, n)
            dens = phi(xs / sd) / sd
            continue
        dt = tk - t[k - 1]
        sd = math.sqrt(dt)
        span = max(abs(lo), abs(hi), 8.0 * math.sqrt(tk))
        xs_new = np.linspace(-span, span, n)
        dx = xs[1] - xs[0]
        w = np.full_like(xs, dx)
        w[0] *= 0.5
        w[-1] *= 0.5
        wd = dens * w
        dens_new = (phi((xs_new[:, None] - xs[None, :]) / sd) / sd) @ wd
        dxn = xs_new[1] - xs_new[0]
        wn = np.full_like(xs_new, dxn)
        wn[0] *= 0.5
        wn[-1] *= 0.5
        total = float(np.sum(dens_new * wn))
        inside = (xs_new >= lo) & (xs_new <= hi)
        mass_in = float(np.sum(dens_new[inside] * wn[inside]))
        exit_p += total - mass_in
        xs = xs_new[inside]
        dens = dens_new[inside]
    return exit_p


def naive(K, c, n=3001):
    t = [(k + 1) / K for k in range(K)]
    bounds = [(-c * math.sqrt(tk), c * math.sqrt(tk)) for tk in t]
    return exit_prob(bounds, t, n=n)


def obf(C, K=5, n=3001):
    t = [(k + 1) / K for k in range(K)]
    return exit_prob([(-C, C) for _ in t], t, n=n)


def bias(t1, c, theta):
    return (1 / t1 - 1) * math.sqrt(t1) * phi((c - theta * t1) / math.sqrt(t1))


def bias_quad(t1, c, theta):
    sd = math.sqrt(t1)

    def dens(x):
        return phi((x - theta * t1) / sd) / sd

    stop, _ = quad(lambda x: (x / t1 - theta) * dens(x), c, c + 12 * sd, epsabs=1e-10)
    cont, _ = quad(lambda x: (x - theta * t1) * dens(x), c - 12 * sd, c, epsabs=1e-10)
    return stop + cont


def run_checks():
    chk("coin", close(0.25 + 0.5 * 0.25, 3 / 8, 1e-15))
    chk("coin single", close(1 / 16, 0.0625, 1e-15))
    chk("corr", close(math.sqrt(4 / 9), 2 / 3, 1e-15))

    c = float(norm.ppf(0.975))
    rho = math.sqrt(0.5)
    cov = [[1.0, rho], [rho, 1.0]]

    def F(a, b):
        return float(multivariate_normal.cdf([a, b], mean=[0.0, 0.0], cov=cov))

    p_cont = F(c, c) - F(c, -c) - F(-c, c) + F(-c, -c)
    p2 = 1.0 - p_cont
    print("2look exact", p2)
    chk("2look grid", close(naive(2, c, n=2001), p2, 5e-4))

    p5 = naive(5, c, n=3001)
    print("naive5", p5)
    chk("naive5 near 0.142", close(p5, 0.142, 0.002))

    p_poc2 = naive(2, 2.176, n=2001)
    print("pocock2 2.176", p_poc2)
    chk("pocock2", close(p_poc2, 0.05, 0.002))

    p_poc = naive(5, 2.413, n=3001)
    print("pocock 2.413", p_poc)
    chk("pocock", close(p_poc, 0.05, 0.002))

    p_obf = obf(2.040, n=3001)
    print("obf 2.040", p_obf)
    chk("obf", close(p_obf, 0.05, 0.002))

    chk("spend a2", close(0.05 * 0.16, 0.008, 1e-15))
    chk("obf spend t=1", close(2 - 2 * Phi(c), 0.05, 1e-12))

    chk("weight var", close((4 + 1 + 1 + 1) / 25, 7 / 25, 1e-15))
    chk("weight cov", close(0.5 * (0.4 + 0.2), 0.3, 1e-15))
    chk("weight broken", abs(0.3 - 7 / 25) > 1e-12)

    print("bias0", bias(0.5, 1.8, 0.0), "bias2", bias(0.5, 1.8, 2.0))
    chk("bias positive", bias(0.5, 1.8, 0.0) > 0 and bias(0.5, 1.8, 2.0) > 0)
    chk("bias two ways", close(bias(0.5, 1.8, 0.0), bias_quad(0.5, 1.8, 0.0), 1e-6))
    chk("bias two ways 2", close(bias(0.5, 1.8, 2.0), bias_quad(0.5, 1.8, 2.0), 1e-6))

    alpha = 0.025
    t1 = 0.5
    c1 = float(norm.ppf(1 - alpha * t1))

    def p_cross(c2, t2, z1_lo, z1_hi):
        rr = math.sqrt(t1 / t2)
        sd = math.sqrt(max(1e-15, 1 - rr * rr))

        def f(z1):
            return phi(z1) * (1 - Phi((c2 - rr * z1) / sd))

        val, _ = quad(f, z1_lo, z1_hi, epsabs=1e-11)
        return val

    def solve_c2(t2, spend):
        lo, hi = 0.5, 4.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if p_cross(mid, t2, -12, c1) > spend:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    c2_late = solve_c2(1.0, alpha * 0.5)
    p1 = 1 - Phi(c1)
    thr = 1.5
    p_adapt = p1 + p_cross(c2_late, 0.75, thr, c1) + p_cross(c2_late, 1.0, -12, thr)
    print("adapt", p_adapt, "c2", c2_late)
    chk("adapt exceeds", p_adapt > alpha + 5e-4)

    z20 = float(norm.ppf(0.8))
    thrZ = math.sqrt(0.5) * (c - z20 * math.sqrt(0.5))
    p_plug = 1 - Phi(thrZ)
    print("plugin", p_plug)
    chk("plugin range", 0.16 < p_plug < 0.18)

    sd = math.sqrt(0.5)
    a = 1.8 / sd
    cb = (sd * phi(a) / (1 - Phi(a))) / 0.5
    print("cond bias", cb)
    chk("cond bias", cb > 1)

    # 正準形の共分散：正規2群の式
    n_j, n_k, sig2 = 10, 20, 1.0
    Ij, Ik = n_j / (2 * sig2), n_k / (2 * sig2)
    chk("I ratio", close(math.sqrt(Ij / Ik), math.sqrt(0.5), 1e-15))

    if fails:
        print("FAIL", len(fails))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(run_checks())
