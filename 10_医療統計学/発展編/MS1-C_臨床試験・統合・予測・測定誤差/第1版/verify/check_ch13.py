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
    import itertools
    two = 0
    one = 0
    for bits in itertools.product([0, 1], repeat=4):
        s2 = bits[0] + bits[1]
        s4 = sum(bits)
        if s2 == 2 or (s2 < 2 and s4 >= 3):
            two += 1
        if s4 >= 3:
            one += 1
    chk("coin two", two == 6)
    chk("coin one", one == 5)
    chk("coin unreachable", all(sum(b) <= 3 for b in itertools.product([0, 1], repeat=4) if b[0] + b[1] == 1))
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
    c34 = solve_c2(0.75, alpha * 0.25)
    p1 = 1 - Phi(c1)
    thr = 1.5
    # 3-look final boundary: remaining spend 0.00625 after looks at 1/2 and 3/4
    import numpy as np

    def spend_final(cfin, n=701):
        z1 = np.linspace(-6, c1, n)
        z2 = np.linspace(-6, c34, n)
        dz1 = z1[1] - z1[0]
        dz2 = z2[1] - z2[0]
        rho12 = math.sqrt(0.5 / 0.75)
        det = 1 - rho12 ** 2
        Z1, Z2 = np.meshgrid(z1, z2, indexing="ij")
        q = (Z1 ** 2 - 2 * rho12 * Z1 * Z2 + Z2 ** 2) / det
        dens = np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(det))
        rho13 = math.sqrt(0.5)
        rho23 = math.sqrt(0.75)
        inv = 1 / det
        aa = inv * (Z1 - rho12 * Z2)
        bb = inv * (Z2 - rho12 * Z1)
        mu = rho13 * aa + rho23 * bb
        v = 1 - inv * (rho13 ** 2 + rho23 ** 2 - 2 * rho12 * rho13 * rho23)
        sd = math.sqrt(max(v, 1e-15))
        p3 = 1 - Phi((cfin - mu) / sd)
        w1 = np.ones(n) * dz1
        w1[0] *= 0.5
        w1[-1] *= 0.5
        w2 = np.ones(n) * dz2
        w2[0] *= 0.5
        w2[-1] *= 0.5
        return float(np.sum(dens * p3 * w1[:, None] * w2[None, :]))

    lo, hi = 0.5, 5.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if spend_final(mid) > 0.00625:
            lo = mid
        else:
            hi = mid
    cfin = 0.5 * (lo + hi)
    # adaptive: Z1>=1.5 uses boundaries c34 then cfin; Z1<1.5 uses c2_late
    p_early_34 = p_cross(c34, 0.75, thr, c1)
    # reuse spend_final but restrict z1>=thr: recompute quickly
    n = 701
    z1 = np.linspace(thr, c1, n)
    z2 = np.linspace(-7, c34, n)
    dz1 = z1[1] - z1[0]
    dz2 = z2[1] - z2[0]
    rho12 = math.sqrt(0.5 / 0.75)
    det = 1 - rho12 ** 2
    Z1, Z2 = np.meshgrid(z1, z2, indexing="ij")
    q = (Z1 ** 2 - 2 * rho12 * Z1 * Z2 + Z2 ** 2) / det
    dens = np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(det))
    rho13 = math.sqrt(0.5)
    rho23 = math.sqrt(0.75)
    inv = 1 / det
    aa = inv * (Z1 - rho12 * Z2)
    bb = inv * (Z2 - rho12 * Z1)
    mu = rho13 * aa + rho23 * bb
    v = 1 - inv * (rho13 ** 2 + rho23 ** 2 - 2 * rho12 * rho13 * rho23)
    sd = math.sqrt(max(v, 1e-15))
    p3 = 1 - Phi((cfin - mu) / sd)
    w1 = np.ones(n) * dz1
    w1[0] *= 0.5
    w1[-1] *= 0.5
    w2 = np.ones(n) * dz2
    w2[0] *= 0.5
    w2[-1] *= 0.5
    p_early_1 = float(np.sum(dens * p3 * w1[:, None] * w2[None, :]))
    p_late = p_cross(c2_late, 1.0, -12, thr)
    p_adapt = p1 + p_early_34 + p_early_1 + p_late
    print("adapt", p_adapt, "c34", c34, "cfin", cfin, "clate", c2_late)
    chk("adapt near 0.0259", close(p_adapt, 0.0259, 0.0003))
    chk("adapt exceeds", p_adapt > alpha)

    za = float(norm.ppf(0.8))
    b80 = (c + za * math.sqrt(0.5)) / 2
    p80 = 1 - Phi(b80 / math.sqrt(0.5))
    b20 = (c - za * math.sqrt(0.5)) / 2
    p20 = 1 - Phi(b20 / math.sqrt(0.5))
    print("plugin80", p80, "plugin20", p20)
    chk("plugin80", close(p80, 0.0354, 5e-5))
    chk("plugin20", close(p20, 0.1672, 5e-5))

    def p_stage2(th, t1=0.5, cc=2.0, b=1.7):
        p_stop = 1 - Phi((cc - th * t1) / math.sqrt(t1))
        mean = [th * t1, th]
        cov2 = [[t1, t1], [t1, 1.0]]
        p_both = float(multivariate_normal.cdf([cc, b], mean=mean, cov=cov2))
        p_cont = Phi((cc - th * t1) / math.sqrt(t1))
        return p_stop + (p_cont - p_both)

    lo, hi = -2.0, 6.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if p_stage2(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    med = 0.5 * (lo + hi)
    print("median2", med)
    chk("median2", close(med, 1.697, 0.002))
    chk("median limits", p_stage2(-8) < 0.01 and p_stage2(12) > 0.99)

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
