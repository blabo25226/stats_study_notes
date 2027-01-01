"""Independent verification script for MB5 Chapter 2: 発がんの確率モデル.

Every main identity, bound, limit, counterexample, and numerical example in
ch02.tex and ch02_ans.tex is verified by an independent method (direct
convolution / numerical quadrature, finite differences, RK4 ODE integration,
Laplace inversion / grid checks, and small direct Monte Carlo where relevant).
Exits non-zero if any assertion fails.
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
from scipy import integrate, stats


# ---------------------------------------------------------------------------
# Helpers (independent numerical implementations)
# ---------------------------------------------------------------------------

def hypoexp_pdf_quad(t: float, rates: list[float]) -> float:
    """Exact density of sum of independent Exp(u_i) via recursive numerical convolution."""
    assert t >= 0.0
    if len(rates) == 1:
        u = rates[0]
        return u * math.exp(-u * t)
    if t == 0.0:
        return 0.0
    # Use a fine composite Simpson/trapezoid grid for stability & independence
    n_grid = 2001
    s = np.linspace(0.0, t, n_grid)
    # Base density for rates[0]
    f = rates[0] * np.exp(-rates[0] * s)
    for u in rates[1:]:
        # f_new(x) = int_0^x f(y) u exp(-u(x-y)) dy
        # Exact piecewise-linear? Use cumulative trapz of f(y)*exp(u*y) * u*exp(-u*x)
        # To avoid overflow in exp(u*y), shift by max(u*s)
        max_us = u * t
        integrand = f * np.exp(u * s - max_us)
        cum = np.zeros_like(s)
        ds = s[1] - s[0]
        cum[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * ds)
        f = u * np.exp(max_us - u * s) * cum
    return float(f[-1])


def hypoexp_cdf_quad(t: float, rates: list[float]) -> float:
    """CDF by integrating hypoexp_pdf_quad using trapezoid rule on same recursion."""
    if t == 0.0:
        return 0.0
    n_grid = 2001
    s = np.linspace(0.0, t, n_grid)
    ds = s[1] - s[0]
    f = rates[0] * np.exp(-rates[0] * s)
    for u in rates[1:]:
        max_us = u * t
        integrand = f * np.exp(u * s - max_us)
        cum = np.zeros_like(s)
        cum[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * ds)
        f = u * np.exp(max_us - u * s) * cum
    return float(np.trapz(f, s))


def erlang_pdf(t: float, k: int, u: float) -> float:
    x = u * t
    return u * math.exp(-x) * (x ** (k - 1)) / math.factorial(k - 1)


def erlang_sf(t: float, k: int, u: float) -> float:
    x = u * t
    return math.exp(-x) * sum((x ** j) / math.factorial(j) for j in range(k))


def erlang_h(t: float, k: int, u: float) -> float:
    x = u * t
    p = (x ** (k - 1)) / math.factorial(k - 1)
    q = sum((x ** j) / math.factorial(j) for j in range(k))
    return u * p / q


def erlang_s(t: float, k: int, u: float) -> float:
    """Exact local log-log slope d log h / d log t for Erlang(k, rate u)."""
    x = u * t
    q = sum((x ** j) / math.factorial(j) for j in range(k))
    num = sum((k - 1 - j) * (x ** j) / math.factorial(j) for j in range(k - 1))
    return num / q


# ---------------------------------------------------------------------------
# 1. Theorem 2.1: Multi-stage bounds (density, CDF, hazard)
# ---------------------------------------------------------------------------

def check_multistage_bounds() -> None:
    test_cases = [
        [0.5],
        [0.2, 0.7],
        [0.1, 0.3, 0.5],
        [0.05, 0.12, 0.08, 0.25],
        [0.04, 0.04, 0.04, 0.04, 0.04],
        [0.03, 0.10, 0.07, 0.15, 0.05],
    ]
    for rates in test_cases:
        k = len(rates)
        P_k = math.prod(rates)
        u_max = max(rates)
        u_min = min(rates)
        for t in [0.05, 0.2, 0.5, 1.0, 2.5]:
            f_val = hypoexp_pdf_quad(t, rates)
            F_val = hypoexp_cdf_quad(t, rates)
            # Compare against scipy gamma when rates are equal
            if len(set(rates)) == 1:
                u = rates[0]
                assert abs(f_val - stats.gamma.pdf(t, a=k, scale=1.0 / u)) < 1e-6
                assert abs(F_val - stats.gamma.cdf(t, a=k, scale=1.0 / u)) < 1e-6
            # Density bounds
            f_lo = P_k * (t ** (k - 1)) / math.factorial(k - 1) * math.exp(-u_max * t)
            f_hi = P_k * (t ** (k - 1)) / math.factorial(k - 1) * math.exp(-u_min * t)
            assert f_lo <= f_val + 1e-10, f"f_lo failed for {rates}, t={t}: {f_lo} > {f_val}"
            assert f_val <= f_hi + 1e-10, f"f_hi failed for {rates}, t={t}: {f_val} > {f_hi}"
            # CDF bounds
            F_lo = P_k * (t ** k) / math.factorial(k) * math.exp(-u_max * t)
            F_hi = P_k * (t ** k) / math.factorial(k)
            assert F_lo <= F_val + 1e-10, f"F_lo failed for {rates}, t={t}: {F_lo} > {F_val}"
            assert F_val <= F_hi + 1e-10, f"F_hi failed for {rates}, t={t}: {F_val} > {F_hi}"
            # Hazard bounds
            S_val = 1.0 - F_val
            h_val = f_val / S_val
            assert h_val + 1e-10 >= f_lo
            if F_hi < 1.0:
                h_hi = f_hi / (1.0 - F_hi)
                assert h_val <= h_hi + 1e-9, f"h_hi failed for {rates}, t={t}"

    # Verify numerical derivative of F equals f for k=3 distinct rates
    rates3 = [0.2, 0.5, 0.9]
    t0, dt = 1.2, 1e-4
    f_fd = (hypoexp_cdf_quad(t0 + dt, rates3) - hypoexp_cdf_quad(t0 - dt, rates3)) / (2 * dt)
    f_dir = hypoexp_pdf_quad(t0, rates3)
    assert abs(f_fd - f_dir) < 1e-5, f"f_fd={f_fd}, f_dir={f_dir}"

    # Counterexample cex:02-dep: X1 = X2 ~ Exp(u), T = 2*X1 ~ Exp(u/2)
    u = 1.0
    t_small = 0.01
    F_dep = 1.0 - math.exp(-u * t_small / 2.0)
    F_indep_hi = (u * u) * (t_small ** 2) / 2.0
    assert F_dep > 90 * F_indep_hi, "Dependent counterexample should violate O(t^2) bound"

    # Example reidai:02-ad: k=5, N=1e7, u=0.01 (all equal), t=5 and t=20
    N_ex, u_ex, k_ex = 1e7, 0.01, 5
    for t_ex in [5.0, 20.0]:
        f_ex = erlang_pdf(t_ex, k_ex, u_ex)
        S_ex = erlang_sf(t_ex, k_ex, u_ex)
        h_ex = f_ex / S_ex
        I_AD = N_ex * (u_ex ** k_ex) * (t_ex ** (k_ex - 1)) / math.factorial(k_ex - 1)
        F_org = 1.0 - (S_ex ** N_ex)
        F_AD_naive = N_ex * (u_ex ** k_ex) * (t_ex ** k_ex) / math.factorial(k_ex)
        assert abs(N_ex * h_ex / I_AD - 1.0) < 0.25 if t_ex == 20.0 else abs(N_ex * h_ex / I_AD - 1.0) < 0.06
        if t_ex == 20.0:
            # Verify the distinction between hazard approx (moderate error) and F_AD (exceeds 1!)
            assert F_AD_naive > 1.0, f"Expected naive F_AD > 1, got {F_AD_naive}"
            assert 0.0 < F_org < 1.0
    print("[OK] check_multistage_bounds")


# ---------------------------------------------------------------------------
# 2. Theorem 2.2 & Corollary 2.3: Tissue minimum and Armitage-Doll
# ---------------------------------------------------------------------------

def check_tissue_and_ad() -> None:
    rates = [0.1, 0.3, 0.7]
    N = 100
    t = 0.8
    # Finite-difference check of -d/dt log(S(t)^N) == N * h(t)
    dt = 1e-5
    S_m = 1.0 - hypoexp_cdf_quad(t - dt, rates)
    S_p = 1.0 - hypoexp_cdf_quad(t + dt, rates)
    S_0 = 1.0 - hypoexp_cdf_quad(t, rates)
    f_0 = hypoexp_pdf_quad(t, rates)
    h_org_fd = -(math.log(S_p ** N) - math.log(S_m ** N)) / (2 * dt)
    assert abs(h_org_fd - N * f_0 / S_0) < 1e-4

    # Permutation invariance of exact CDF for k=3
    r_a = [0.1, 0.4, 0.9]
    r_b = [0.9, 0.1, 0.4]
    assert abs(hypoexp_cdf_quad(1.5, r_a) - hypoexp_cdf_quad(1.5, r_b)) < 1e-6

    # Check non-identifiability tuple: (N, u1, u2) vs (cN, u1/c, u2)
    N1, u1, u2 = 1000, 0.02, 0.05
    N2, v1, v2 = 5000, 0.004, 0.05
    assert abs(N1 * u1 * u2 - N2 * v1 * v2) < 1e-15

    # Small direct MC check for N=5 identical cells with k=2, u=0.5
    rng = np.random.default_rng(12345)
    M = 200_000
    X = rng.exponential(scale=1.0 / 0.5, size=(M, 5, 2)).sum(axis=2)
    T_org = X.min(axis=1)
    t_test = 1.0
    S_emp = float(np.mean(T_org > t_test))
    S_th = erlang_sf(t_test, 2, 0.5) ** 5
    se = math.sqrt(S_th * (1.0 - S_th) / M)
    assert abs(S_emp - S_th) < 4 * se, f"MC S_org mismatch: {S_emp} vs {S_th}"

    # Counterexample cex:02-corr: T_2 = ... = T_N = T_1, so min = T_1 (rate u, not N*u)
    T1 = rng.exponential(scale=1.0 / 0.5, size=M)
    T_corr = np.tile(T1[:, None], (1, 5)).min(axis=1)
    S_corr = float(np.mean(T_corr > t_test))
    assert abs(S_corr - math.exp(-0.5 * t_test)) < 4 * se + 0.005
    assert abs(S_corr - math.exp(-5 * 0.5 * t_test)) > 0.4
    print("[OK] check_tissue_and_ad")


# ---------------------------------------------------------------------------
# 3. Theorem 2.4 & Proposition 2.5: Erlang monotonicity & k=2 distinct rates
# ---------------------------------------------------------------------------

def check_erlang_and_k2diff() -> None:
    # Check Erlang hazard, monotonicity, local log-log slope by central differences
    for k in [2, 3, 4, 5, 6]:
        u = 0.05
        xs = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0])
        hs = [erlang_h(x / u, k, u) for x in xs]
        ss = [erlang_s(x / u, k, u) for x in xs]
        # Strictly increasing h toward u
        assert all(hs[i] < hs[i + 1] for i in range(len(hs) - 1))
        # Asymptotic check: h(x/u) -> u as x -> inf, with u/h - 1 ~ (k-1)/x
        h_big = erlang_h(200.0 / u, k, u)
        assert abs((u / h_big - 1.0) - (k - 1) / 200.0) < 1e-3
        assert h_big < u and erlang_h(1e6 / u, k, u) > u * (1.0 - 1e-5)
        # Strictly decreasing s from k-1 to 0
        assert all(ss[i] > ss[i + 1] for i in range(len(ss) - 1))
        assert ss[0] < k - 1 and ss[0] > k - 1 - 0.1
        assert ss[-1] > 0.0 and ss[-1] < 0.3
        # Check s(x) via finite difference of log h wrt log t
        for x in [0.2, 0.5, 1.0, 2.0, 4.0]:
            eps = 1e-5
            t = x / u
            s_fd = (math.log(erlang_h(t * math.exp(eps), k, u))
                    - math.log(erlang_h(t * math.exp(-eps), k, u))) / (2 * eps)
            assert abs(s_fd - erlang_s(t, k, u)) < 1e-6
        # Check Poisson truncated variance identity: s_k'(x) = -Var(M_x | M_x <= k-1) / x
        for x in [0.5, 1.5, 3.0]:
            js = np.arange(k)
            w = np.array([(x ** int(j)) / math.factorial(int(j)) for j in js])
            probs = w / w.sum()
            mean_m = float(np.sum(js * probs))
            var_m = float(np.sum(((js - mean_m) ** 2) * probs))
            eps = 1e-5
            ds_fd = (erlang_s((x + eps) / u, k, u) - erlang_s((x - eps) / u, k, u)) / (2 * eps)
            assert abs(ds_fd - (-var_m / x)) < 1e-6

    # Numerical check of reidai:02-erlang-slope (k=5, exact rational values)
    for x in [0.5, 1.0, 2.0, 4.0, 10.0]:
        s_val = erlang_s(x, 5, 1.0)
        assert 0.0 < s_val < 4.0
    # Verify exact rational formula for s_5(1):
    # Q_5(1) = 1 + 1 + 1/2 + 1/6 + 1/24 = 65/24
    # num(1) = 4*1 + 3*1 + 2*(1/2) + 1*(1/6) = 4 + 3 + 1 + 1/6 = 49/6 = 196/24
    assert abs(erlang_s(1.0, 5, 1.0) - 196.0 / 65.0) < 1e-12
    # Check Q_5(2) = 1 + 2 + 2 + 4/3 + 2/3 = 7
    # num(2) = 4*1 + 3*2 + 2*2 + 1*(4/3) = 4 + 6 + 4 + 4/3 = 46/3
    assert abs(erlang_s(2.0, 5, 1.0) - 46.0 / 21.0) < 1e-12

    # Proposition 2.5: k=2 distinct rates
    u1, u2 = 0.2, 0.8
    for t in [0.1, 0.5, 1.0, 3.0, 10.0]:
        f_closed = u1 * u2 / (u2 - u1) * (math.exp(-u1 * t) - math.exp(-u2 * t))
        S_closed = (u2 * math.exp(-u1 * t) - u1 * math.exp(-u2 * t)) / (u2 - u1)
        h_closed = f_closed / S_closed
        assert abs(f_closed - hypoexp_pdf_quad(t, [u1, u2])) < 1e-6
        assert abs(S_closed - (1.0 - hypoexp_cdf_quad(t, [u1, u2]))) < 1e-6
        # Check symmetry
        f_swap = u2 * u1 / (u1 - u2) * (math.exp(-u2 * t) - math.exp(-u1 * t))
        assert abs(f_closed - f_swap) < 1e-12
        # Check h_2'(t) > 0
        dt = 1e-5
        def h2(tt: float) -> float:
            return u1 * u2 * (math.exp(-u1 * tt) - math.exp(-u2 * tt)) / (u2 * math.exp(-u1 * tt) - u1 * math.exp(-u2 * tt))
        assert h2(t + dt) > h2(t - dt)
    # Limit t -> inf equals min(u1, u2)
    h_large = u1 * u2 * (math.exp(-u1 * 80.0) - math.exp(-u2 * 80.0)) / (u2 * math.exp(-u1 * 80.0) - u1 * math.exp(-u2 * 80.0))
    assert abs(h_large - min(u1, u2)) < 1e-10
    # Limit u2 -> u1 recovers Erlang k=2
    eps = 1e-6
    t = 2.0
    u_a, u_b = 0.5, 0.5 + eps
    h_lim = u_a * u_b * (math.exp(-u_a * t) - math.exp(-u_b * t)) / (u_b * math.exp(-u_a * t) - u_a * math.exp(-u_b * t))
    assert abs(h_lim - erlang_h(t, 2, u_a)) < 1e-5
    print("[OK] check_erlang_and_k2diff")


# ---------------------------------------------------------------------------
# 4. Proposition 2.6: Knudson 2-hit model
# ---------------------------------------------------------------------------

def check_knudson() -> None:
    N, u1, u2 = 1000.0, 1e-3, 2e-3
    u_max = max(u1, u2)
    a = N * u2
    b = 0.5 * N * u1 * u2
    for t in [1.0, 5.0, 10.0, 20.0]:
        S_H = math.exp(-a * t)
        S2 = (u2 * math.exp(-u1 * t) - u1 * math.exp(-u2 * t)) / (u2 - u1)
        S_NH = S2 ** N
        H2 = -math.log(S2)
        H2_lo = 0.5 * u1 * u2 * (t ** 2) * math.exp(-u_max * t)
        denom = 1.0 - 0.5 * u1 * u2 * (t ** 2)
        H2_hi = 0.5 * u1 * u2 * (t ** 2) / denom
        assert H2_lo <= H2 <= H2_hi, f"H2 bound failed at t={t}"
        assert abs(math.log(S_NH) / (-b * t ** 2) - 1.0) < 0.05
        assert abs(math.log(S_H) - (-a * t)) < 1e-12
    print("[OK] check_knudson")


# ---------------------------------------------------------------------------
# 5. Theorems 2.8 & 2.9: TSCE Riccati ODE, closed form, survival & slope
# ---------------------------------------------------------------------------

def tsce_q_closed(t: float, alpha: float, beta: float, mu: float) -> float:
    if alpha == 0.0:
        return 1.0 - (mu / (beta + mu)) * (1.0 - math.exp(-(beta + mu) * t))
    delta = alpha - beta - mu
    kappa = math.sqrt(delta * delta + 4.0 * alpha * mu)
    num = 2.0 * mu * (1.0 - math.exp(-kappa * t))
    den = (kappa - delta) + (kappa + delta) * math.exp(-kappa * t)
    return 1.0 - num / den


def tsce_h_closed(t: float, Nnu: float, alpha: float, beta: float, mu: float) -> float:
    return Nnu * (1.0 - tsce_q_closed(t, alpha, beta, mu))


def check_tsce() -> None:
    # Compare closed form against RK45 numerical integration of Riccati ODE
    param_sets = [
        (0.01, 1.0, 0.8, 1e-4),   # supercritical alpha > beta (intermediate exp phase)
        (0.05, 0.5, 0.5, 0.02),   # critical alpha == beta
        (0.02, 0.3, 0.9, 0.05),   # subcritical alpha < beta
        (0.02, 0.4, 0.0, 0.01),   # zero death beta = 0
    ]
    for Nnu, alpha, beta, mu in param_sets:
        sol = integrate.solve_ivp(
            lambda t, y: [beta + alpha * y[0] ** 2 - (alpha + beta + mu) * y[0]],
            (0.0, 30.0), [1.0], method="DOP853", rtol=1e-12, atol=1e-14,
            t_eval=[0.0, 0.1, 0.5, 1.0, 3.0, 10.0, 20.0, 30.0],
        )
        assert sol.success
        for t, q_num in zip(sol.t, sol.y[0]):
            q_cl = tsce_q_closed(float(t), alpha, beta, mu)
            assert abs(q_cl - q_num) < 1e-10, f"TSCE ODE mismatch at t={t}: {q_cl} vs {q_num}"
        # Check t -> 0 slope == Nnu * mu
        h_tiny = tsce_h_closed(1e-5, Nnu, alpha, beta, mu)
        assert abs(h_tiny / 1e-5 - Nnu * mu) / (Nnu * mu) < 1e-3
        # Check t -> inf limit
        delta = alpha - beta - mu
        kappa = math.sqrt(delta * delta + 4.0 * alpha * mu)
        h_inf = Nnu * (kappa + delta) / (2.0 * alpha)
        assert abs(tsce_h_closed(500.0, Nnu, alpha, beta, mu) - h_inf) < 1e-9
        # Check strict monotonicity of h(t)
        ts = np.linspace(0.0, 25.0, 50)
        hs = [tsce_h_closed(float(tt), Nnu, alpha, beta, mu) for tt in ts]
        assert all(hs[i] < hs[i + 1] for i in range(len(hs) - 1))

    # Check degenerate case alpha = 0 vs alpha -> 0+ limit
    Nnu, beta, mu = 0.02, 0.5, 0.1
    for t in [0.5, 2.0, 10.0]:
        q0 = tsce_q_closed(t, 0.0, beta, mu)
        q_eps = tsce_q_closed(t, 1e-7, beta, mu)
        assert abs(q0 - q_eps) < 1e-6

    # Check mu = 0 gives q == 1, h == 0
    for t in [0.0, 1.0, 10.0]:
        assert abs(tsce_q_closed(t, 1.0, 0.8, 0.0) - 1.0) < 1e-14
        assert abs(tsce_h_closed(t, 0.01, 1.0, 0.8, 0.0)) < 1e-14

    # Check non-identifiability transformation:
    # (Nnu, mu, alpha, beta) -> (c*Nnu, mu/c, c*alpha, c*alpha - delta - mu/c)
    Nnu, alpha, beta, mu = 0.01, 1.0, 0.8, 1e-3
    delta = alpha - beta - mu
    c = 2.0
    Nnu2, alpha2, mu2 = c * Nnu, c * alpha, mu / c
    beta2 = alpha2 - delta - mu2
    assert beta2 >= 0.0
    for t in [0.5, 2.0, 10.0, 25.0]:
        assert abs(tsce_h_closed(t, Nnu, alpha, beta, mu) - tsce_h_closed(t, Nnu2, alpha2, beta2, mu2)) < 1e-12

    # Check intermediate exponential phase approximation for alpha > beta, mu << alpha - beta
    Nnu, alpha, beta, mu = 1e-2, 1.0, 0.8, 1e-4
    g = alpha - beta
    # At t = 15: g*t = 3.0, exp(3) ~ 20.09, (alpha*mu/g^2)*exp(gt) ~ 0.05 << 1
    h_ex = tsce_h_closed(15.0, Nnu, alpha, beta, mu)
    h_ap = (Nnu * mu / g) * (math.exp(g * 15.0) - 1.0)
    assert abs(h_ex - h_ap) / h_ex < 0.06
    # Local log-log slope at t = 15 (must exceed 2.5, mimicking >= 3-4 stage AD from k=2!)
    eps = 1e-5
    s_tsce_15 = (math.log(tsce_h_closed(15.0 * math.exp(eps), Nnu, alpha, beta, mu))
                 - math.log(tsce_h_closed(15.0 * math.exp(-eps), Nnu, alpha, beta, mu))) / (2 * eps)
    assert s_tsce_15 > 2.5, f"Expected TSCE slope > 2.5 at t=15, got {s_tsce_15}"
    # Also check t = 20:
    s_tsce_20 = (math.log(tsce_h_closed(20.0 * math.exp(eps), Nnu, alpha, beta, mu))
                 - math.log(tsce_h_closed(20.0 * math.exp(-eps), Nnu, alpha, beta, mu))) / (2 * eps)
    assert s_tsce_20 > 3.0, f"Expected TSCE slope > 3.0 at t=20, got {s_tsce_20}"

    # Small direct Gillespie simulation of TSCE survival probability S(T)
    rng = np.random.default_rng(20270299)
    Nnu_sim, alpha_sim, beta_sim, mu_sim, T_sim = 0.5, 0.4, 0.3, 0.2, 2.5
    M = 40_000
    surv = 0
    for _ in range(M):
        # Simulate initiation events on [0, T_sim]
        n_init = rng.poisson(Nnu_sim * T_sim)
        ok = True
        if n_init > 0:
            t_inits = rng.uniform(0.0, T_sim, size=n_init)
            for t0 in t_inits:
                t = float(t0)
                I = 1
                while t < T_sim and I > 0:
                    rate = I * (alpha_sim + beta_sim + mu_sim)
                    t += rng.exponential(1.0 / rate)
                    if t >= T_sim:
                        break
                    r = rng.random() * (alpha_sim + beta_sim + mu_sim)
                    if r < alpha_sim:
                        I += 1
                    elif r < alpha_sim + beta_sim:
                        I -= 1
                    else:
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            surv += 1
    S_mc = surv / M
    H_th, _ = integrate.quad(lambda s: tsce_h_closed(s, Nnu_sim, alpha_sim, beta_sim, mu_sim), 0.0, T_sim, epsabs=1e-12)
    S_th = math.exp(-H_th)
    se = math.sqrt(S_th * (1.0 - S_th) / M)
    assert abs(S_mc - S_th) < 3.5 * se, f"TSCE Gillespie mismatch: {S_mc:.5f} vs {S_th:.5f} (se={se:.5f})"

    # Verify exercise enshu:02-C1 derivatives at t=0:
    # h'(0) = Nnu*mu, h''(0)/h'(0) = delta = alpha - beta - mu,
    # h'''(0)/h'(0) = delta^2 - 2*alpha*mu = (3*delta^2 - kappa^2)/2
    Nnu, alpha, beta, mu = 0.03, 0.7, 0.4, 0.1
    delta = alpha - beta - mu
    kappa = math.sqrt(delta * delta + 4.0 * alpha * mu)
    h_step = 1e-3
    # Central finite differences around t=0 (h is analytic at 0)
    f_vals = [tsce_h_closed(m * h_step, Nnu, alpha, beta, mu) for m in range(-2, 3)]
    h1_fd = (-f_vals[4] + 8 * f_vals[3] - 8 * f_vals[1] + f_vals[0]) / (12 * h_step)
    h2_fd = (-f_vals[4] + 16 * f_vals[3] - 30 * f_vals[2] + 16 * f_vals[1] - f_vals[0]) / (12 * h_step ** 2)
    h3_fd = (f_vals[4] - 2 * f_vals[3] + 2 * f_vals[1] - f_vals[0]) / (2 * h_step ** 3)
    assert abs(h1_fd - Nnu * mu) < 1e-7
    assert abs(h2_fd / h1_fd - delta) < 1e-5
    assert abs(h3_fd / h1_fd - (delta ** 2 - 2.0 * alpha * mu)) < 1e-4
    assert abs(h3_fd / h1_fd - 0.5 * (3.0 * delta ** 2 - kappa ** 2)) < 1e-4
    print(f"[OK] check_tsce (Gillespie S={S_mc:.4f} vs exact {S_th:.4f}, SE={se:.4f}; slope(15)={s_tsce_15:.3f}, slope(20)={s_tsce_20:.3f})")


# ---------------------------------------------------------------------------
# 6. Theorem 2.10: Gamma frailty & 3 counterexamples for slope trap
# ---------------------------------------------------------------------------

def check_frailty_and_traps() -> None:
    # Verify S_pop(t) = E[exp(-Z*H(t))] = (1 + theta*H(t))^(-1/theta) by quadrature
    for theta in [0.25, 1.0, 2.0, 5.0]:
        shape = 1.0 / theta
        scale = theta
        for H in [0.1, 0.5, 2.0, 6.0]:
            S_quad, _ = integrate.quad(
                lambda z: math.exp(-z * H) * stats.gamma.pdf(z, a=shape, scale=scale),
                0.0, np.inf, epsabs=1e-11, epsrel=1e-10,
            )
            S_cl = (1.0 + theta * H) ** (-1.0 / theta)
            assert abs(S_quad - S_cl) < 1e-9
            # Conditional expectation E[Z | T > t]
            EZ_quad, _ = integrate.quad(
                lambda z: z * math.exp(-z * H) * stats.gamma.pdf(z, a=shape, scale=scale),
                0.0, np.inf, epsabs=1e-11, epsrel=1e-10,
            )
            EZ_cond = EZ_quad / S_quad
            assert abs(EZ_cond - 1.0 / (1.0 + theta * H)) < 1e-9

    # Weibull/AD baseline h(t) = c * t^(k-1), k=5, c=1e-6, theta=50
    k, c, theta = 5, 1e-6, 50.0
    t_peak = (k * (k - 1) / (theta * c)) ** (1.0 / k)
    def h_pop(t: float) -> float:
        H = c * (t ** k) / k
        return c * (t ** (k - 1)) / (1.0 + theta * H)
    # Peak check
    assert h_pop(t_peak * 0.99) < h_pop(t_peak)
    assert h_pop(t_peak * 1.01) < h_pop(t_peak)
    # Local slope check at t=20 and t=40
    eps = 1e-5
    def s_pop_fd(t: float) -> float:
        return (math.log(h_pop(t * math.exp(eps))) - math.log(h_pop(t * math.exp(-eps)))) / (2 * eps)
    for t in [10.0, 20.0, t_peak, 40.0, 80.0]:
        H = c * (t ** k) / k
        s_cl = (k - 1) - k * theta * H / (1.0 + theta * H)
        assert abs(s_pop_fd(t) - s_cl) < 1e-6
    assert abs(s_pop_fd(t_peak)) < 1e-6

    # Counterexample cex:02-frailty-var: 2-point mixture P(Z=0)=P(Z=2)=1/2 (mean 1, var 1)
    H_t = 1.0
    h_mix = 2.0 * math.exp(-2.0 * H_t) / (1.0 + math.exp(-2.0 * H_t))  # divided by h(t)
    h_gam = 1.0 / (1.0 + 1.0 * H_t)  # theta = 1
    assert abs(h_mix - h_gam) > 0.25

    # Exercise enshu:02-A3: theta=1, h(t)=c*t^2 (k=3) -> t_* = (6/c)^(1/3)
    c3 = 0.006
    t_star3 = (6.0 / c3) ** (1.0 / 3.0)
    assert abs(t_star3 - 10.0) < 1e-12
    h3 = lambda t: c3 * t * t / (1.0 + c3 * (t ** 3) / 3.0)
    assert h3(9.9) < h3(10.0) and h3(10.1) < h3(10.0)
    assert abs(h3(10.0) - 0.2) < 1e-12

    # Exercise enshu:02-C2: 2-point mixture z1=0.5, z2=1.5, p=0.5, h(t)=c=1.0
    z1, z2, p, c0 = 0.5, 1.5, 0.5, 1.0
    L = lambda s: p * math.exp(-z1 * s) + (1 - p) * math.exp(-z2 * s)
    Lp = lambda s: -p * z1 * math.exp(-z1 * s) - (1 - p) * z2 * math.exp(-z2 * s)
    h_2pt = lambda t: -c0 * Lp(c0 * t) / L(c0 * t)
    assert abs(h_2pt(0.0) - 1.0) < 1e-12
    assert abs(h_2pt(50.0) - 0.5) < 1e-10
    assert h_2pt(0.0) > h_2pt(1.0) > h_2pt(5.0) > h_2pt(50.0)

    # Print exact numerical values for cex:02-slope-trap (for double-checking text)
    print(f"  Trap(1) Erlang k=5, u=0.05: s(20)={erlang_s(20.0,5,0.05):.4f}, s(40)={erlang_s(40.0,5,0.05):.4f}")
    print(f"  Trap(3) Gamma-AD k=5, c=1e-6, theta=50: t_peak={t_peak:.2f}, s(20)={s_pop_fd(20.0):.4f}, s(40)={s_pop_fd(40.0):.4f}")
    print("[OK] check_frailty_and_traps")


def near(value: float, printed: float, tol: float) -> None:
    assert abs(value - printed) <= tol, f"text value {printed} vs computed {value}"


def check_text_numbers() -> None:
    """Every number printed in ch02.tex / ch02_ans.tex, with rounding tolerance."""
    # Example 2.1
    N, u = 1e7, 0.01
    Q = lambda x: sum(x ** j / math.factorial(j) for j in range(5))
    near(Q(0.05), 1.0513, 5e-5)
    near(Q(0.20), 1.2214, 5e-5)
    I_AD = lambda t: N * u ** 5 * t ** 4 / 24.0
    I = lambda t: N * erlang_h(t, 5, u)
    near(I_AD(5.0), 0.0260, 5e-5)
    near(I(5.0), 0.0248, 5e-5)
    near(I(5.0) / I_AD(5.0), 0.951, 5e-4)
    near(I_AD(20.0), 6.667, 5e-4)
    near(I(20.0), 5.458, 5e-4)
    near(I(20.0) / I_AD(20.0), 0.819, 5e-4)
    near(N * u ** 5 * 5.0 ** 5 / 120.0, 0.0260, 5e-5)
    near(N * u ** 5 * 20.0 ** 5 / 120.0, 26.67, 5e-3)
    F5 = float(stats.poisson.sf(4, 0.05))
    near(N * F5, 0.0250, 5e-5)
    near((N * u ** 5 * 5.0 ** 5 / 120.0) * math.exp(-0.05) * (1 + 0.05 / 6), 0.0250, 5e-5)
    near(-math.expm1(N * math.log1p(-F5)), 0.0247, 5e-5)
    near(math.exp(-0.05), 0.9512, 5e-5)
    near(math.exp(-0.025), 0.9753, 5e-5)

    # Exercise 2.1
    rates = [0.01, 0.02, 0.04]
    h3 = hypoexp_pdf_quad(10.0, rates) / (1.0 - hypoexp_cdf_quad(10.0, rates))
    lo = math.exp(-0.4)
    hi = math.exp(-0.1) / (1.0 - 4.0 / 3.0 * 1e-3)
    assert lo <= h3 / 4e-4 <= hi < 1.0
    near(lo, 0.6703, 5e-5)
    near(hi, 0.9060, 5e-5)
    near(1.0 - hi, 0.094, 5e-4)
    near(1.0 - lo, 0.330, 5e-4)

    # Counterexamples 2.3 and 2.15
    near(1.0 - math.exp(-0.005), 0.00499, 5e-6)
    near(0.01 ** 2 / 2.0, 5e-5, 1e-12)
    near(2 * math.exp(-2) / (1 + math.exp(-2)), 0.238, 5e-4)

    # Slope traps
    near(erlang_s(20.0, 5, 0.05), 3.015, 5e-4)
    near(erlang_s(40.0, 5, 0.05), 2.190, 5e-4)
    near(erlang_s(20.0, 5, 0.05) + 1, 4.0, 0.05)
    near(erlang_s(40.0, 5, 0.05) + 1, 3.2, 0.05)
    near(erlang_s(1.0, 5, 1.0), 196.0 / 65.0, 1e-12)

    def slope(f, t: float) -> float:
        e = 1e-5
        return (math.log(f(t * math.exp(e))) - math.log(f(t * math.exp(-e)))) / (2 * e)

    ts = lambda t: tsce_h_closed(t, 1e-2, 1.0, 0.8, 1e-4)
    near(slope(ts, 15.0), 3.02, 5e-3)
    near(slope(ts, 20.0), 3.60, 5e-3)
    near(slope(ts, 50.0), 0.17, 5e-3)
    hp = lambda t: 1e-6 * t ** 4 / (1.0 + 50.0 * 1e-6 * t ** 5 / 5.0)
    near((20.0 / 5e-5) ** 0.2, 13.2, 0.05)
    near(slope(hp, 10.0), 1.50, 5e-3)
    near(slope(hp, 20.0), -0.85, 5e-3)
    near(slope(hp, 40.0), -1.00, 5e-3)

    # Figure 2.1: N = 2400 gives the same prefactor 1e-8; blue stays below the power law
    near(2400 * 0.01 ** 5 / 24.0, 1e-8, 1e-20)
    near(2400 * erlang_h(10.0, 5, 0.01) / (1e-8 * 10.0 ** 4), 0.905, 5e-3)
    assert 3.89 < erlang_s(10.0, 5, 0.01) < 4.0

    # Remark after Cor. 2.6: exact N*h_2 determines N and {u1, u2}
    for N0, a1, a2 in [(1000.0, 0.02, 0.05), (1000.0, 0.03, 0.03)]:
        I2 = lambda t: N0 * hypo2_h(t, a1, a2)
        d = 1e-3
        q1, q2 = I2(d) / d, I2(2 * d) / (2 * d)
        a = 2 * q1 - q2            # lim I/t
        coef = (q2 - q1) / d       # coefficient of t^2
        b = -2 * coef / a
        c = I2(1e9)
        big = a / c
        small = b - big
        near(a, N0 * a1 * a2, 1e-6)
        near(b, a1 + a2, 1e-4)
        near(big, max(a1, a2), 1e-4)
        near(small, min(a1, a2), 1e-4)
        near(c / small, N0, 0.005 * N0)
    near(1000 * 0.02 * 0.05, 1.0, 1e-12)
    near(5000 * 0.004 * 0.05, 1.0, 1e-12)

    # Expansion of kappa (informal approximation after Thm 2.13)
    al, be = 1.0, 0.8
    g = al - be
    for mu in [1e-3, 1e-4, 1e-5]:
        kappa = math.sqrt((g - mu) ** 2 + 4 * al * mu)
        assert abs(kappa - (g - mu + 2 * al * mu / g)) <= 5 * al ** 2 * mu ** 2 / g ** 3
        assert abs(kappa - (g - mu + 2 * al * mu / g)) < 0.2 * abs(kappa - (g + 2 * al * mu / g))
        assert abs(kappa - g) <= 2 * al * mu / g

    # alpha = 0 inserted directly into eq. (2.15) equals the linear solution
    be, mu = 0.5, 0.1
    kappa, delta = be + mu, -(be + mu)
    for t in [0.3, 2.0, 40.0]:
        h = 2 * mu * -math.expm1(-kappa * t) / ((kappa - delta) + (kappa + delta) * math.exp(-kappa * t))
        near(h, mu / (be + mu) * -math.expm1(-(be + mu) * t), 1e-14)

    # Exercise 2.6 / B3 answer: H_NH exceeds b t^2 while 0 < w < delta/alpha
    uu, al, be = 0.05, 1.0, 0.5
    delta = al - be - uu
    for t in [0.5, 2.0, 5.0]:
        w = 1.0 - tsce_q_closed(t, al, be, uu)
        assert 0 < w < delta / al and w > uu * t

    check_simulation_text()


def hypo2_h(t: float, a: float, b: float) -> float:
    if a == b:
        return a * a * t / (1.0 + a * t)
    m, big = min(a, b), max(a, b)
    e = math.exp(-(big - m) * t)
    return a * b * -math.expm1(-(big - m) * t) / (big - m * e)


def check_simulation_text() -> None:
    """Table 2.2 and the numbers quoted in Section 2.8, read from the saved results."""
    here = pathlib.Path(__file__).resolve().parent
    res = json.loads((here / "sim_ch02_results.json").read_text(encoding="utf-8"))
    table = [
        (2.752, 0.128, 0.826, 0.008, 2.671, 0.126, 1.402, 0.012, -0.491, 0.011),
        (2.827, 0.130, 0.827, 0.008, 2.433, 0.116, 1.371, 0.012, -0.493, 0.011),
        (2.642, 0.124, 0.824, 0.008, 2.437, 0.117, 1.388, 0.012, -0.505, 0.011),
    ]
    for r, row in zip(res["per_seed"], table):
        nf, fr = r["nof"], r["fr"]
        got = (nf["s_young"], nf["se_young"], nf["s_old"], nf["se_old"],
               fr["s_young"], fr["se_young"], fr["s_mid"], fr["se_mid"], fr["s_old"], fr["se_old"])
        for v, printed in zip(got, row):
            near(v, printed, 5e-4)
        near(nf["s_young_th"], 2.675, 5e-4)
        near(nf["s_old_th"], 0.824, 5e-4)
        near(fr["s_young_th"], 2.674, 5e-4)
        near(fr["s_old_th"], -0.501, 5e-4)
        near(fr["se_young"] / fr["s_young_th"], 0.05, 0.007)
        assert fr["se_young"] > 0.02 * fr["s_young_th"]
        assert 2.37 - 5e-3 <= fr["s_mid"] + 1 <= 2.40 + 5e-3
        assert 0.50 - 5e-3 <= fr["s_old"] + 1 <= 0.51 + 5e-3
    near(res["elapsed_sec"], 8.8, 0.05)
    near(3.0 - 2.674, 0.326, 1e-12)
    near(0.40 - 0.326, 0.074, 1e-12)
    near(3.0 - 2.433, 0.567, 1e-12)
    near(3.0 - 2.437, 0.563, 1e-12)
    c4 = res["per_seed"][0]["c4_detail"]
    near(c4["diff_nof"], 3.0e-4, 5e-6)
    near(c4["diff_fr"], 1.2e-4, 5e-6)

    # Newton inversion of H_4 (same grid and 4 iterations as sim_ch02.py), in-range points only
    import sim_ch02 as sim
    y = np.linspace(0.0, sim._H_MAX, 200_001)[1:]
    t = np.interp(y, sim._H_GRID, sim._T_GRID)
    for _ in range(4):
        fp = sim.erlang_h(t)
        step = np.where(fp > 1e-15, (sim.erlang_H(t) - y) / np.maximum(fp, 1e-15), 0.0)
        t = np.clip(t - step, 0.0, sim.T_MAX + 5.0)
    resid = float(np.max(np.abs(sim.erlang_H(t) - y)))
    print(f"  Newton max residual in range: {resid:.2e}")
    assert resid <= 1e-15
    near(sim._H_MAX, 1.328, 5e-4)


def check_general_rates_monotone() -> None:
    """k=3,4 with distinct (and partly equal) rates: hazard increases and stays below every rate."""
    from scipy.linalg import expm
    for rates in ([0.3, 1.0, 2.5], [2.0, 0.5, 1.2], [1.0, 1.0, 3.0, 0.4]):
        k = len(rates)
        gen = np.diag([-u for u in rates]) + np.diag(rates[:-1], 1)
        hs = []
        for t in np.linspace(0.05, 12.0, 240):
            p = expm(gen * t)[0]  # occupation probabilities of stages 0..k-1
            hs.append(rates[-1] * p[k - 1] / p.sum())
        assert np.all(np.diff(hs) > 0), rates
        assert max(hs) < min(rates), rates


def main() -> None:
    check_general_rates_monotone()
    check_text_numbers()
    check_multistage_bounds()
    check_tissue_and_ad()
    check_erlang_and_k2diff()
    check_knudson()
    check_tsce()
    check_frailty_and_traps()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
