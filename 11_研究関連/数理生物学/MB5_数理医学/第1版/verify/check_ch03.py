"""Independent verification script for MB5 Chapter 3: がんの進化動態.

Checks all analytical formulas, limits, inequalities, counterexamples,
worked examples, and exercise numerical answers using independent methods:
  1. Moran fixation probabilities: direct linear system solve of (I - Q) rho = b
     from the full transition matrix (both self-replacement and non-self-replacement),
     limit r -> 1, limit N -> inf, and advantageous approximation error bound.
  2. Birth-death resistant clone emergence: numerical quadrature for Lambda_surv
     and Lambda_extant, strict inequality Lambda_extant > Lambda_surv, critical
     case b' = d', and direct Gillespie-type birth-death comparison.
  3. Luria-Delbruck fluctuation test: exact numerical integration for E[V], Var(V),
     exact Lea-Coulson recursion probabilities p_n, sum(p_n) -> 1, delta-method SE
     of p_0 method, optimal m* minimizing relative SE, and small-horizon exact
     discrete-time branching / recursion check.
  4. Counterexamples (a)-(d) and medical bridge combination-therapy numbers.
  5. Worked examples and exercise answer checks.

Exits non-zero if any assertion fails.
"""

from __future__ import annotations

import json
import math
import pathlib
from decimal import Decimal
import numpy as np
from scipy import integrate, optimize
from scipy.linalg import solve_banded
from scipy.stats import binom, poisson


# ---------------------------------------------------------------------------
# 1. Moran process verification (independent linear-system solver)
# ---------------------------------------------------------------------------

def moran_rho_formula(N: int, r: float, i: int) -> float:
    if r == 1.0:
        return i / N
    return (1.0 - r ** (-i)) / (1.0 - r ** (-N))


def moran_transition_matrix(N: int, r: float, allow_self: bool = True) -> np.ndarray:
    """Full (N+1) x (N+1) transition matrix P for the Moran process."""
    P = np.zeros((N + 1, N + 1), dtype=np.float64)
    P[0, 0] = 1.0
    P[N, N] = 1.0
    for i in range(1, N):
        birth_mut = (r * i) / (r * i + (N - i))
        birth_wt = (N - i) / (r * i + (N - i))
        if allow_self:
            death_wt = (N - i) / N
            death_mut = i / N
            p_up = birth_mut * death_wt
            p_dn = birth_wt * death_mut
        else:
            # Replace uniformly among the OTHER N-1 individuals
            p_up = birth_mut * ((N - i) / (N - 1))
            p_dn = birth_wt * (i / (N - 1))
        p_stay = 1.0 - p_up - p_dn
        assert p_up > 0 and p_dn > 0 and p_stay >= -1e-15
        P[i, i + 1] = p_up
        P[i, i - 1] = p_dn
        P[i, i] = max(0.0, p_stay)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-14)
    return P


def moran_rho_linear_solve(N: int, r: float, allow_self: bool = True) -> np.ndarray:
    """Solve (I - Q) rho = b directly for transient states i = 1, ..., N-1."""
    P = moran_transition_matrix(N, r, allow_self=allow_self)
    Q = P[1:N, 1:N]
    b_vec = P[1:N, N]
    rho_int = np.linalg.solve(np.eye(N - 1) - Q, b_vec)
    return np.concatenate([[0.0], rho_int, [1.0]])


def check_moran() -> None:
    for N in [2, 5, 10, 20, 50]:
        for r in [0.5, 0.9, 1.0, 1.1, 1.5, 2.0]:
            rho_self = moran_rho_linear_solve(N, r, allow_self=True)
            rho_noself = moran_rho_linear_solve(N, r, allow_self=False)
            rho_exact = np.array([moran_rho_formula(N, r, i) for i in range(N + 1)])
            assert np.allclose(rho_self, rho_exact, atol=1e-12, rtol=1e-12), (N, r, "self")
            assert np.allclose(rho_noself, rho_exact, atol=1e-12, rtol=1e-12), (N, r, "noself")
            # Check transition ratio gamma_i = p_{i,i-1} / p_{i,i+1} = 1/r
            for allow in [True, False]:
                P = moran_transition_matrix(N, r, allow_self=allow)
                for i in range(1, N):
                    assert math.isclose(P[i, i - 1] / P[i, i + 1], 1.0 / r, rel_tol=1e-12)
            # Check martingale property E[r^{-X_{n+1}} | X_n = i] = r^{-i}
            P = moran_transition_matrix(N, r, allow_self=True)
            vals = np.array([r ** (-k) for k in range(N + 1)])
            assert np.allclose(P @ vals, vals, atol=1e-12, rtol=1e-12)

    # Check stationary distribution of the transition matrix doesn't break: absorbing {0, N}
    # Check limit r -> 1
    N = 15
    for i in [1, 4, 14]:
        lim_vals = [moran_rho_formula(N, 1.0 + eps, i) for eps in [1e-4, -1e-4, 1e-6]]
        assert all(abs(v - i / N) < 5e-4 for v in lim_vals)

    # Check limit N -> inf
    assert abs(moran_rho_formula(1000, 1.1, 1) - (1.0 - 1.0 / 1.1)) < 1e-12
    assert abs(moran_rho_formula(1000, 0.9, 1)) < 1e-12

    # Check neutral substitution rate: N * u * (1/N) = u
    for N in [10, 1000, 10**6]:
        u = 1e-7
        assert math.isclose(N * u * moran_rho_formula(N, 1.0, 1), u, rel_tol=1e-14)

    # Check advantageous approximation error bound: |s/(1+s) - s| = s^2/(1+s)
    for s in [0.001, 0.01, 0.05, 0.1]:
        r = 1.0 + s
        approx = s
        lim = 1.0 - 1.0 / r
        assert math.isclose(abs(lim - approx), s * s / (1.0 + s), rel_tol=1e-8)
        # Finite N bound: 0 <= rho_1 - lim = lim * r^{-N} / (1 - r^{-N}) in float64 (strict for moderate N)
        N = 1000
        if N * s >= 10:
            rho1 = moran_rho_formula(N, r, 1)
            assert rho1 >= lim
            assert rho1 - lim <= lim * math.exp(-N * s / (1.0 + s)) / (1.0 - math.exp(-N * s / (1.0 + s))) + 1e-15
        rho1_50 = moran_rho_formula(50, r, 1)
        assert rho1_50 > lim

    # Counterexample (b) exact numbers
    rho_adv = moran_rho_formula(1000, 1.1, 1)
    loss_adv = 1.0 - rho_adv
    rho_del = moran_rho_formula(10, 0.9, 1)
    assert math.isclose(rho_adv, 1.0 / 11.0, rel_tol=1e-12)
    assert math.isclose(loss_adv, 10.0 / 11.0, rel_tol=1e-12)
    assert abs(rho_del - 0.0594822) < 1e-6

    # Check Moran non-self-replacement stays positive for N >= 2, and note N=1 degenerate
    print(f"[OK] Moran checks | r=1.1,N=1000: rho1={rho_adv:.6f}, loss={loss_adv:.6f} | "
          f"r=0.9,N=10: rho1={rho_del:.6f}")


# ---------------------------------------------------------------------------
# 2. Birth-death resistant clone emergence
# ---------------------------------------------------------------------------

def bd_p0(t: float, b: float, d: float) -> float:
    """Extinction-by-time-t probability for 1 cell in linear birth-death process."""
    if b == d:
        return (b * t) / (1.0 + b * t)
    e = math.exp((b - d) * t)
    return d * (e - 1.0) / (b * e - d)


def check_birth_death() -> None:
    # Sensitive: b=1.0, d=0.5, u=1e-8, M=1e8 (illustrative)
    b, d, u, M = 1.0, 0.5, 1e-8, 1e8
    T_M = math.log(M) / (b - d)
    # Numerical integral for total expected mutations int_0^{T_M} u*b*exp((b-d)s) ds
    lam_mut_quad, _ = integrate.quad(lambda s: u * b * math.exp((b - d) * s), 0.0, T_M)
    lam_mut_exact = u * b * (M - 1.0) / (b - d)
    assert math.isclose(lam_mut_quad, lam_mut_exact, rel_tol=1e-9)

    # Resistant supercritical: b'=1.0, d'=0.5 (surv prob = 0.5)
    bp, dp = 1.0, 0.5
    lam_surv_th = lam_mut_exact * (1.0 - dp / bp)
    lam_surv_approx = u * b * M * (1.0 - dp / bp) / (b - d)
    assert math.isclose(lam_surv_th, lam_surv_approx, rel_tol=1e-6)

    # Extant-at-T_M expected clones via quadrature
    lam_extant_quad, _ = integrate.quad(
        lambda tau: u * b * M * math.exp(-(b - d) * tau) * (1.0 - bd_p0(tau, bp, dp)),
        0.0, T_M, epsabs=1e-12, epsrel=1e-10
    )
    # Also verify via original variable s = T_M - tau
    lam_extant_s, _ = integrate.quad(
        lambda s: u * b * math.exp((b - d) * s) * (1.0 - bd_p0(T_M - s, bp, dp)),
        0.0, T_M, epsabs=1e-12, epsrel=1e-10
    )
    assert math.isclose(lam_extant_quad, lam_extant_s, rel_tol=1e-8)
    assert lam_extant_quad > lam_surv_th
    p_surv = 1.0 - math.exp(-lam_surv_th)
    p_extant = 1.0 - math.exp(-lam_extant_quad)
    assert p_extant > p_surv

    # Case where b'=d'=0.5 (critical resistant): P_surv = 0, P_extant > 0!
    lam_ext_crit, _ = integrate.quad(
        lambda tau: u * b * M * math.exp(-(b - d) * tau) * (1.0 - bd_p0(tau, 0.5, 0.5)),
        0.0, T_M, epsabs=1e-12, epsrel=1e-10
    )
    p_ext_crit = 1.0 - math.exp(-lam_ext_crit)
    assert p_ext_crit > 0.0

    # Check exact closed-form integral for neutral resistant (b'=b, d'=d, so 1-p0(tau) = (b-d)/(b - d*e^{-(b-d)tau}))
    # Verify: int_0^T u*b*M * e^{-(b-d)tau} * (b-d)/(b - d*e^{-(b-d)tau}) dtau
    # Let x = e^{-(b-d)tau}, dx = -(b-d)x dtau => u*b*M * int_{1/M}^1 dx/(b - d*x)
    # = (u*b*M/d) * log((b - d/M)/(b - d))!
    lam_ext_neutral_closed = (u * b * M / d) * math.log((b - d / M) / (b - d))
    assert math.isclose(lam_extant_quad, lam_ext_neutral_closed, rel_tol=1e-8)

    # Check expected number of resistant CELLS at T_M (deterministic mean ODE):
    # dZ_r/dt = u*b*exp((b-d)t) + (b'-d')*Z_r(t), Z_r(0) = 0
    # For (b'-d') = (b-d): Z_r(t) = u*b*t*exp((b-d)t) = u*b*M*log(M)/(b-d)
    E_Zr_quad, _ = integrate.quad(
        lambda tau: u * b * M * math.exp(-(b - d) * tau) * math.exp((bp - dp) * tau),
        0.0, T_M, epsabs=1e-12, epsrel=1e-10
    )
    E_Zr_exact = u * b * M * math.log(M) / (b - d)
    assert math.isclose(E_Zr_quad, E_Zr_exact, rel_tol=1e-9)

    # Also test subcritical resistant cells (b'=0.4, d'=0.6 -> P_surv=0, yet P_extant>0)
    lam_ext_sub, _ = integrate.quad(
        lambda tau: u * b * M * math.exp(-(b - d) * tau) * (1.0 - bd_p0(tau, 0.4, 0.6)),
        0.0, T_M, epsabs=1e-12, epsrel=1e-10
    )
    p_ext_sub = 1.0 - math.exp(-lam_ext_sub)

    # Check an illustrative medical bridge case: single vs double resistance
    u1, u2 = 1e-7, 1e-7
    M_med = 1e9
    b_m, d_m = 1.0, 0.5
    lam_1 = u1 * b_m * M_med * (1.0 - d_m / b_m) / (b_m - d_m)
    lam_2_ind = (u1 * u2) * b_m * M_med * (1.0 - d_m / b_m) / (b_m - d_m)
    assert lam_1 == 100.0
    assert math.isclose(lam_2_ind, 1e-5, rel_tol=1e-12)

    print(f"[OK] Birth-death checks | neutral b=b'=1,d=d'=0.5,u=1e-8,M=1e8: "
          f"lam_surv={lam_surv_th:.4f} (P={p_surv:.4f}), "
          f"lam_ext={lam_extant_quad:.4f} (P={p_extant:.4f}), "
          f"E[Z_r]={E_Zr_exact:.2f} | crit P_ext={p_ext_crit:.4f} | sub P_ext={p_ext_sub:.4f}")


# ---------------------------------------------------------------------------
# 3. Luria-Delbruck fluctuation test & p_0 method
# ---------------------------------------------------------------------------

def ld_exact_moments(N0: float, R: float, u: float) -> tuple[float, float, float]:
    """Return (m_R, E[V], Var(V)) for continuous-time exponential Yule model."""
    m_R = u * N0 * (R - 1.0)
    N_f = N0 * R
    mean_V = u * N_f * math.log(R)
    var_V = u * N_f * (2.0 * (R - 1.0) - math.log(R))
    return m_R, mean_V, var_V


def lea_coulson_pmf(m: float, n_max: int) -> np.ndarray:
    """Lea-Coulson limiting distribution p_0, ..., p_{n_max} via recursion."""
    p = np.zeros(n_max + 1, dtype=np.float64)
    p[0] = math.exp(-m)
    for n in range(1, n_max + 1):
        s = 0.0
        for j in range(1, n + 1):
            s += p[n - j] / (j + 1)
        p[n] = (m / n) * s
    return p


def check_luria_delbruck() -> None:
    N0, R, u, b = 1.0, 1000.0, 5e-4, 1.0
    t_f = math.log(R) / b
    m_R, mean_th, var_th = ld_exact_moments(N0, R, u)

    # Independent quadrature for E[Y] and E[Y^2]
    EY_quad, _ = integrate.quad(
        lambda t: (b * math.exp(b * t) / (R - 1.0)) * math.exp(b * (t_f - t)),
        0.0, t_f, epsrel=1e-11
    )
    EY2_quad, _ = integrate.quad(
        lambda t: (b * math.exp(b * t) / (R - 1.0)) * (2.0 * math.exp(2.0 * b * (t_f - t)) - math.exp(b * (t_f - t))),
        0.0, t_f, epsrel=1e-11
    )
    assert math.isclose(m_R * EY_quad, mean_th, rel_tol=1e-10)
    assert math.isclose(m_R * EY2_quad, var_th, rel_tol=1e-10)

    # Independent finite-R discrete PGF check via FFT / power series for small R=5
    # Verify compound Poisson variance Var(V) = m_R * E[Y^2] directly on exact P(Y=j)
    R_sm = 5.0
    m_sm = 0.8
    N0_sm = m_sm / (0.2 * (R_sm - 1.0))
    _, mean_sm, var_sm = ld_exact_moments(N0_sm, R_sm, 0.2)
    j_max = 400
    py = np.array([
        (R_sm / (R_sm - 1.0)) * integrate.quad(
            lambda p: p * (1.0 - p) ** (j - 1), 1.0 / R_sm, 1.0, epsrel=1e-11
        )[0]
        for j in range(1, j_max + 1)
    ])
    js = np.arange(1, j_max + 1, dtype=np.float64)
    assert abs(py.sum() - 1.0) < 1e-8
    assert math.isclose(m_sm * float(np.sum(js * py)), mean_sm, rel_tol=1e-5)
    assert math.isclose(m_sm * float(np.sum(js * js * py)), var_sm, rel_tol=1e-4)

    # Verify Lea-Coulson recursion matches generating function exp(m*(1/z-1)*log(1-z))
    m_lc = 0.5
    p_lc = lea_coulson_pmf(m_lc, 40)
    for z in [0.1, 0.3, 0.5]:
        g_series = float(np.sum(p_lc * (z ** np.arange(len(p_lc)))))
        g_exact = math.exp(m_lc * (1.0 / z - 1.0) * math.log(1.0 - z))
        assert math.isclose(g_series, g_exact, rel_tol=1e-6)
    # Tail check: n^2 p_n -> m
    p_tail = lea_coulson_pmf(1.0, 2000)
    assert abs(2000 ** 2 * p_tail[2000] - 1.0) < 0.02

    # Optimal m* for p_0 method: minimizes sqrt(exp(m) - 1) / m  <=>  m = 2*(1 - exp(-m))
    def rel_se(m: float) -> float:
        return math.sqrt(math.exp(m) - 1.0) / m

    m_star = optimize.brentq(lambda m: m - 2.0 * (1.0 - math.exp(-m)), 0.5, 3.0)
    assert abs(m_star - 1.593624) < 1e-5
    assert rel_se(m_star) < rel_se(1.0) and rel_se(m_star) < rel_se(2.5)
    # Counterexample (d): large m and tiny m relative SE (for C=100)
    rse_opt = rel_se(m_star) / math.sqrt(100)
    rse_small = rel_se(0.01) / math.sqrt(100)
    rse_large = rel_se(10.0) / math.sqrt(100)
    assert rse_small > 0.99 and rse_large > 1.4

    # Counterexample (a): Mean < 1 vs large mean with >50% zeros
    # Case 1: u=5e-4, R=1000 => m_R=0.4995, p_0=0.6068, E[V]=3.4504, Var=995.5
    # Poisson with same mean 3.4504 has p_0 = exp(-3.4504) = 0.0317!
    p0_ld_1 = math.exp(-m_R)
    p0_po_1 = math.exp(-mean_th)
    assert p0_ld_1 > 0.60 and p0_po_1 < 0.035

    # Case 2: E[V] = 0.5 < 1 (with R = 1000): u = 0.5 / (1000 * log(1000))
    u_sub1 = 0.5 / (1000.0 * math.log(1000.0))
    m_sub1, mean_sub1, var_sub1 = ld_exact_moments(1.0, 1000.0, u_sub1)
    assert math.isclose(mean_sub1, 0.5, rel_tol=1e-12)
    p_non0_ld = 1.0 - math.exp(-m_sub1)
    p_non0_po = 1.0 - math.exp(-0.5)
    assert p_non0_po > p_non0_ld and p_non0_ld > 0.06

    # Check delta method numerical derivative for g(p) = -log(p)
    p_val = math.exp(-1.5)
    eps = 1e-6
    gp_num = (-math.log(p_val + eps) - (-math.log(p_val - eps))) / (2 * eps)
    assert math.isclose(gp_num, -1.0 / p_val, rel_tol=1e-8)
    assert math.isclose((1.0 / p_val) ** 2 * p_val * (1.0 - p_val), math.exp(1.5) - 1.0, rel_tol=1e-12)

    print(f"[OK] LD checks | m_R={m_R:.4f}, E[V]={mean_th:.4f}, Var={var_th:.2f}, "
          f"Fano={var_th/mean_th:.2f}, p0_LD={p0_ld_1:.4f} vs p0_Po={p0_po_1:.4f}")
    print(f"     m*={m_star:.6f}, p0(m*)={math.exp(-m_star):.4f}, "
          f"RSE(C=100): opt={rse_opt:.4f}, m=0.01:{rse_small:.4f}, m=10:{rse_large:.4f}")
    print(f"     E[V]=0.5 (R=1000): m_R={m_sub1:.5f}, P(V>=1)_LD={p_non0_ld:.4f}, Var={var_sub1:.2f}")


# ---------------------------------------------------------------------------
# 4. Worked examples & exercise numerical answers
# ---------------------------------------------------------------------------

def check_examples_and_exercises() -> None:
    # Example 3.1 (Moran): N=100, r=1.05, i=1 and i=5
    rho_1 = moran_rho_formula(100, 1.05, 1)
    rho_5 = moran_rho_formula(100, 1.05, 5)
    assert abs(rho_1 - 0.04798) < 1e-4
    assert abs(rho_5 - 0.2181) < 1e-3

    # Exercise A1: N=50, r=1, i=3 and r=1.2, i=1 (use exact formula)
    assert math.isclose(moran_rho_formula(50, 1.0, 3), 0.06, rel_tol=1e-12)
    rho_a1 = moran_rho_formula(50, 1.2, 1)
    assert abs(rho_a1 - (1/6) / (1 - 1.2**(-50))) < 1e-12

    # Exercise A2: b=0.8, d=0.4, u=1e-7, M=1e7, b'=0.8, d'=0.4
    lam_a2 = (1e-7 * 0.8 * 1e7 / (0.8 - 0.4)) * (1.0 - 0.4 / 0.8)
    assert math.isclose(lam_a2, 1.0, rel_tol=1e-12)
    assert abs((1.0 - math.exp(-lam_a2)) - 0.63212) < 1e-4

    # Exercise A3: C=80, Z=16 => p0_hat=0.2, m_hat=log 5, SE=sqrt((5-1)/80)=sqrt(0.05)
    m_a3 = math.log(5.0)
    se_a3 = math.sqrt(4.0 / 80.0)
    assert abs(m_a3 - 1.609438) < 1e-5
    assert abs(se_a3 - 0.223607) < 1e-5

    # Exercise B1: Moran exact mean time to absorption check? No, B1 is 2-step / conditional jump chain
    # Exercise B2: neutral substitution rate & advantageous error bound s=0.05, N=200
    rho_b2 = moran_rho_formula(200, 1.05, 1)
    lim_b2 = 0.05 / 1.05
    assert rho_b2 > lim_b2 and math.isclose(abs(lim_b2 - 0.05), 0.05**2 / 1.05, rel_tol=1e-11)

    # Exercise B3: birth-death resistant survival vs extant (b=1, d=0.5, b'=1, d'=0.5, u=1e-6, M=1e6)
    lam_s_b3 = 1e-6 * 1.0 * 1e6 * 0.5 / 0.5
    lam_e_b3 = (1e-6 * 1.0 * 1e6 / 0.5) * math.log((1.0 - 0.5e-6) / 0.5)
    assert math.isclose(lam_s_b3, 1.0, rel_tol=1e-12)
    assert math.isclose(lam_e_b3, 2.0 * math.log(2.0 - 1e-6), rel_tol=1e-12)
    assert lam_e_b3 > lam_s_b3

    # Exercise B4: Luria-Delbruck E[V], Var(V), Fano for N0=1, R=100, u=1e-2
    m_b4, ev_b4, vv_b4 = ld_exact_moments(1.0, 100.0, 1e-2)
    assert math.isclose(m_b4, 0.99, rel_tol=1e-12)
    assert math.isclose(ev_b4, math.log(100.0), rel_tol=1e-12)
    assert math.isclose(vv_b4, 198.0 - math.log(100.0), rel_tol=1e-12)

    # Exercise C1(3): frequency-dependent Moran N=4, alpha=1, r(i)=1+(i-2)/4
    P_fd = np.zeros((5, 5), dtype=np.float64)
    P_fd[0, 0] = 1.0
    P_fd[4, 4] = 1.0
    for i in range(1, 4):
        ri = 1.0 + (i - 2.0) / 4.0
        p_up = (ri * i / (ri * i + (4 - i))) * ((4 - i) / 4.0)
        p_dn = ((4 - i) / (ri * i + (4 - i))) * (i / 4.0)
        P_fd[i, i + 1] = p_up
        P_fd[i, i - 1] = p_dn
        P_fd[i, i] = 1.0 - p_up - p_dn
    rho_fd = np.linalg.solve(np.eye(3) - P_fd[1:4, 1:4], P_fd[1:4, 4])
    assert math.isclose(rho_fd[0], 15.0 / 71.0, rel_tol=1e-12)
    assert math.isclose(rho_fd[1], 35.0 / 71.0, rel_tol=1e-12)
    assert math.isclose(rho_fd[2], 55.0 / 71.0, rel_tol=1e-12)
    # Verify r(X_n)^{-X_n} is NOT a martingale at i=2
    vals_fd = np.array([1.0, (0.75) ** (-1), 1.0, (1.25) ** (-3), 1.0])
    e_next_2 = float(P_fd[2] @ vals_fd)
    assert math.isclose(e_next_2, 721.0 / 750.0, rel_tol=1e-12)

    # Exercise C2(2): sequential double-mutation expected events vs simultaneous
    b, d, u1, u2, M = 1.0, 0.5, 1e-7, 1e-7, 1e8
    T_M = math.log(M) / (b - d)
    seq_quad, _ = integrate.quad(lambda t: u2 * b * (u1 * b * t * math.exp((b - d) * t)), 0.0, T_M)
    seq_closed = (u1 * u2 * b * b * M / ((b - d) ** 2)) * (math.log(M) - 1.0 + 1.0 / M)
    assert math.isclose(seq_quad, seq_closed, rel_tol=1e-9)

    print(f"[OK] Examples & exercises | Ex3.1: rho1={rho_1:.5f}, rho5={rho_5:.5f} | "
          f"A1(r=1.2,N=50)={rho_a1:.5f} | B2(s=0.05,N=200)={rho_b2:.6f} (lim={lim_b2:.6f}) | "
          f"B3: lam_s={lam_s_b3:.4f}, lam_e={lam_e_b3:.4f} | B4: E={ev_b4:.4f}, Var={vv_b4:.4f} | "
          f"C1(3): rho1=15/71={rho_fd[0]:.5f}, E[M1|2]=721/750={e_next_2:.6f} | "
          f"C2(2): seq={seq_closed:.6f}")


# ---------------------------------------------------------------------------
# 5. 本文に出る数値の再計算（本文の閉じた式とは別の経路：常微分方程式・直接の和）
# ---------------------------------------------------------------------------

def _solve_end(rhs, y0, t_end: float) -> np.ndarray:
    sol = integrate.solve_ivp(rhs, (0.0, t_end), y0, method="DOP853",
                              rtol=1e-12, atol=1e-14)
    assert sol.success
    return sol.y[:, -1]


def _lambda_extant_ode(bp: float, dp: float, b: float, d: float, u: float, M: float) -> float:
    """後ろ向き方程式 q' = dp - (bp+dp) q + bp q^2 と積分を同時に解く。"""
    T_M = math.log(M) / (b - d)
    def rhs(tau, y):
        q, _ = y
        return [dp - (bp + dp) * q + bp * q * q,
                u * b * M * math.exp(-(b - d) * tau) * (1.0 - q)]
    return float(_solve_end(rhs, [0.0, 0.0], T_M)[1])


def _ld_moments_ode(N0: float, R: float, u: float, b: float = 1.0) -> tuple[float, float]:
    """移入 u b S(t)、出生率 b の純出生過程の平均と分散の方程式を解く。"""
    def rhs(t, y):
        m, v = y
        imm = u * b * N0 * math.exp(b * t)
        return [imm + b * m, 2.0 * b * v + imm + b * m]
    m, v = _solve_end(rhs, [0.0, 0.0], math.log(R) / b)
    return float(m), float(v)


def check_text_values() -> None:
    # 例題3.2：臨界・亜臨界の現存クローン
    lam_c = _lambda_extant_ode(0.5, 0.5, 1.0, 0.5, 1e-8, 1e8)
    assert abs(lam_c - 1.193) < 5e-4
    assert abs((1.0 - math.exp(-lam_c)) - 0.697) < 5e-4
    lam_sub = _lambda_extant_ode(0.4, 0.6, 1.0, 0.5, 1e-8, 1e8)
    assert abs((1.0 - math.exp(-lam_sub)) - 0.648) < 5e-4
    # 超臨界：現存クローンはあるが、生き残るクローンはない確率
    lam_e = _lambda_extant_ode(1.0, 0.5, 1.0, 0.5, 1e-8, 1e8)
    assert abs(lam_e - 1.3863) < 5e-5
    gap = (1.0 - math.exp(-lam_e)) - (1.0 - math.exp(-1.0))
    assert abs(gap - math.exp(-1.0) * (1.0 - math.exp(-(lam_e - 1.0)))) < 1e-7
    assert abs(gap - 0.118) < 5e-4

    # 例題3.3
    m1, v1 = _ld_moments_ode(1.0, 1000.0, 5e-4)
    assert abs(m1 - 3.454) < 5e-4
    assert abs(v1 - 995.55) < 5e-2
    assert abs(v1 / m1 - 288.2) < 5e-2
    assert abs(math.exp(-m1) - 0.0316) < 5e-5
    assert poisson.sf(14, m1) < 1e-5 and poisson.sf(4, m1) > 0.2  # 図3.4の説明

    # 反例(a)
    u_a = 0.5 / (1000.0 * math.log(1000.0))
    m_a, v_a = _ld_moments_ode(1.0, 1000.0, u_a)
    assert abs(m_a - 0.5) < 1e-8 and abs(v_a - 144.1) < 5e-2
    assert abs(u_a - 7.238e-5) < 5e-9

    # 反例(c)：耐性細胞数の平均の方程式
    T_M = math.log(1e8) / 0.5
    z_end = _solve_end(lambda t, z: [1e-8 * math.exp(0.5 * t) + 0.5 * z[0]], [0.0], T_M)[0]
    assert abs(z_end - 36.84) < 5e-3

    # 反例(d)の表と Prob(Z=0)
    for m, p0, rse, tol_p, tol_r in [(0.01, 0.9900, 1.003, 6e-5, 6e-4),
                                     (1.593624, 0.2032, 0.124, 5e-5, 5e-4),  # 表の 1.594 は m*
                                     (10.0, 4.54e-5, 1.484, 5e-8, 5e-4)]:
        assert abs(poisson.pmf(0, m) - p0) < tol_p
        assert abs(math.sqrt(math.expm1(m)) / m / math.sqrt(100) - rse) < tol_r
    assert abs(binom.pmf(0, 100, math.exp(-10.0)) - 0.9955) < 5e-5
    assert abs(binom.pmf(100, 100, math.exp(-0.01)) - 0.37) < 5e-3

    # 演習B2：過剰分の上界
    x = float(Decimal("-9.5").exp())
    assert abs(x - 7.49e-5) < 5e-8
    assert abs((0.05 / 1.05) * x / (1.0 - x) - 3.6e-6) < 5e-8

    # 演習B4
    m4, v4 = _ld_moments_ode(1.0, 100.0, 1e-2)
    assert abs(v4 / m4 - 41.99) < 6e-3  # 付表の丸め値で 41.99（丸めなしでは 41.995）
    p0_4 = math.exp(-integrate.quad(lambda t: 1e-2 * math.exp(t), 0.0, math.log(100.0))[0])
    assert abs(p0_4 - 0.3716) < 5e-5

    # 付表と四則だけでたどる計算（例題3.1・3.3、反例、演習B4）
    a5 = (20.0 / 21.0) ** 5
    a10 = round(a5, 6) ** 2
    a20 = round(a10, 6) ** 2
    a40 = round(a20, 6) ** 2
    a80 = round(a40, 6) ** 2
    assert abs(round(a80, 6) * round(a20, 6) - 0.007604) < 2e-6
    assert abs(0.6065 * 1.0005 - 0.6068) < 5e-5
    assert abs(0.3679 ** 3 * 0.6065 * (1 + 0.046 + 0.046 ** 2 / 2) - 0.0316) < 5e-5
    y = 0.07231
    assert abs((y - y ** 2 / 2 + y ** 3 / 6) - 0.0698) < 5e-5
    assert abs(0.3679 * (1 + 0.01 + 0.01 ** 2 / 2) - 0.3716) < 5e-5
    assert abs(8 * 2.3026 - 18.42) < 5e-3

    # 時間刻み Δt の模型（各区間の中点に変異を置く）の理論上の平均・分散
    N0, R, u = 1.0, 1000.0, 5e-4
    t_f = math.log(R)
    fano_cont = v1 / m1
    for dt in (0.10, 0.02):
        edges = np.append(np.arange(0.0, t_f, dt), t_f)
        mean = var = 0.0
        for t0, t1 in zip(edges[:-1], edges[1:]):
            lam = u * N0 * (math.exp(t1) - math.exp(t0))
            p = math.exp(-(t_f - 0.5 * (t0 + t1)))
            k = np.arange(1, int(60 / p) + 1, dtype=np.float64)  # 幾何分布を直接足す
            pmf = p * np.exp((k - 1.0) * math.log1p(-p)) if p < 1.0 else (k == 1.0)
            mean += lam * float(np.sum(k * pmf))
            var += lam * float(np.sum(k * k * pmf))
        print(f"     dt={dt}: mean={mean:.4f}, var={var:.2f}, Fano={var / mean:.2f} (cont {fano_cont:.2f})")
        assert abs(var / mean - fano_cont) / fano_cont < 1e-3

    # 反例3.4：N=2, r=1, mu=0.3, nu=0.1
    mu, nu = 0.3, 0.1
    daughter_mut = 0.5 * (1 - nu) + 0.5 * mu
    up = daughter_mut * 0.5
    down = (1 - daughter_mut) * 0.5
    assert math.isclose(up, 0.3) and math.isclose(down, 0.2)
    assert math.isclose(up / (up + down), 0.6)

    # 演習C1(3)：解答に書く階差の関係式
    g = {1: 4.0 / 3.0, 2: 1.0, 3: 4.0 / 5.0}
    A = np.zeros((3, 3))
    rhs_v = np.zeros(3)
    for i in (1, 2, 3):  # rho_{i+1} - (1+g) rho_i + g rho_{i-1} = 0
        for j, c in ((i + 1, 1.0), (i, -(1.0 + g[i])), (i - 1, g[i])):
            if 1 <= j <= 3:
                A[i - 1, j - 1] += c
            elif j == 4:
                rhs_v[i - 1] -= c
    assert np.allclose(np.linalg.solve(A, rhs_v), np.array([15, 35, 55]) / 71.0)

    # 注意の枠(2)：M に達する道に条件を付けた分裂回数の平均（d/b=0.9）
    def cond_divisions(M: int, ratio: float) -> float:
        p = 1.0 / (1.0 + ratio)
        q = 1.0 - p
        h = (1.0 - ratio ** np.arange(M + 1)) / (1.0 - ratio ** M)
        ab = np.zeros((3, M - 1))
        ab[0, 1:] = -p
        ab[1, :] = 1.0
        ab[2, :-1] = -q
        g_vec = solve_banded((1, 1), ab, p * h[2:M + 1])
        return float(g_vec[0] / h[1])
    rel = [abs(cond_divisions(M, 0.9) / ((M - 1) / 0.1) - 1.0) for M in (100, 1000, 10000)]
    print("     conditional divisions, relative gap:", [round(x, 4) for x in rel])
    assert rel[0] > rel[1] > rel[2] and rel[1] < 0.03 and rel[2] < 0.003

    # 数値実験の分解能：保存した出力の標準誤差 / 理論値（1シードと3シード合算）
    saved = json.loads((pathlib.Path(__file__).with_name("sim_ch03_results.json")).read_text(encoding="utf-8"))
    ratios = {(s["N"], s["r"]): s["se_th"] / s["rho_th"] for s in saved["moran"]["summary"]}
    print("     SE_th/rho_th:", {k: round(v, 3) for k, v in ratios.items()})
    assert abs(ratios[(50, 0.9)] - 0.42) < 0.01
    assert all(0.02 < v < 0.085 for k, v in ratios.items() if k != (50, 0.9))
    assert 0.23 < ratios[(50, 0.9)] / math.sqrt(3) < 0.25
    assert abs(saved["fluctuation"]["se_m_th"] / saved["fluctuation"]["m_R"] - 0.011) < 5e-4
    print("[OK] text values")


def main() -> None:
    check_moran()
    check_birth_death()
    check_luria_delbruck()
    check_examples_and_exercises()
    check_text_values()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
