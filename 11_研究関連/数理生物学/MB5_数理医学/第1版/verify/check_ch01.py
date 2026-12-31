"""Independent verification script for MB5 Chapter 1 (腫瘍増殖の現象論モデル).

All checks use independent numerical methods (solve_ivp ODE integration,
finite differences, numerical root finding, exact arithmetic) and fail with
non-zero exit status on any discrepancy.
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, brentq, least_squares


def check_explicit_solutions_vs_ode() -> None:
    """Compare closed-form solutions against high-accuracy RK45 integration."""
    t_eval = np.linspace(0.0, 6.0, 61)

    # 1. Exponential: N' = r N
    r, N0 = 0.4, 2.5
    sol = solve_ivp(lambda t, y: [r * y[0]], [0, 6], [N0], t_eval=t_eval, rtol=1e-11, atol=1e-13)
    exact = N0 * np.exp(r * t_eval)
    assert np.max(np.abs(sol.y[0] - exact)) < 1e-8

    # 2. Logistic: N' = r N (1 - N/K)
    r, K, N0 = 0.6, 50.0, 2.0
    sol = solve_ivp(lambda t, y: [r * y[0] * (1.0 - y[0] / K)], [0, 6], [N0], t_eval=t_eval, rtol=1e-11, atol=1e-13)
    exact = K * N0 / (N0 + (K - N0) * np.exp(-r * t_eval))
    assert np.max(np.abs(sol.y[0] - exact)) < 1e-7

    # 3. Generalized logistic: N' = (r/theta) N (1 - (N/K)^theta)
    for theta in (0.5, 2.0, -0.5):
        r, K, N0 = 0.5, 100.0, 3.0
        sol = solve_ivp(
            lambda t, y, th=theta: [(r / th) * y[0] * (1.0 - (y[0] / K) ** th)],
            [0, 6], [N0], t_eval=t_eval, rtol=1e-11, atol=1e-13,
        )
        exact = K * (1.0 + ((K / N0) ** theta - 1.0) * np.exp(-r * t_eval)) ** (-1.0 / theta)
        assert np.max(np.abs(sol.y[0] - exact)) < 1e-6, f"theta={theta}"

    # 4. Gompertz: N' = alpha N log(K/N)
    alpha, K, N0 = 0.3, 1000.0, 1.0
    sol = solve_ivp(
        lambda t, y: [alpha * y[0] * math.log(K / y[0])],
        [0, 6], [N0], t_eval=t_eval, rtol=1e-11, atol=1e-13,
    )
    exact = K * np.exp(np.log(N0 / K) * np.exp(-alpha * t_eval))
    assert np.max(np.abs(sol.y[0] - exact)) < 1e-5

    # 5. Power law: V' = a V^gamma (gamma != 1)
    for gamma in (2.0 / 3.0, 1.5):
        a, V0 = 0.2, 2.0
        t_p = np.linspace(0.0, 1.0, 21)
        sol = solve_ivp(
            lambda t, y, g=gamma: [a * y[0] ** g],
            [0, 1], [V0], t_eval=t_p, rtol=1e-11, atol=1e-13,
        )
        exact = (V0 ** (1.0 - gamma) + a * (1.0 - gamma) * t_p) ** (1.0 / (1.0 - gamma))
        assert np.max(np.abs(sol.y[0] - exact)) < 1e-8
    # Finite-time blow-up check for gamma = 1.5: T* = V0^(1-gamma) / (a*(gamma-1))
    a, V0, gamma = 0.2, 2.0, 1.5
    T_star = V0 ** (1.0 - gamma) / (a * (gamma - 1.0))
    assert abs(T_star - 1.0 / (0.1 * math.sqrt(2.0))) < 1e-12
    assert math.isfinite((V0 ** (1.0 - gamma) + a * (1.0 - gamma) * (0.99 * T_star)) ** (1.0 / (1.0 - gamma)))

    # 6. von Bertalanffy: V' = a V^(2/3) - b V
    a, b, V0 = 3.0, 0.5, 8.0
    sol = solve_ivp(
        lambda t, y: [a * y[0] ** (2.0 / 3.0) - b * y[0]],
        [0, 6], [V0], t_eval=t_eval, rtol=1e-11, atol=1e-13,
    )
    exact = (a / b + (V0 ** (1.0 / 3.0) - a / b) * np.exp(-b * t_eval / 3.0)) ** 3
    assert np.max(np.abs(sol.y[0] - exact)) < 1e-6


def check_inflection_points() -> None:
    """Verify inflection points by maximizing f(N) numerically."""
    K = 120.0
    # Logistic: K/2
    res = minimize_scalar(lambda N: -0.5 * N * (1.0 - N / K), bounds=(1e-6, K), method="bounded")
    assert abs(res.x - K / 2.0) < 1e-4

    # Generalized logistic: K * (1 + theta)^(-1/theta) for theta > -1, theta != 0
    for theta in (-0.5, 0.2, 1.0, 2.0):
        res = minimize_scalar(
            lambda N, th=theta: -(0.5 / th) * N * (1.0 - (N / K) ** th),
            bounds=(1e-6, K), method="bounded",
        )
        expected = K * (1.0 + theta) ** (-1.0 / theta)
        assert abs(res.x - expected) < 1e-3, f"theta={theta}: {res.x} vs {expected}"

    # Gompertz: K/e
    res = minimize_scalar(lambda N: -0.3 * N * math.log(K / N), bounds=(1e-6, K), method="bounded")
    assert abs(res.x - K / math.e) < 1e-4

    # von Bertalanffy: (8/27)*(a/b)^3
    a, b = 3.0, 0.5
    K_vb = (a / b) ** 3
    res = minimize_scalar(
        lambda V: -(a * V ** (2.0 / 3.0) - b * V),
        bounds=(1e-6, K_vb), method="bounded",
    )
    expected = (8.0 / 27.0) * (a / b) ** 3
    assert abs(res.x - expected) < 1e-3

    # Verify generalized logistic inflection converges to K/e as theta -> 0
    th_small = 1e-6
    assert abs(K * (1.0 + th_small) ** (-1.0 / th_small) - K / math.e) < 1e-4


def check_theta_limit_and_gronwall() -> None:
    """Verify uniform convergence of g_theta and solutions to Gompertz as theta -> 0."""
    K, N0, r = 100.0, 2.0, 0.4
    m = 1.0  # compact subset [m, K]
    N_grid = np.linspace(m, K, 500)
    g0 = r * np.log(K / N_grid)
    prev_err = None
    for theta in (0.1, 0.05, 0.025, 0.0125):
        gt = (r / theta) * (1.0 - (N_grid / K) ** theta)
        err = float(np.max(np.abs(gt - g0)))
        # Theoretical bound: |((x^theta - 1)/theta) - log x| <= (|theta|/2) * (log x)^2 * max(1, x^theta)
        # For x = N/K in [m/K, 1] and theta > 0, x^theta <= 1, so bound = r * (theta/2) * (log(K/m))^2
        bound = r * (theta / 2.0) * (math.log(K / m) ** 2)
        assert err <= bound + 1e-12, f"theta={theta}: {err} > {bound}"
        if prev_err is not None:
            assert 1.8 < prev_err / err < 2.2
        prev_err = err

    # Verify non-uniformity on (0, K] (counterexample dropping compactness)
    for theta in (0.5, 0.1, 0.01):
        u = 10.0 / theta  # log(K / N_tiny) = u, so (N_tiny / K)^theta = exp(-10)
        gt_tiny = (r / theta) * (1.0 - math.exp(-10.0))
        g0_tiny = r * u
        assert abs(gt_tiny - g0_tiny) > 3.0 * r / theta * 0.5  # blows up as 1/theta

    # Check Lipschitz constant of f0(N) = r N log(K/N) on [m, K]
    # f0'(N) = r (log(K/N) - 1), so max |f0'(N)| on [m, K] = r * max(|log(K/m) - 1|, 1)
    L_exact = r * max(abs(math.log(K / m) - 1.0), 1.0)
    dN = 1e-6
    N_inner = np.linspace(m + dN, K - dN, 2000)
    f0 = lambda x: r * x * np.log(K / x)
    fd = np.max(np.abs((f0(N_inner + dN) - f0(N_inner - dN)) / (2 * dN)))
    assert abs(fd - L_exact) < 1e-3

    # Check Gronwall bound on solution difference over [0, T]
    T = 4.0
    t_grid = np.linspace(0.0, T, 201)
    N_gomp = K * np.exp(np.log(N0 / K) * np.exp(-r * t_grid))
    for theta in (0.05, 0.01):
        N_gen = K * (1.0 + ((K / N0) ** theta - 1.0) * np.exp(-r * t_grid)) ** (-1.0 / theta)
        max_sol_diff = float(np.max(np.abs(N_gen - N_gomp)))
        delta_th = r * (theta / 2.0) * (math.log(K / m) ** 2)
        gronwall_bound = K * delta_th * T * math.exp(L_exact * T)
        assert max_sol_diff <= gronwall_bound


def check_gompertz_equiv_and_doubling_time() -> None:
    """Verify 2D linear-rate ODE equivalence and doubling time formula."""
    alpha, K, N0 = 0.25, 1000.0, 1.0
    t_eval = np.linspace(0.0, 8.0, 81)
    gamma0 = alpha * math.log(K / N0)

    def rhs(t, z):
        N, g = z
        return [g * N, -alpha * g]

    sol = solve_ivp(rhs, [0, 8], [N0, gamma0], t_eval=t_eval, rtol=1e-11, atol=1e-13)
    N_exact = K * np.exp(np.log(N0 / K) * np.exp(-alpha * t_eval))
    assert np.max(np.abs(sol.y[0] - N_exact)) < 1e-6

    # Doubling time T_d(t): N(t + T_d) = 2 N(t) when 2 N(t) < K
    for t in (0.0, 1.0, 2.0, 4.0):
        Nt = K * math.exp(math.log(N0 / K) * math.exp(-alpha * t))
        assert 2 * Nt < K
        Td = -(1.0 / alpha) * math.log(1.0 - math.log(2.0) / math.log(K / Nt))
        N_next = K * math.exp(math.log(N0 / K) * math.exp(-alpha * (t + Td)))
        assert abs(N_next - 2.0 * Nt) / (2.0 * Nt) < 1e-12
        # Check dT_d/dt > 0 via finite difference
        dt = 1e-5
        Nt2 = K * math.exp(math.log(N0 / K) * math.exp(-alpha * (t + dt)))
        Td2 = -(1.0 / alpha) * math.log(1.0 - math.log(2.0) / math.log(K / Nt2))
        assert (Td2 - Td) / dt > 0.0
        # Check closed-form derivative dT_d/dt = log(2) / (log(K/N(t)) - log(2))
        deriv_exact = math.log(2.0) / (math.log(K / Nt) - math.log(2.0))
        assert abs((Td2 - Td) / dt - deriv_exact) < 1e-4

    # Check exact value at t = 0: N0 = 1, K = 1000, alpha = 0.25
    # log(K/N0) = log(1000) = 6.907755..., Td(0) = -(1/0.25)*log(1 - log2/log1000)
    Td0 = -(1.0 / alpha) * math.log(1.0 - math.log(2.0) / math.log(1000.0))
    assert abs(Td0 - 0.4229779) < 1e-5


def check_spherical_shell() -> None:
    """Verify spherical tumor with proliferating outer shell of constant thickness h."""
    r, h = 0.5, 0.2  # mm
    R0 = 0.05  # starts inside R <= h

    def rhs_R(t, y):
        R = y[0]
        if R <= h:
            return [r * R / 3.0]
        return [r * R * (1.0 - (1.0 - h / R) ** 3) / 3.0]

    # Check continuity and C^1 smoothness at R = h
    eps = 1e-7
    f_left = rhs_R(0, [h - eps])[0]
    f_right = rhs_R(0, [h + eps])[0]
    assert abs(f_left - f_right) < 1e-6
    # Left derivative is r/3, right derivative at R = h+:
    # d/dR [r/3 * (R - (R-h)^3 / R^2)] = r/3 * [1 - 3(R-h)^2/R^2 + 2(R-h)^3/R^3] -> r/3 as R -> h+
    df_left = (rhs_R(0, [h])[0] - rhs_R(0, [h - 1e-6])[0]) / 1e-6
    df_right = (rhs_R(0, [h + 1e-6])[0] - rhs_R(0, [h])[0]) / 1e-6
    assert abs(df_left - r / 3.0) < 1e-4
    assert abs(df_right - r / 3.0) < 1e-4

    # Integrate and compare with exponential phase and large-R linear slope rh
    t_cross = (3.0 / r) * math.log(h / R0)
    sol = solve_ivp(rhs_R, [0, 120.0], [R0], t_eval=[t_cross, 100.0, 120.0], rtol=1e-10, atol=1e-12)
    assert abs(sol.y[0, 0] - h) < 1e-7
    slope_late = (sol.y[0, 2] - sol.y[0, 1]) / 20.0
    assert abs(slope_late - r * h) / (r * h) < 0.03, f"slope_late={slope_late}, rh={r*h}"
    # Check V^(1/3) linear growth asymptotically:
    # (4pi/3)^(1/3) * (r*h) = slope of V^(1/3)
    # Also exact V'(t) = r * (4pi/3) * (R^3 - (R-h)^3)
    R_test = 10.0
    Vp_exact = r * (4.0 * math.pi / 3.0) * (R_test ** 3 - (R_test - h) ** 3)
    Vp_from_R = 4.0 * math.pi * R_test ** 2 * rhs_R(0, [R_test])[0]
    assert abs(Vp_exact - Vp_from_R) < 1e-10
    # Check asymptotic expansion: r/3 * R * (3h/R - 3h^2/R^2 + h^3/R^3) = rh - rh^2/R + rh^3/(3R^2)
    exact_rhs = rhs_R(0, [R_test])[0]
    poly_rhs = r * h - r * h ** 2 / R_test + r * h ** 3 / (3.0 * R_test ** 2)
    assert abs(exact_rhs - poly_rhs) < 1e-12


def check_extrapolation_and_overlay() -> None:
    """Verify the 3-point overlay curves, age discrepancy, and worked example."""
    # Exact 3-point overlay data (illustrative, NOT clinical):
    # Points at t = 0, 1, 2 (months), generated from Gompertz (N0=1, K=1000, alpha=0.25)
    # rounded nicely for the worked example & figure:
    # Check exact values first:
    N0, K_g, alpha = 1.0, 1000.0, 0.25
    t_pts = np.array([0.0, 1.0, 2.0])
    N_pts_exact = K_g * np.exp(np.log(N0 / K_g) * np.exp(-alpha * t_pts))
    print("Overlay exact Gompertz at t=0,1,2:", np.round(N_pts_exact, 4))
    # Also verify exact 4-model overlay parameters used in fig:01-overlay
    t_ov = np.array([0.0, 1.0, 2.0])
    N_ov = np.array([1.0, 4.6, 11.5])
    y_ov = np.log(N_ov)
    u_ov = N_ov ** (1.0 / 3.0)
    r_e, ln0_e = np.polyfit(t_ov, y_ov, 1)
    assert abs(ln0_e - 0.1016) < 1e-3 and abs(r_e - 1.2212) < 1e-3
    rg = (y_ov[2] - y_ov[1]) / (y_ov[1] - y_ov[0])
    assert abs((-math.log(rg)) - 0.5101) < 1e-3
    assert abs(((y_ov[1] - y_ov[0]) / (1.0 - rg)) - 3.8193) < 1e-3
    rvb = (u_ov[2] - u_ov[1]) / (u_ov[1] - u_ov[0])
    kvb = -math.log(rvb)
    u_inf = u_ov[0] + (u_ov[1] - u_ov[0]) / (1.0 - rvb)
    assert abs(kvb - 0.1099) < 1e-3 and abs(u_inf - 7.3699) < 1e-3
    for ti, Ni in zip(t_ov, N_ov):
        assert abs(16.4286 / (1.0 + 15.4286 * math.exp(-1.7918 * ti)) - Ni) < 5e-3
        assert abs(math.exp(3.8193 * (1.0 - math.exp(-0.5101 * ti))) - Ni) < 5e-3
        assert abs((7.3699 - 6.3699 * math.exp(-0.1099 * ti)) ** 3 - Ni) < 1e-2

    # Numbers quoted for fig:01-overlay (text of section 1.1)
    res_e = y_ov - (ln0_e + r_e * t_ov)
    assert abs(math.sqrt(float(np.mean(res_e ** 2))) - 0.144) < 5e-4
    assert round(16.4286) == 16
    assert round(math.exp(3.8193)) == 46
    assert round(7.3699 ** 3) == 400
    assert round((7.3699 - 6.3699 * math.exp(-1.099)) ** 3) == 144
    assert abs(math.exp(0.1016 + 12.212) / 1e5 - 2.2) < 0.05

    # Check worked example: exact 2-point Gompertz (with K fixed) vs exponential
    # Use clean numbers so reader can reproduce with appendix log/exp tables!
    # Suppose N(0) = 1, N(1) = e^1 (or say N(0)=10^6, N(1)=10^7, K=10^9) -> easy with log10!
    # With K=10^9, N(0)=10^6, N(1)=10^7:
    #   Exponential: N_exp(t) = 10^(6 + t)  -> at t=4: 10^10!
    #   Gompertz: d = log(10^9/10^6) = 3*log10, d*(1 - e^{-alpha}) = log10 => 1 - e^{-alpha} = 1/3 => e^{-alpha} = 2/3!
    #   Then at any integer t: log(N_G(t)/10^6) = 3*log10*(1 - (2/3)^t) => N_G(t) = 10^(6 + 3*(1 - (2/3)^t))!
    #   NO transcendental approximations needed for t=0,1,2,3,4!!
    #   At t=0: 10^6; t=1: 10^7; t=2: 10^(23/3); t=3: 10^(73/9); t=4: 10^(227/27) < 10^9!
    assert abs((1.0 - (2.0 / 3.0) ** 1) * 3.0 - 1.0) < 1e-12
    assert abs(6.0 + 3.0 * (1.0 - (2.0 / 3.0) ** 4) - 227.0 / 27.0) < 1e-12
    N_exp_4 = 10.0 ** 10
    N_g_4 = 10.0 ** (227.0 / 27.0)
    assert N_exp_4 / N_g_4 > 38.0  # ratio = 10^(43/27) ≈ 39.1!
    print(f"Clean worked example t=4 ratio N_exp/N_G = 10^(43/27) = {10**(43/27):.2f}")

    # Check backward extrapolation age discrepancy formula:
    # Given current size N1 in (1, K) and current specific growth rate g1 = alpha*log(K/N1) > 0:
    # Exponential age to N=1: t_exp = log(N1) / g1
    # Gompertz age to N=1: from log(K/1) = log(K/N1) * exp(alpha * t_G)
    #   => t_G = (1/alpha) * log(log(K) / log(K/N1))
    #          = (log(K/N1)/g1) * log(1 + log(N1)/log(K/N1))
    # Check strictly t_G < t_exp using log(1 + x) < x for x > 0!
    K_age = 1e9
    N1 = 1e6
    alpha_age = 0.2
    g1 = alpha_age * math.log(K_age / N1)
    t_exp = math.log(N1) / g1
    t_G = (1.0 / alpha_age) * math.log(math.log(K_age) / math.log(K_age / N1))
    assert t_G < t_exp
    # Verify N( -t_G ) = 1
    assert abs(K_age * math.exp(math.log(N1 / K_age) * math.exp(alpha_age * t_G)) - 1.0) < 1e-8
    # Verify cell-cycle violation condition: T_d(t) < T_c <=> g(N) > log(2) / T_c (approximately)
    # Exact: -(1/alpha) * log(1 - log2/log(K/N)) < T_c <=> log(K/N) > log2 / (1 - e^{-alpha*T_c})
    Tc = 0.05  # e.g., ~1.5 days in months
    alpha_fast = 0.35  # at N=1, K=1e9:
    Td_at_1 = -(1.0 / alpha_fast) * math.log(1.0 - math.log(2.0) / math.log(K_age))
    rhs_cond = math.log(2.0) / (1.0 - math.exp(-alpha_fast * Tc))
    assert (Td_at_1 < Tc) == (math.log(K_age) > rhs_cond)
    print(f"Backward extrapolation: t_exp={t_exp:.3f}, t_G={t_G:.3f}, diff={t_exp - t_G:.3f}, Td(N=1)={Td_at_1:.4f}")


def check_sensitivity_and_fisher() -> None:
    """Verify early-time sensitivity of log N(t) for Gompertz."""
    N0, K, alpha = 1.0, 1000.0, 0.25
    d = math.log(K / N0)
    t = np.linspace(0.0, 3.0, 7)

    def logN(p):
        ln0, dp, al = p
        return ln0 + dp * (1.0 - np.exp(-al * t))

    p0 = np.array([math.log(N0), d, alpha])
    eps = 1e-6
    J_fd = np.column_stack([
        (logN(p0 + eps * np.eye(3)[j]) - logN(p0 - eps * np.eye(3)[j])) / (2 * eps)
        for j in range(3)
    ])
    J_exact = np.column_stack([
        np.ones_like(t),
        1.0 - np.exp(-alpha * t),
        d * t * np.exp(-alpha * t),
    ])
    assert np.max(np.abs(J_fd - J_exact)) < 1e-7

    # Check collinearity / condition number comparing early window [0, 3] vs full window [0, 21]
    t_B = np.linspace(0.0, 21.0, 7)
    JA = np.column_stack([np.ones_like(t), 1.0 - np.exp(-alpha * t), d * t * np.exp(-alpha * t)])
    JB = np.column_stack([np.ones_like(t_B), 1.0 - np.exp(-alpha * t_B), d * t_B * np.exp(-alpha * t_B)])
    # Fisher information I = J^T J / sigma^2 (sigma = 0.08)
    sig = 0.08
    IA = (JA.T @ JA) / sig ** 2
    IB = (JB.T @ JB) / sig ** 2
    se_logK_A = math.sqrt(np.linalg.inv(IA)[1, 1])  # d = log(K/N0)
    se_logK_B = math.sqrt(np.linalg.inv(IB)[1, 1])
    print(f"CRLB SD of d=log(K/N0): Window A={se_logK_A:.3f}, Window B={se_logK_B:.3f}, ratio={se_logK_A/se_logK_B:.1f}")
    assert se_logK_A / se_logK_B > 10.0

    # Check correlation between d_hat and alpha_hat in Window A is close to -1
    covA = np.linalg.inv(IA)
    corr_da = covA[1, 2] / math.sqrt(covA[1, 1] * covA[2, 2])
    print(f"CRLB corr(d, alpha) in Window A: {corr_da:.4f}")
    assert corr_da < -0.95


def check_exercises() -> None:
    """Spot-check exact algebraic answers for Chapter 1 exercises."""
    # A1: Exponential doubling time T_d = log(2)/r
    # r = log(2)/3 -> N(6) = 4 N0
    assert abs(math.exp((math.log(2) / 3.0) * 6.0) - 4.0) < 1e-12
    # A2: Logistic inflection K/2 and peak growth rate rK/4
    r, K = 0.8, 200.0
    assert abs(r * (K / 2) * (1 - 0.5) - r * K / 4) < 1e-12
    # A3: Gompertz exact ratio of log(K/N(t)): log(K/N(t)) = log(K/N0) * exp(-alpha*t)
    # If N0=1, K=e^8, alpha=log2 => at t=1: N=e^4, t=2: N=e^2? Wait: log(K/N) halves => N(1)=e^4, N(2)=e^6, N(3)=e^7!
    assert abs(math.exp(8.0 - 8.0 * 0.5 ** 3) - math.exp(7.0)) < 1e-12
    # B2: Exact age difference when N0=1, N1=e^2, K=e^10, g1=0.4
    # => alpha = 0.4 / 8 = 0.05; t_exp = 2 / 0.4 = 5; t_G = (1/0.05) * log(10/8) = 20 * log(5/4)
    assert abs((1 / 0.05) * math.log(10 / 8) - 20 * math.log(1.25)) < 1e-12
    assert 20 * math.log(1.25) < 5.0
    # C1: Generalised logistic with theta=-1/3 (von Bertalanffy special case!)
    # N' = (r/(-1/3)) N (1 - (N/K)^{-1/3}) = 3r N^{2/3} K^{1/3} - 3r N => a = 3r K^{1/3}, b = 3r!
    r, K = 0.2, 64.0
    a, b = 3 * r * K ** (1 / 3), 3 * r
    V = 27.0
    lhs = (r / (-1 / 3)) * V * (1 - (V / K) ** (-1 / 3))
    rhs = a * V ** (2 / 3) - b * V
    assert abs(lhs - rhs) < 1e-12


def check_quoted_numbers() -> None:
    """Numbers quoted in the text and in the answers."""
    # CRLB of d and corr(d, alpha), 7 equally spaced points
    def crlb(T: float) -> tuple[float, float]:
        t = np.linspace(0.0, T, 7)
        J = np.column_stack([np.ones_like(t), 1.0 - np.exp(-0.25 * t), math.log(1000.0) * t * np.exp(-0.25 * t)])
        C = 0.08 ** 2 * np.linalg.inv(J.T @ J)
        return math.sqrt(C[1, 1]), C[1, 2] / math.sqrt(C[1, 1] * C[2, 2])

    sdA, rhoA = crlb(3.0)
    sdB, rhoB = crlb(21.0)
    assert abs(sdA - 1.103) < 5e-4 and abs(sdB - 0.090) < 5e-4
    assert abs(rhoA + 0.988) < 5e-4 and abs(rhoB + 0.108) < 5e-4
    assert abs(sdA / sdB - 12.2) < 0.05

    # Exercise 1.9(3): CRLB(d) * (alpha T)^4 -> 4 sigma^2 / ||(E - Pi0) s^2||^2
    s_ = np.linspace(0.0, 1.0, 7)
    X = np.column_stack([np.ones_like(s_), s_])
    res = s_ ** 2 - X @ np.linalg.lstsq(X, s_ ** 2, rcond=None)[0]
    limit = 4.0 * 0.08 ** 2 / float(res @ res)
    errs = []
    for eps in (1e-1, 1e-2):
        T = eps / 0.25
        t = T * s_
        J = np.column_stack([np.ones_like(t), -np.expm1(-0.25 * t), math.log(1000.0) * t * np.exp(-0.25 * t)])
        # residual of column 2 after projecting on columns 1 and 3 (QR, avoids forming J^T J)
        Q, _ = np.linalg.qr(J[:, [0, 2]])
        v = J[:, 1] - Q @ (Q.T @ J[:, 1])
        errs.append(abs(0.08 ** 2 / float(v @ v) * eps ** 4 / limit - 1.0))
    assert errs[0] < 0.2 and errs[1] < 0.02, errs

    # Non-existence of the MLE: t = (0,1,2), y = (0,1,3); inf S = 1/6 is not attained
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 3.0])
    b, a = np.polyfit(t, y, 1)
    assert abs(float(np.sum((y - a - b * t) ** 2)) - 1.0 / 6.0) < 1e-12

    def S(alpha: float) -> float:
        d = b / alpha
        return float(np.sum((y - a - d * (-np.expm1(-alpha * t))) ** 2))

    vals = [S(al) for al in (0.1, 0.01, 0.001, 0.0001)]
    assert all(v > 1.0 / 6.0 for v in vals) and all(x > z for x, z in zip(vals, vals[1:]))
    assert vals[-1] - 1.0 / 6.0 < 1e-4
    rng = np.random.default_rng(1)
    for _ in range(20):
        x0 = [rng.uniform(-1, 1), rng.uniform(0.5, 20), rng.uniform(0.01, 2)]
        fit = least_squares(lambda p: y - p[0] - p[1] * (-np.expm1(-p[2] * t)), x0,
                            bounds=([-10, 1e-8, 1e-6], [10, 1e7, 10]))
        assert 2.0 * fit.cost > 1.0 / 6.0 - 1e-12

    # Doubling times in exercises 1.3 and 1.7
    al = math.log(2.0)
    assert abs(-math.log(1.0 - math.log(2.0) / 8.0) / al - 0.131) < 5e-4
    Tg = -math.log(1.0 - math.log(2.0) / (2.0 * math.log(10.0))) / math.log(1.5)
    assert abs(Tg - 0.402) < 5e-4
    assert abs(Tg / math.log10(2.0) - 1.34) < 0.005
    # Exercise 1.7(2): d = log10(K/1e6) from log10 N(2) = 6 + z
    for z, d in ((1.8, 5.0), (1.9, 10.0), (1.7, 10.0 / 3.0)):
        assert abs(d * (1.0 - (1.0 - 1.0 / d) ** 2) - z) < 1e-12
    assert abs(10.0 ** (6 + 10.0 / 3.0) / 1e9 - 2.15) < 0.005
    assert abs(20.0 * math.log(1.25) - 4.46) < 5e-3

    # Table of the numerical experiment: between-seed Monte Carlo SE and ratio
    path = pathlib.Path(__file__).resolve().parent / "sim_ch01_results.json"
    P = json.loads(path.read_text(encoding="utf-8"))["per_seed"]

    def se(v: list[float]) -> float:
        return float(np.std(v, ddof=1) / math.sqrt(len(v)))

    for key, quoted, tol in (
        ("logK_B_mean", 0.0005, 5e-5), ("logK_B_sd", 0.0019, 5e-5), ("logK_B_iqr", 0.0006, 5e-5),
        ("logK_A_iqr", 0.064, 5e-4), ("iqr_ratio", 1.1, 0.05), ("iqr_pred_A_g", 0.055, 5e-4),
    ):
        assert abs(se([r[key] for r in P]) - quoted) <= tol, (key, se([r[key] for r in P]))
    assert abs(se([r["med_ae_A"]["exponential"] for r in P]) - 0.028) <= 5e-4
    ratios = [r["iqr_pred_A_g"] / r["iqr_pred_B_g"] for r in P]
    assert 15.5 < min(ratios) and max(ratios) < 19.5
    # pooled SE over the 600 replicates (sd / sqrt(600)), distinct from the between-seed SE
    pooled = json.loads(path.read_text(encoding="utf-8"))["pooled"]
    se_pooled = pooled["logK_B_sd"] / math.sqrt(600)
    assert abs(pooled["logK_B_sd"] - 0.0488) < 5e-5 and abs(se_pooled - 0.0020) < 5e-5
    assert abs(abs(pooled["logK_B_mean"] - math.log(1000)) / se_pooled - 0.54) < 5e-3


def main() -> None:
    check_explicit_solutions_vs_ode()
    check_inflection_points()
    check_theta_limit_and_gronwall()
    check_gompertz_equiv_and_doubling_time()
    check_spherical_shell()
    check_extrapolation_and_overlay()
    check_sensitivity_and_fisher()
    check_exercises()
    check_quoted_numbers()
    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
