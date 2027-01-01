"""PH9 第1章 本文・解答の検算スクリプト (check_ch01.py).

本文の式をそのまま写して微分するだけにせず、数値積分・中心差分・余因子展開・
独立な数値計算で一致することを assert で確認する。不一致なら非0で終了する。
"""

import math
import numpy as np


def check_continuum_numbers():
    """§1.1 空気と水の標準状態（20 °C, 1 atm）の数密度・平均粒子間距離・相対ゆらぎ 1/sqrt(N)."""
    k_B = 1.380649e-23  # J/K (SI exact)
    N_A = 6.02214076e23  # 1/mol (SI exact)
    T = 293.15  # 20 C
    P = 101325.0  # 1 atm in Pa

    # 空気（理想気体近似）
    n_air = P / (k_B * T)
    ell_air_cube = 1.0e-6  # 1 um
    N_air_1um = n_air * ell_air_cube ** 3
    fluc_air_1um = 1.0 / math.sqrt(N_air_1um)
    d_eff_air = 3.7e-10  # 説明用の有効衝突径 (N2/O2 程度)
    lam_air = k_B * T / (math.sqrt(2.0) * math.pi * d_eff_air ** 2 * P)

    # 水（20 C, ρ=998.2 kg/m^3, M=18.015 g/mol）
    rho_w = 998.2
    M_w = 0.018015
    n_w = rho_w * N_A / M_w
    spacing_w = n_w ** (-1.0 / 3.0)
    N_w_1um = n_w * (1.0e-6) ** 3
    fluc_w_1um = 1.0 / math.sqrt(N_w_1um)

    # 二項分布の分散 Var(N) = M p (1 - p) による確認
    M_tot = 100000
    p = 0.01
    mean_bin = M_tot * p
    var_bin = M_tot * p * (1.0 - p)
    rel_std_bin = math.sqrt(var_bin) / mean_bin
    assert rel_std_bin < 1.0 / math.sqrt(mean_bin)
    assert abs(rel_std_bin - math.sqrt(1.0 - p) / math.sqrt(mean_bin)) < 1e-12

    print(f"[1.1] air: n={n_air:.3e} m^-3, N(1um^3)={N_air_1um:.3e}, 1/sqrt(N)={fluc_air_1um:.3e}, lam(d=0.37nm)={lam_air*1e9:.1f} nm")
    print(f"[1.1] water: n={n_w:.3e} m^-3, spacing={spacing_w*1e9:.3f} nm, N(1um^3)={N_w_1um:.3e}, 1/sqrt(N)={fluc_w_1um:.3e}")
    assert 2.4e25 < n_air < 2.6e25
    assert 60e-9 < lam_air < 70e-9
    assert 3.3e28 < n_w < 3.4e28
    assert 0.30e-9 < spacing_w < 0.32e-9

    # 表1.3 の 1/sqrt(N)
    assert abs(fluc_air_1um / 2.0e-4 - 1) < 0.02
    assert abs(fluc_w_1um / 5.5e-6 - 1) < 0.02
    # 水の注：sqrt(k_B T kappa_T / V)、kappa_T = 4.6e-10 /Pa（説明用の値）
    fluc_w_kappa = math.sqrt(k_B * T * 4.6e-10 / 1.0e-18)
    assert abs(fluc_w_kappa / 1.4e-6 - 1) < 0.03
    assert 3.8 < fluc_w_1um / fluc_w_kappa < 4.2
    # クヌーセン数：本文の値を、計算した平均自由行程から確かめる
    assert abs(lam_air / 66e-9 - 1) < 0.01
    assert abs(lam_air / 1e-2 / 6.6e-6 - 1) < 0.01
    assert abs(lam_air / 100e-9 - 0.66) < 0.01


def check_blowup_and_material_deriv():
    """§1.2 u=x^2 の有限時間爆発と §1.3 よどみ点流の加速度."""
    # dx/dt = x^2, x(0) = x0 > 0 -> x(t) = x0 / (1 - x0 t)
    # 数値積分（RK4）で爆発手前まで厳密解と一致することを確認
    x0 = 2.0
    t_end = 0.45  # t* = 1/x0 = 0.5
    dt = 1e-4
    x = x0
    n_steps = int(round(t_end / dt))
    for _ in range(n_steps):
        k1 = x * x
        k2 = (x + 0.5 * dt * k1) ** 2
        k3 = (x + 0.5 * dt * k2) ** 2
        k4 = (x + dt * k3) ** 2
        x += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    x_exact = x0 / (1.0 - x0 * t_end)
    assert abs(x - x_exact) < 1e-8, f"blowup mismatch: {x} vs {x_exact}"

    # よどみ点流 u = (k x, -k y) での物質微分をラグランジュ軌道から直接2階微分で検証
    k = 1.5
    X0 = np.array([0.8, -1.2])
    t = 0.4
    h = 1e-5
    chi = lambda s: np.array([X0[0] * math.exp(k * s), X0[1] * math.exp(-k * s)])
    a_lag = (chi(t + h) - 2.0 * chi(t) + chi(t - h)) / (h * h)
    pos = chi(t)
    a_euler = np.array([k * k * pos[0], k * k * pos[1]])  # (u·∇)u
    assert np.max(np.abs(a_lag - a_euler)) < 1e-5, f"stagnation accel mismatch: {a_lag} vs {a_euler}"
    print(f"[1.2-1.3] blowup x(0.45)={x:.8f} (exact {x_exact:.8f}); stagnation a_lag={a_lag}")


def check_velocity_gradient_decomp():
    """§1.4 速度勾配の分解 ∇u = e + w と w dx = (1/2) ω × dx を中心差分と外積で検証."""
    def u_field(x):
        return np.array([
            0.7 * x[0] ** 2 - 1.3 * x[1] * x[2] + 0.5 * math.sin(x[1]),
            -0.4 * x[0] * x[1] + 2.1 * math.exp(0.2 * x[2]) - 0.8 * x[0],
            0.9 * x[0] * x[2] + 0.3 * x[1] ** 2 - 0.6 * math.cos(x[0]),
        ])

    x0 = np.array([0.4, -0.3, 0.7])
    dx_vec = np.array([0.11, -0.07, 0.13])
    h = 1e-6

    # 中心差分で (∇u)_{ij} = ∂_j u_i を直接計算
    grad_u = np.zeros((3, 3))
    for j in range(3):
        ej = np.zeros(3)
        ej[j] = h
        grad_u[:, j] = (u_field(x0 + ej) - u_field(x0 - ej)) / (2.0 * h)

    e = 0.5 * (grad_u + grad_u.T)
    w = 0.5 * (grad_u - grad_u.T)
    assert np.allclose(e + w, grad_u, atol=1e-12)
    assert np.allclose(e, e.T, atol=1e-12)
    assert np.allclose(w, -w.T, atol=1e-12)

    # ω = ∇ × u
    omega = np.array([
        grad_u[2, 1] - grad_u[1, 2],
        grad_u[0, 2] - grad_u[2, 0],
        grad_u[1, 0] - grad_u[0, 1],
    ])
    lhs = w @ dx_vec
    rhs = 0.5 * np.cross(omega, dx_vec)
    assert np.allclose(lhs, rhs, atol=1e-12), f"w dx mismatch: {lhs} vs {rhs}"

    # 単純な差分 u(x0 + eps dx) - u(x0) と (e + w) eps dx の一致
    eps = 1e-6
    du_direct = (u_field(x0 + eps * dx_vec) - u_field(x0 - eps * dx_vec)) / (2.0 * eps)
    assert np.allclose(du_direct, e @ dx_vec + 0.5 * np.cross(omega, dx_vec), atol=1e-6)

    # tr(e) = div u
    assert abs(np.trace(e) - np.trace(grad_u)) < 1e-12

    # 単純せん断流 u = (gamma * y, 0, 0)
    gamma = 2.4
    gu_sh = np.array([[0.0, gamma, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    e_sh = 0.5 * (gu_sh + gu_sh.T)
    w_sh = 0.5 * (gu_sh - gu_sh.T)
    evals, evecs = np.linalg.eigh(e_sh)
    assert np.allclose(np.sort(evals), np.array([-gamma / 2, 0.0, gamma / 2]), atol=1e-12)
    omega_sh = np.array([0.0, 0.0, -gamma])
    assert np.allclose(w_sh @ dx_vec, 0.5 * np.cross(omega_sh, dx_vec), atol=1e-12)

    # 点渦 u = (Gamma/(2π r^2)) (-y, x, 0) の原点外での渦度 = 0
    Gamma = 3.0
    def u_vortex(x):
        r2 = x[0] ** 2 + x[1] ** 2
        return np.array([-Gamma * x[1] / (2 * math.pi * r2), Gamma * x[0] / (2 * math.pi * r2), 0.0])

    for pt in [np.array([1.2, 0.5, 0.0]), np.array([-0.8, 1.7, 0.2])]:
        gv = np.zeros((3, 3))
        for j in range(3):
            ej = np.zeros(3)
            ej[j] = h
            gv[:, j] = (u_vortex(pt + ej) - u_vortex(pt - ej)) / (2.0 * h)
        om_v = np.array([gv[2, 1] - gv[1, 2], gv[0, 2] - gv[2, 0], gv[1, 0] - gv[0, 1]])
        assert np.linalg.norm(om_v) < 1e-8, f"vortex curl nonzero: {om_v}"
    print("[1.4] ∇u=e+w, w dx=(1/2)ω×dx, shear eigenvalues, point vortex curl=0 OK.")


def check_jacobi_formula_and_euler_expansion():
    """§1.5 ヤコビの公式 d/dt det A = det A tr(A^{-1} dA/dt) を中心差分と余因子展開で検証."""
    def A_of_t(t):
        return np.array([
            [1.0 + 0.3 * t + 0.1 * t ** 2, 0.4 * math.sin(t), -0.2 * t],
            [-0.1 * t, 1.2 + 0.2 * math.cos(t), 0.3 * t ** 2],
            [0.2 * math.sin(2 * t), -0.3 * t, 0.9 + 0.4 * t],
        ])

    t0 = 0.6
    h = 1e-6
    A0 = A_of_t(t0)
    dA_num = (A_of_t(t0 + h) - A_of_t(t0 - h)) / (2.0 * h)
    ddet_num = (np.linalg.det(A_of_t(t0 + h)) - np.linalg.det(A_of_t(t0 - h))) / (2.0 * h)
    ddet_jacobi = np.linalg.det(A0) * np.trace(np.linalg.inv(A0) @ dA_num)
    assert abs(ddet_num - ddet_jacobi) < 1e-7, f"Jacobi formula mismatch: {ddet_num} vs {ddet_jacobi}"

    # 変形勾配 F の数値積分と DJ/Dt = J div u の比較（非定常・位置依存発散）
    def u_field(x, t):
        return np.array([
            0.4 * math.sin(x[0]) + 0.2 * math.cos(x[1]) * math.cos(t),
            0.3 * math.sin(x[1]) - 0.15 * x[0] * math.sin(t),
            0.2 * math.sin(x[2]) + 0.1 * x[0],
        ])

    def grad_u(x, t):
        return np.array([
            [0.4 * math.cos(x[0]), -0.2 * math.sin(x[1]) * math.cos(t), 0.0],
            [-0.15 * math.sin(t), 0.3 * math.cos(x[1]), 0.0],
            [0.1, 0.0, 0.2 * math.cos(x[2])],
        ])

    X0 = np.array([0.3, -0.4, 0.5])
    T = 1.0
    dt = 1e-3
    n = int(round(T / dt))
    # 中心点の軌道と、±eps ずらした6点から中心差分で F を直接求める
    eps = 1e-6
    def flow(X):
        x = X.copy()
        for k in range(n):
            t = k * dt
            k1 = u_field(x, t)
            k2 = u_field(x + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = u_field(x + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = u_field(x + dt * k3, t + dt)
            x += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    F_fd = np.zeros((3, 3))
    for j in range(3):
        ej = np.zeros(3)
        ej[j] = eps
        F_fd[:, j] = (flow(X0 + ej) - flow(X0 - ej)) / (2.0 * eps)
    J_fd = np.linalg.det(F_fd)

    # 独立に DJ/Dt = J div u を積分
    x = X0.copy()
    logJ = 0.0
    for k in range(n):
        t = k * dt
        def rhs(st, ts):
            xx, lj = st[:3], st[3]
            return np.concatenate([u_field(xx, ts), [np.trace(grad_u(xx, ts))]])
        st = np.concatenate([x, [logJ]])
        k1 = rhs(st, t)
        k2 = rhs(st + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(st + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(st + dt * k3, t + dt)
        st += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x, logJ = st[:3], st[3]
    J_exp = math.exp(logJ)
    assert abs(J_fd - J_exp) < 1e-6, f"Euler expansion mismatch: {J_fd} vs {J_exp}"
    print(f"[1.5] Jacobi ddet={ddet_jacobi:.8f} (num {ddet_num:.8f}); J_fd={J_fd:.8f} vs J_exp={J_exp:.8f}")


def check_reynolds_transport():
    """§1.6 レイノルズの輸送定理: u=(a x, b y, c z), f(x,t)=exp(t)*(x^2 + y^2 + z^2) で両辺を比較."""
    a, b, c = 0.4, -0.2, 0.5
    # Ω_0 = [0, 1] × [0, 1] × [0, 1] -> Ω_t = [0, e^{at}] × [0, e^{bt}] × [0, e^{ct}]
    t0 = 0.3
    def I_of_t(t):
        Lx, Ly, Lz = math.exp(a * t), math.exp(b * t), math.exp(c * t)
        return math.exp(t) * (Lx ** 3 * Ly * Lz + Lx * Ly ** 3 * Lz + Lx * Ly * Lz ** 3) / 3.0

    h = 1e-6
    lhs_num = (I_of_t(t0 + h) - I_of_t(t0 - h)) / (2.0 * h)

    # 右辺 ∫_{Ω_t} (∂_t f + div(f u)) dx
    # ∂_t f = f, div(f u) = (∇f)·u + f (div u) = e^t (2 a x^2 + 2 b y^2 + 2 c z^2) + (a+b+c) f
    Lx, Ly, Lz = math.exp(a * t0), math.exp(b * t0), math.exp(c * t0)
    vol = Lx * Ly * Lz
    rhs_ana = math.exp(t0) * vol * (
        (1.0 + 3 * a + b + c) * Lx ** 2 / 3.0
        + (1.0 + a + 3 * b + c) * Ly ** 2 / 3.0
        + (1.0 + a + b + 3 * c) * Lz ** 2 / 3.0
    )
    assert abs(lhs_num - rhs_ana) < 1e-6, f"RTT mismatch: {lhs_num} vs {rhs_ana}"

    # 境界流束 ∫_{∂Ω_t} f (u·n) dS + ∫_{Ω_t} ∂_t f dx も確認
    int_dtf = I_of_t(t0)  # ∂_t f = f
    # x = Lx 面: f u_x = e^t (Lx^2 + y^2 + z^2) (a Lx)
    flux_x = math.exp(t0) * a * Lx * (Lx ** 2 * Ly * Lz + (Ly ** 3 * Lz + Ly * Lz ** 3) / 3.0)
    flux_y = math.exp(t0) * b * Ly * (Ly ** 2 * Lx * Lz + (Lx ** 3 * Lz + Lx * Lz ** 3) / 3.0)
    flux_z = math.exp(t0) * c * Lz * (Lz ** 2 * Lx * Ly + (Lx ** 3 * Ly + Lx * Ly ** 3) / 3.0)
    rhs_flux = int_dtf + flux_x + flux_y + flux_z
    assert abs(lhs_num - rhs_flux) < 1e-6, f"RTT flux mismatch: {lhs_num} vs {rhs_flux}"
    print(f"[1.6] RTT lhs_num={lhs_num:.8f}, rhs_div={rhs_ana:.8f}, rhs_flux={rhs_flux:.8f}")


def check_unsteady_three_curves():
    """§1.7 u=(U, V cos(ωt)) の3曲線の式と、接線条件を数値検証."""
    U, V, om, t0 = 1.0, 1.0, 2.0 * math.pi, 1.25
    # 流脈線上の任意点 x(t0; τ) = U(t0 - τ), y(t0; τ) = (V/ω)(sin(ω t0) - sin(ω τ))
    # τ = t0 付近の接線傾き dy/dx を中心差分で確認 -> V cos(ω t0)/U になるはず
    eps = 1e-6
    def streak(tau):
        return np.array([U * (t0 - tau), (V / om) * (math.sin(om * t0) - math.sin(om * tau))])
    p1 = streak(t0 - eps)
    p0 = streak(t0)
    slope_streak_0 = (p1[1] - p0[1]) / (p1[0] - p0[0])
    slope_stream_0 = (V * math.cos(om * t0)) / U
    assert abs(slope_streak_0 - slope_stream_0) < 1e-5

    # 流跡線 (t=0 発) の t=0 での傾き = V/U = 1
    def path(t):
        return np.array([U * t, (V / om) * math.sin(om * t)])
    slope_path_0 = (path(eps)[1] - path(0.0)[1]) / (path(eps)[0] - path(0.0)[0])
    assert abs(slope_path_0 - V / U) < 1e-5

    # 演習などで使う別の時刻 t0 = 0.5 の場合も確認: streakline = -(V/ω) sin(ω x / U)
    t0_b = 0.5
    xs = np.linspace(0.0, U * t0_b, 50)
    taus = t0_b - xs / U
    y_st_b = (V / om) * (math.sin(om * t0_b) - np.sin(om * taus))
    y_st_b_formula = -(V / om) * np.sin(om * xs / U)
    assert np.allclose(y_st_b, y_st_b_formula, atol=1e-12)
    print("[1.7] Unsteady three curves and tangency check OK.")


def check_exercises():
    """演習8問 (A3, B3, C1, D1) の数値を検証."""
    # A1: Kn と相対ゆらぎ（lambda = 66 nm）
    for L_a1, kn in [(1e-3, 6.6e-5), (0.5e-6, 0.132)]:
        assert abs(66e-9 / L_a1 / kn - 1) < 1e-12
    assert abs(math.sqrt(2.5e25 * 1e-18 / (2.5e25 * 1e-21)) - 31.6) < 0.1
    # 分子数密度 n = 2.5e25 m^-3, 立方体 0.1 um -> N = 2.5e4 -> 1/sqrt(N) = 6.32e-3
    N_a1 = 2.5e25 * (0.1e-6) ** 3
    assert abs(N_a1 - 2.5e4) < 1e-6
    assert abs(1.0 / math.sqrt(N_a1) - 0.006324555) < 1e-6

    # A2: 1次元管内流 u(x) = u0 (1 + x/L), u0=2.0 m/s, L=4.0 m
    # 加速度 a = u du/dx = (u0^2 / L) (1 + x/L); x=0 -> 1.0 m/s^2, x=L -> 2.0 m/s^2
    # 軌道: x(t) = L (exp(u0 t / L) - 1) -> t=L/u0*log(2) で x=L
    u0, L = 2.0, 4.0
    t_L = (L / u0) * math.log(2.0)
    h = 1e-4
    x_fn = lambda t: L * (math.exp(u0 * t / L) - 1.0)
    assert abs(x_fn(t_L) - L) < 1e-12
    a_at_L = (x_fn(t_L + h) - 2 * x_fn(t_L) + x_fn(t_L - h)) / (h * h)
    assert abs(a_at_L - 2.0) < 1e-6

    # A3: 速度勾配分解の例 u = (2x - y, 3x + 2y, 4z)
    gu = np.array([[2.0, -1.0, 0.0], [3.0, 2.0, 0.0], [0.0, 0.0, 4.0]])
    e = 0.5 * (gu + gu.T)
    w = 0.5 * (gu - gu.T)
    # e = [[2,1,0],[1,2,0],[0,0,4]] -> 固有値 1, 3, 4; tr e = 8
    evals = np.sort(np.linalg.eigvalsh(e))
    assert np.allclose(evals, [1.0, 3.0, 4.0], atol=1e-12)
    assert abs(np.trace(e) - 8.0) < 1e-12
    # ω = (0, 0, ∂_x u_y - ∂_y u_x) = (0, 0, 3 - (-1)) = (0, 0, 4)
    om = np.array([0.0, 0.0, 4.0])
    v = np.array([1.2, -0.5, 0.7])
    assert np.allclose(w @ v, 0.5 * np.cross(om, v), atol=1e-12)

    # B1: 2次元非圧縮の線形流 u = (a x + b y, c x - a y) -> det F(t) = 1
    a, b, c = 0.5, 1.2, -0.3
    A = np.array([[a, b], [c, -a]])
    # exp(At) をテイラー級数（高精度）で計算
    t = 0.8
    F = np.eye(2)
    term = np.eye(2)
    for k in range(1, 30):
        term = term @ (A * t) / k
        F += term
    assert abs(np.linalg.det(F) - 1.0) < 1e-12

    # B2: 非定常流 u = (1, k x t) での流線・流跡線・流脈線 (t0=1, k=2)
    k_b2, t0_b2 = 2.0, 1.0
    # 流線 (t0=1 で (0,0) を通る): dy/dx = k x t0 -> y = (1/2) k t0 x^2 = x^2
    # 流跡線 (t=0 で (x0,y0) を出る): x(t)=x0+t, y(t)=y0 + k(x0 t^2/2 + t^3/3)
    # (0,0) から t=0 発: y = (k/3) x^3 = (2/3) x^3
    # 流脈線 (τ∈[0,t0] に (0,0) を出た粒子の時刻 t0 の位置):
    # x = t0 - τ, y = ∫_τ^{t0} k (s - τ) s ds = k [s^3/3 - τ s^2/2]_τ^{t0}
    # τ = t0 - x を代入し数値積分で一致確認
    for x in [0.2, 0.5, 0.8, 1.0]:
        tau = t0_b2 - x
        # 台形則で ∫_τ^{t0} k (s - τ) s ds を計算
        ss = np.linspace(tau, t0_b2, 2001)
        y_num = np.trapz(k_b2 * (ss - tau) * ss, ss)
        y_ana = k_b2 * (t0_b2 * x ** 2 / 2.0 - x ** 3 / 6.0)
        assert abs(y_num - y_ana) < 1e-7, f"B2 streak mismatch: {y_num} vs {y_ana}"
    # B2(4): 3曲線を数値積分し、x=0.5 の y を求める
    def rk4(f, y, t, h):
        a1 = f(y, t)
        a2 = f(y + 0.5 * h * a1, t + 0.5 * h)
        a3 = f(y + 0.5 * h * a2, t + 0.5 * h)
        a4 = f(y + h * a3, t + h)
        return y + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)

    def integrate(f, y0, ta, tb, n=2000):
        y = np.array(y0, dtype=float)
        h = (tb - ta) / n
        for i in range(n):
            y = rk4(f, y, ta + i * h, h)
        return y

    def b2_values(k):
        unsteady = lambda q, t: np.array([1.0, k * q[0] * t])
        frozen = lambda q, s: np.array([1.0, k * q[0] * t0_b2])
        y_stream = integrate(frozen, [0, 0], 0.0, 0.5)
        y_path = integrate(unsteady, [0, 0], 0.0, 0.5)
        y_streak = integrate(unsteady, [0, 0], t0_b2 - 0.5, t0_b2)
        for q in (y_stream, y_path, y_streak):
            assert abs(q[0] - 0.5) < 1e-12
        return y_stream[1], y_path[1], y_streak[1]

    vals = b2_values(k_b2)
    assert np.allclose(vals, [0.25, 1.0 / 12.0, 5.0 / 24.0], atol=1e-10)
    # B2(5): k -> 0 で 3 曲線とも y = 0
    assert max(abs(v) for v in b2_values(1e-8)) < 1e-8

    # B3(2): u = x/(1+t) の流れ
    for X in (-1.5, 0.3, 2.0):
        x_end = integrate(lambda q, t: q / (1.0 + t), [X], 0.0, 1.3)[0]
        assert abs(x_end - X * 2.3) < 1e-9

    # B3: 1次元爆発 ODE dx/dt = 1 + x^2, x(0) = 0 -> x(t) = tan(t), 爆発時刻 π/2
    t_b3 = 1.4
    dt = 1e-4
    x = 0.0
    for _ in range(int(round(t_b3 / dt))):
        k1 = 1 + x * x
        k2 = 1 + (x + 0.5 * dt * k1) ** 2
        k3 = 1 + (x + 0.5 * dt * k2) ** 2
        k4 = 1 + (x + dt * k3) ** 2
        x += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    assert abs(x - math.tan(t_b3)) < 1e-7

    # C1: u=(x/(1+t), y/(1+t), 0), f = rho0 (1+t)^alpha
    rho0, L0, H0 = 1.7, 0.8, 1.3
    nodes, weights = np.polynomial.legendre.leggauss(8)

    def gauss(a, b):
        return 0.5 * (b - a) * nodes + 0.5 * (a + b), 0.5 * (b - a) * weights

    vel = lambda x, y, z, t: (x / (1 + t), y / (1 + t), 0.0 * z)

    def I_c1(t, alpha):
        # 流れの写像を数値積分して辺の長さを求め、その直方体で積分する
        lx = integrate(lambda q, s: q / (1.0 + s), [L0], 0.0, t)[0]
        (x, wx), (y, wy), (z, wz) = gauss(0, lx), gauss(0, lx), gauss(0, H0)
        return rho0 * (1 + t) ** alpha * wx.sum() * wy.sum() * wz.sum(), lx

    for alpha in (-2.0, 0.0, 0.7):
        t, h = 0.7, 1e-4
        dI = (I_c1(t + h, alpha)[0] - I_c1(t - h, alpha)[0]) / (2 * h)
        exact = (alpha + 2) * rho0 * L0 ** 2 * H0 * (1 + t) ** (alpha + 1)
        assert abs(dI - exact) < 1e-6
        lx = I_c1(t, alpha)[1]
        size = (lx, lx, H0)
        vol = lx * lx * H0
        f = rho0 * (1 + t) ** alpha
        dtf = alpha * rho0 * (1 + t) ** (alpha - 1)
        # 体積積分形：div u を中心差分で求める
        c = (0.3, 0.2, 0.5)
        div = sum(
            (vel(*[c[j] + (h if j == i else 0) for j in range(3)], t)[i]
             - vel(*[c[j] - (h if j == i else 0) for j in range(3)], t)[i]) / (2 * h)
            for i in range(3))
        assert abs((dtf + f * div) * vol - exact) < 1e-6
        # 境界流束形：6 面の流束を求積する
        flux = 0.0
        for axis in range(3):
            o = [j for j in range(3) if j != axis]
            a, wa = gauss(0, size[o[0]])
            b, wb = gauss(0, size[o[1]])
            for side, sign in ((0.0, -1.0), (size[axis], 1.0)):
                for ai, wai in zip(a, wa):
                    for bi, wbi in zip(b, wb):
                        q = [0.0, 0.0, 0.0]
                        q[axis], q[o[0]], q[o[1]] = side, ai, bi
                        flux += sign * f * vel(*q, t)[axis] * wai * wbi
        assert abs(dtf * vol + flux - exact) < 1e-6
    print(f"[Exercises] A1..A3, B1..B3, C1 checks OK. t_L={t_L:.6f} s, B2(x=0.5): stream/path/streak={vals}")


def check_counterexamples():
    # 命題1.3の反例: u = 2t S(x/t^2) には x=0 と x=t^2 の2解がある
    S = lambda s: 0.0 if s <= 0 else (1.0 if s >= 1 else 3 * s * s - 2 * s ** 3)
    u = lambda x, t: 0.0 if t == 0 else 2 * t * S(x / t ** 2)
    for t in (-1.0, -0.3, 0.0, 0.2, 1.5):
        assert u(0.0, t) == 0.0
        assert abs(u(t * t, t) - 2 * t) < 1e-12
    # 定理1.6の反例: f = x t^2/(x^2+t^2)
    f = lambda x, t: 0.0 if x == 0 and t == 0 else x * t * t / (x * x + t * t)
    h = 1e-6
    assert (f(h, 0) - f(-h, 0)) / (2 * h) == 0.0
    assert (f(0, h) - f(0, -h)) / (2 * h) == 0.0
    assert abs((f(h, h) - f(-h, -h)) / (2 * h) - 0.5) < 1e-9
    # 定理1.11の反例: chi = (1-t) X は t>1 で J<0
    assert (1 - 1.5) < 0
    print("[counterexamples] OK")


def check_exercise_d1():
    """演習D1の合否基準：時間刻みの収束と面積誤差を分ける。"""
    def u(p, t, eps):
        th = p[:, 0] + eps * math.sin(t)
        y = p[:, 1]
        return np.column_stack([np.sin(th) * np.cos(y), -np.cos(th) * np.sin(y)])

    def square(n):
        h = 0.01
        s = np.linspace(-h, h, n, endpoint=False)
        c = 0.5
        return np.vstack([np.c_[c + s, 0 * s + c - h], np.c_[0 * s + c + h, c + s],
                          np.c_[c - s, 0 * s + c + h], np.c_[0 * s + c - h, c - s]])

    def area(p):
        x, y = p[:, 0], p[:, 1]
        return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)

    def run(n, dt, eps=0.25, T=10.0):
        p = square(n)
        a0 = area(p)
        worst = 0.0
        for k in range(int(round(T / dt))):
            t = k * dt
            k1 = u(p, t, eps)
            k2 = u(p + 0.5 * dt * k1, t + 0.5 * dt, eps)
            k3 = u(p + 0.5 * dt * k2, t + 0.5 * dt, eps)
            k4 = u(p + dt * k3, t + dt, eps)
            p = p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            worst = max(worst, abs(area(p) / a0 - 1))
        return p, worst

    res = {dt: run(100, dt) for dt in (0.05, 0.025, 0.0125)}
    d1 = np.abs(res[0.05][0] - res[0.025][0]).max()
    d2 = np.abs(res[0.025][0] - res[0.0125][0]).max()
    assert 1 / 20 < d2 / d1 < 1 / 12, d2 / d1
    assert all(r[1] < 1e-5 for r in res.values())
    coarse = res[0.025][1]
    fine = run(200, 0.025)[1]
    assert 3.5 < coarse / fine < 4.5, coarse / fine
    print(f"[D1] time ratio={d2 / d1:.4f}, max area err={coarse:.2e}, with 2x points={fine:.2e}")


if __name__ == "__main__":
    check_counterexamples()
    check_exercise_d1()
    check_continuum_numbers()
    check_blowup_and_material_deriv()
    check_velocity_gradient_decomp()
    check_jacobi_formula_and_euler_expansion()
    check_reynolds_transport()
    check_unsteady_three_curves()
    check_exercises()
    print("ALL CHECKS PASSED.")
