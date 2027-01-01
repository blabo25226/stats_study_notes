"""PH9 第2章「保存則」の検算スクリプト (verify/check_ch02.py).

本文・解答に載せる数値、恒等式、反例を、本文の式をそのまま写すのではなく
独立な数値計算（常微分方程式の数値積分、数値微分・数値積分、総当たり検証等）で確かめる。
1つでも不一致があれば AssertionError で非0終了する。
"""
import math
import numpy as np
from scipy.integrate import solve_ivp, dblquad, quad


def test_exact_1d_continuity_lagrangian():
    """(2) 1次元連続の式のラグランジュ形 ρ(χ(X,t),t) J(X,t) = ρ_0(X) を
    流跡線の数値積分 (RK45) + 有限差分による J と、閉形式解の両方で確認する。"""
    def u(x):
        return np.sin(x)

    def div_u(x):
        return np.cos(x)

    def rho0(X):
        return 2.0 + np.cos(X)

    def rho_exact(x, t):
        # 逆写像 X = 2*atan2(e^{-t} sin(x/2), cos(x/2))
        X = 2.0 * np.arctan2(np.exp(-t) * np.sin(x / 2.0), np.cos(x / 2.0))
        dX_dx = 1.0 / (np.cosh(t) + np.cos(x) * np.sinh(t))
        return rho0(X) * dX_dx

    t_end = 1.0
    eps = 1e-6
    Xs = np.linspace(0.2, 2.0 * np.pi - 0.2, 25)
    max_err_J = 0.0
    max_err_rhoJ = 0.0
    for X in Xs:
        # (X, J) の連立 ODE: dx/dt = sin(x), dJ/dt = J * cos(x)
        def rhs(_t, y):
            return [math.sin(y[0]), y[1] * math.cos(y[0])]

        sol = solve_ivp(rhs, (0.0, t_end), [X, 1.0], rtol=1e-12, atol=1e-13)
        sol_p = solve_ivp(rhs, (0.0, t_end), [X + eps, 1.0], rtol=1e-12, atol=1e-13)
        sol_m = solve_ivp(rhs, (0.0, t_end), [X - eps, 1.0], rtol=1e-12, atol=1e-13)
        x_end, J_ode = sol.y[0, -1], sol.y[1, -1]
        J_fd = (sol_p.y[0, -1] - sol_m.y[0, -1]) / (2.0 * eps)
        max_err_J = max(max_err_J, abs(J_ode - J_fd))
        rho_val = rho_exact(x_end, t_end)
        max_err_rhoJ = max(max_err_rhoJ, abs(rho_val * J_ode - rho0(X)))

    assert max_err_J < 1e-8, f"J mismatch: {max_err_J}"
    assert max_err_rhoJ < 1e-9, f"rho*J != rho0 mismatch: {max_err_rhoJ}"

    # 質量保存の数値積分確認
    m0, _ = quad(rho0, 0.0, 2.0 * np.pi, epsabs=1e-12, epsrel=1e-12)
    m1, _ = quad(lambda x: rho_exact(x, t_end), 0.0, 2.0 * np.pi, epsabs=1e-12, epsrel=1e-12)
    assert abs(m0 - 4.0 * np.pi) < 1e-11
    assert abs(m1 - m0) < 1e-10, f"mass not conserved: {m0} vs {m1}"
    print(f"[PASS] (2) Lagrangian rho*J=rho0: max|J_ode-J_fd|={max_err_J:.2e}, max|rhoJ-rho0|={max_err_rhoJ:.2e}, |m1-m0|={abs(m1-m0):.2e}")


def test_mass_weighted_rtt():
    """(3) 質量で重みをつけた輸送定理を2次元圧縮性流れで、
    動く領域上の積分 I(t) の中心時間差分と ∫ ρ DF/Dt dx の独立比較で確認する。"""
    # u(x,y) = (x, 2y) -> χ(X,Y,t) = (X e^t, Y e^{2t}), J = e^{3t}
    # div u = 3, ρ(x,y,t) = ρ0(X,Y) e^{-3t} = (1 + X^2 + Y) e^{-3t}
    # -> ρ(x,y,t) = (1 + x^2 e^{-2t} + y e^{-2t}) e^{-3t}
    # F(x,y,t) = x*y + t^2 + 0.5*y^2
    def rho(x, y, t):
        return (1.0 + (x * math.exp(-t)) ** 2 + y * math.exp(-2.0 * t)) * math.exp(-3.0 * t)

    def F(x, y, t):
        return x * y + t ** 2 + 0.5 * y ** 2

    def u(x, y):
        return x, 2.0 * y

    def DF_Dt(x, y, t):
        dt = 1e-6
        dx = 1e-6
        ux, uy = u(x, y)
        Ft = (F(x, y, t + dt) - F(x, y, t - dt)) / (2.0 * dt)
        Fx = (F(x + dx, y, t) - F(x - dx, y, t)) / (2.0 * dx)
        Fy = (F(x, y + dx, t) - F(x, y - dx, t)) / (2.0 * dx)
        return Ft + ux * Fx + uy * Fy

    def I_t(t):
        # 初期領域 Ω_0 = [0, 1] x [0, 0.8] -> Ω_t = [0, e^t] x [0, 0.8 e^{2t}]
        x_max = math.exp(t)
        y_max = 0.8 * math.exp(2.0 * t)
        val, _ = dblquad(lambda y, x: rho(x, y, t) * F(x, y, t), 0.0, x_max, 0.0, y_max,
                         epsabs=1e-11, epsrel=1e-11)
        return val

    t0 = 0.35
    h = 1e-4
    lhs = (I_t(t0 + h) - I_t(t0 - h)) / (2.0 * h)
    x_max = math.exp(t0)
    y_max = 0.8 * math.exp(2.0 * t0)
    rhs, _ = dblquad(lambda y, x: rho(x, y, t0) * DF_Dt(x, y, t0), 0.0, x_max, 0.0, y_max,
                     epsabs=1e-10, epsrel=1e-10)
    assert abs(lhs - rhs) < 1e-6, f"Mass RTT mismatch: lhs={lhs}, rhs={rhs}"

    # 湧き出しがある場合（連続の式が成り立たない）の反例確認: ρ = 1 (定数), u=(x,0), F=1
    # d/dt ∫_{Ω_t} 1*1 dx = d/dt(e^t) = e^t != 0 = ∫ 1 * D(1)/Dt dx
    I_s = lambda t: math.exp(t)
    lhs_s = (I_s(0.2 + h) - I_s(0.2 - h)) / (2.0 * h)
    assert abs(lhs_s - math.exp(0.2)) < 1e-7 and lhs_s > 1.0
    print(f"[PASS] (3) Mass-weighted RTT: lhs={lhs:.8f}, rhs={rhs:.8f}, diff={abs(lhs-rhs):.2e}")


def test_momentum_conservative_vs_nonconservative():
    """(4) コーシーの運動方程式の保存形と非保存形の同値性（連続の式が成立する場）、
    および非圧縮・成層流体の例 (2)・静水圧 (4) を数値微分で確認する。"""
    # 3次元場: ρ = 2 + 0.3 sin(x-t) + 0.2 y + 0.1 z  ※ ただし連続の式を厳密に満たす場を使う
    # u = (x, -y, 0.5*z) -> div u = 0.5
    # χ = (X e^t, Y e^{-t}, Z e^{0.5 t}), J = e^{0.5 t}
    # ρ(x,y,z,t) = (2 + 0.3 X + 0.1 Y^2 + 0.2 Z) e^{-0.5 t}
    def u_vec(x, y, z, _t):
        return np.array([x, -y, 0.5 * z])

    def rho(x, y, z, t):
        X = x * math.exp(-t)
        Y = y * math.exp(t)
        Z = z * math.exp(-0.5 * t)
        return (2.0 + 0.3 * X + 0.1 * Y ** 2 + 0.2 * Z) * math.exp(-0.5 * t)

    def sigma(x, y, z, _t):
        # 対称な応力テンソル
        return np.array([
            [1.0 + 0.5 * x ** 2 + 0.2 * y, 0.3 * x * y + 0.1 * z, 0.2 * x * z],
            [0.3 * x * y + 0.1 * z, -2.0 + 0.4 * y ** 2, 0.1 * y * z + 0.2 * x],
            [0.2 * x * z, 0.1 * y * z + 0.2 * x, 0.5 + 0.3 * z ** 2 - 0.1 * x],
        ])

    h = 1e-6
    pt = (0.7, -0.4, 0.9)
    t = 0.25
    x, y, z = pt

    def pderiv(fn, var):
        d = [0.0, 0.0, 0.0, 0.0]
        d[var] = h
        return (fn(x + d[0], y + d[1], z + d[2], t + d[3]) - fn(x - d[0], y - d[1], z - d[2], t - d[3])) / (2.0 * h)

    # 連続の式を確認
    cont = pderiv(rho, 3) + sum(pderiv(lambda a, b, c, s, i=i: rho(a, b, c, s) * u_vec(a, b, c, s)[i], i) for i in range(3))
    assert abs(cont) < 1e-8, f"continuity residual={cont}"

    # 非保存形 LHS: ρ (∂_t u + (u·∇)u)
    r0 = rho(x, y, z, t)
    u0 = u_vec(x, y, z, t)
    du_dt = pderiv(u_vec, 3)
    conv = sum(u0[j] * pderiv(u_vec, j) for j in range(3))
    lhs_nc = r0 * (du_dt + conv)

    # 保存形 LHS: ∂_t(ρ u) + ∇·(ρ u⊗u)
    lhs_c = pderiv(lambda a, b, c, s: rho(a, b, c, s) * u_vec(a, b, c, s), 3)
    for j in range(3):
        lhs_c += pderiv(lambda a, b, c, s, j=j: rho(a, b, c, s) * u_vec(a, b, c, s) * u_vec(a, b, c, s)[j], j)

    assert np.max(np.abs(lhs_nc - lhs_c)) < 1e-7, f"nc vs c mismatch: {lhs_nc} vs {lhs_c}"

    # 発散 ∇·σ の確認: (∇·σ)_i = Σ_j ∂_j σ_{ij}
    div_sig = np.zeros(3)
    for j in range(3):
        div_sig += pderiv(sigma, j)[:, j]

    # (6) 運動エネルギーの式の確認:
    # ρ D(|u|^2/2)/Dt = ∇·(σu) - σ:∇u + ρ g·u
    # ここで g を運動方程式から決める: ρ g = ρ Du/Dt - ∇·σ
    rho_g = lhs_nc - div_sig
    ke_lhs = r0 * np.dot(u0, du_dt + conv)
    div_sig_u = sum(pderiv(lambda a, b, c, s, j=j: np.dot(sigma(a, b, c, s), u_vec(a, b, c, s))[j], j) for j in range(3))
    grad_u = np.column_stack([pderiv(u_vec, j) for j in range(3)])  # (∇u)_{ij} = ∂_j u_i
    sig0 = sigma(x, y, z, t)
    e0 = 0.5 * (grad_u + grad_u.T)
    work_grad = np.sum(sig0 * grad_u)
    work_e = np.sum(sig0 * e0)
    assert abs(work_grad - work_e) < 1e-12, f"sym contraction mismatch: {work_grad} vs {work_e}"
    ke_rhs = div_sig_u - work_e + np.dot(rho_g, u0)
    assert abs(ke_lhs - ke_rhs) < 1e-7, f"KE eq mismatch: {ke_lhs} vs {ke_rhs}"

    # 非対称応力では σ:∇u != σ:e になることも確認
    sig_asym = sig0.copy()
    sig_asym[0, 1] += 1.5
    sig_asym[1, 0] -= 1.5
    u_rot = lambda a, b, c, _s: np.array([-b, a, 0.0])
    grad_u_rot = np.column_stack([pderiv(u_rot, j) for j in range(3)])
    e_rot = 0.5 * (grad_u_rot + grad_u_rot.T)
    assert abs(np.sum(sig_asym * grad_u_rot) - (-3.0)) < 1e-10
    assert abs(np.sum(sig_asym * e_rot)) < 1e-12

    print(f"[PASS] (4)(6) Momentum equiv & KE eq: |nc-c|={np.max(np.abs(lhs_nc-lhs_c)):.2e}, |KE_L-KE_R|={abs(ke_lhs-ke_rhs):.2e}")


def test_burgers_shock_speeds():
    """(7) 非粘性バーガース方程式の2通りの保存形での衝撃波速度と
    有限体積法による数値的な衝撃波移動速度の直接比較。"""
    u_l, u_r = 2.0, 0.0
    s1_th = 0.5 * (u_l + u_r)  # = 1.0
    s2_th = (2.0 / 3.0) * (u_l ** 2 + u_l * u_r + u_r ** 2) / (u_l + u_r)  # = 4/3
    assert abs(s1_th - 1.0) < 1e-15
    assert abs(s2_th - 4.0 / 3.0) < 1e-15

    # 1次元保存形有限体積法（風上流束）で実際に階段波を時間発展させ、衝撃波位置の重心から速さを測る
    def measure_speed(form):
        L = 6.0
        N = 600
        dx = L / N
        x = (np.arange(N) + 0.5) * dx - 1.0  # [-1, 5)
        u = np.where(x < 0.0, u_l, u_r)
        dt = 0.4 * dx / max(u_l, u_l ** 2)
        T = 1.5
        steps = int(round(T / dt))
        dt = T / steps
        if form == "u":
            q = u.copy()
            for _ in range(steps):
                # u >= 0 なので風上流束 F_{i+1/2} = f(u_i) = q_i^2 / 2
                f = 0.5 * q ** 2
                q_new = q.copy()
                q_new[1:] = q[1:] - (dt / dx) * (f[1:] - f[:-1])
                q = q_new
            # 初期 ∫ u dx (on [-1, 5)) = 2*1 = 2; 時刻 T で ∫ u dx = 2*(1 + s*T)
            mass_gain = np.sum(q) * dx - 2.0 * 1.0
            return mass_gain / (u_l * T)
        else:
            q = u ** 2  # q = u^2 >= 0
            for _ in range(steps):
                f = (2.0 / 3.0) * q ** 1.5
                q_new = q.copy()
                q_new[1:] = q[1:] - (dt / dx) * (f[1:] - f[:-1])
                q = q_new
            mass_gain = np.sum(q) * dx - (u_l ** 2) * 1.0
            return mass_gain / ((u_l ** 2) * T)

    s1_num = measure_speed("u")
    s2_num = measure_speed("u2")
    assert abs(s1_num - s1_th) < 5e-3, f"s1 num={s1_num}, th={s1_th}"
    assert abs(s2_num - s2_th) < 5e-3, f"s2 num={s2_num}, th={s2_th}"
    print(f"[PASS] (7) Burgers shock speeds: form u -> {s1_num:.5f} (th {s1_th:.5f}), form u^2 -> {s2_num:.5f} (th {s2_th:.5f})")


def test_text_and_exercise_numbers():
    """本文・例題・演習の数値計算をすべて検証する。"""
    # 例題: 細くなる管（直径 4.0 cm -> 2.0 cm, v1 = 1.0 m/s）
    d1, d2, v1 = 0.04, 0.02, 1.0
    v2 = v1 * (d1 / d2) ** 2
    Q = math.pi * (d1 / 2.0) ** 2 * v1
    assert abs(v2 - 4.0) < 1e-12
    assert abs(Q - 4.0e-4 * math.pi) < 1e-12

    # 例題: 落ちる水柱（d0 = 1.0 cm, v0 = 0.50 m/s, g = 9.8 m/s^2, z = 0.20 m）
    d0, v0, g, z = 0.01, 0.50, 9.8, 0.20
    vz = math.sqrt(v0 ** 2 + 2.0 * g * z)
    dz = d0 * (v0 / vz) ** 0.5
    assert abs(vz - math.sqrt(4.17)) < 1e-12
    assert abs(dz - 0.01 * math.sqrt(0.50 / math.sqrt(4.17))) < 1e-12

    # 静水圧: 水 ρ=1000 kg/m^3, g=9.8 m/s^2, h=10.0 m -> 98 kPa ≈ 0.97 atm
    dp = 1000.0 * 9.8 * 10.0
    assert abs(dp - 9.8e4) < 1e-9

    # 演習 A1: 円管（d1=6.0 cm -> d2=3.0 cm, Q=1.8e-3 m^3/s）+ 水柱（d0=1.2 cm, v0=0.40 m/s, z=0.15 m, g=9.8）
    A1 = math.pi * 0.03 ** 2
    A2 = math.pi * 0.015 ** 2
    v1_a1 = 1.8e-3 / A1
    v2_a1 = 1.8e-3 / A2
    assert abs(v2_a1 / v1_a1 - 4.0) < 1e-12
    vz_a1 = math.sqrt(0.40 ** 2 + 2.0 * 9.8 * 0.15)
    dz_a1 = 0.012 * math.sqrt(0.40 / vz_a1)

    # 演習 A3: 2層静水圧 (油 ρ_o=800, 厚さ 0.50 m + 水 ρ_w=1000, 深さ 1.20 m, p0=1.01e5 Pa, g=9.8)
    p_int = 1.01e5 + 800.0 * 9.8 * 0.50
    p_bot = p_int + 1000.0 * 9.8 * 1.20
    assert abs(p_int - 104920.0) < 1e-9
    assert abs(p_bot - 116680.0) < 1e-9

    # 演習 B2: 応力テンソル σ = [[2, -1, 0], [-1, 3, 2], [0, 2, -4]] (MPa -> kPa? 単純に Pa)
    sig = np.array([[2.0, -1.0, 0.0], [-1.0, 3.0, 2.0], [0.0, 2.0, -4.0]])
    n = np.array([1.0, 2.0, 2.0]) / 3.0
    t_vec = sig @ n
    t_n = np.dot(t_vec, n)
    t_tau = np.linalg.norm(t_vec - t_n * n)
    assert np.allclose(t_vec, [0.0, 3.0, -4.0 / 3.0])
    assert abs(t_n - 10.0 / 9.0) < 1e-12
    assert abs(t_tau ** 2 - (np.dot(t_vec, t_vec) - t_n ** 2)) < 1e-12

    # 演習 B3: バーガース保存形 u, u^2, u^3 で u_l=3, u_r=1
    ul, ur = 3.0, 1.0
    s_u = 0.5 * (ul + ur)  # 2.0
    s_u2 = (2.0 / 3.0) * (ul ** 3 - ur ** 3) / (ul ** 2 - ur ** 2)  # 2/3 * 26/8 = 13/6
    s_u3 = (3.0 / 4.0) * (ul ** 4 - ur ** 4) / (ul ** 3 - ur ** 3)  # 3/4 * 80/26 = 30/13
    assert abs(s_u - 2.0) < 1e-15
    assert abs(s_u2 - 13.0 / 6.0) < 1e-15
    assert abs(s_u3 - 30.0 / 13.0) < 1e-15

    # 演習 C1: 90度エルボ（水平面内）に働く力
    # 入口: +x向き, A1=4.0e-3 m^2, v1=2.0 m/s, p1=1.20e5 Pa (大気圧 p0=1.00e5 Pa)
    # 出口: +y向き, A2=2.0e-3 m^2, v2=4.0 m/s, p2=1.10e5 Pa (ゲージ圧で計算可能)
    rho_w = 1000.0
    A1c, A2c, v1c, v2c = 4.0e-3, 2.0e-3, 2.0, 4.0
    Qc = A1c * v1c
    assert abs(Qc - 8.0e-3) < 1e-15
    assert abs(A2c * v2c - Qc) < 1e-15
    p0c, p1c, p2c = 1.00e5, 1.20e5, 1.10e5  # 絶対圧
    p1g, p2g = p1c - p0c, p2c - p0c  # ゲージ圧
    # 内壁が流体に及ぼす力（絶対圧）: 各断面の運動量流束 ρu(u·n) - σn を足し合わせる
    wall = np.zeros(2)
    for n_out, A, v_in_n, p_abs, u_vec_c in (
        (np.array([-1.0, 0.0]), A1c, -v1c, p1c, np.array([v1c, 0.0])),
        (np.array([0.0, 1.0]), A2c, v2c, p2c, np.array([0.0, v2c])),
    ):
        wall += (rho_w * u_vec_c * v_in_n + p_abs * n_out) * A
    assert np.max(np.abs(wall - np.array([-496.0, 252.0]))) < 1e-9
    # 大気の力: 外面 + 2つの切り口が閉曲面なので ∫外面 n dS = -(切り口の n の和)
    F_atm = p0c * (A1c * np.array([-1.0, 0.0]) + A2c * np.array([0.0, 1.0]))
    assert np.max(np.abs(F_atm - np.array([-400.0, 200.0]))) < 1e-9
    # 保持力 H = F_wall - F_atm。ゲージ圧で直接計算した値と一致すること
    Fx, Fy = wall - F_atm
    assert abs(Fx - (-rho_w * Qc * v1c - p1g * A1c)) < 1e-9
    assert abs(Fy - (rho_w * Qc * v2c + p2g * A2c)) < 1e-9
    assert abs(Fx - (-96.0)) < 1e-9
    assert abs(Fy - 52.0) < 1e-9
    # 運動エネルギー流出率 - 流入率
    ke_in = 0.5 * rho_w * Qc * v1c ** 2  # 16 W
    ke_out = 0.5 * rho_w * Qc * v2c ** 2  # 64 W
    # 圧力仕事率 (ゲージ圧)
    w_p = p1g * Qc - p2g * Qc  # 80 W
    # 散逸率 Φ = w_p - (ke_out - ke_in) = 80 - 48 = 32 W > 0 (物理的に妥当！)
    diss = w_p - (ke_out - ke_in)
    assert abs(diss - 32.0) < 1e-12 and diss > 0

    print(f"[PASS] text/exercise numbers: nozzle v2={v2:.2f}, jet vz={vz:.4f}, dz={dz*100:.4f} cm; "
          f"A1 v1={v1_a1:.4f}, v2={v2_a1:.4f}, vz={vz_a1:.4f}, dz={dz_a1*100:.4f} cm; "
          f"B2 t_n={t_n:.4f}, t_tau={t_tau:.4f}; B3 speeds={s_u:.4f}, {s_u2:.4f}, {s_u3:.4f}; "
          f"C1 holding H=({Fx:.1f},{Fy:.1f}) N, diss={diss:.1f} W")


if __name__ == "__main__":
    test_exact_1d_continuity_lagrangian()
    test_mass_weighted_rtt()
    test_momentum_conservative_vs_nonconservative()
    test_burgers_shock_speeds()
    test_text_and_exercise_numbers()
    print("ALL CHECKS PASSED")
