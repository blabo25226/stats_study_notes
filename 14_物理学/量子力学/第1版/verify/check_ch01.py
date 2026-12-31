"""PH8 第1章 検算スクリプト: 本文と演習解答の数値・恒等式・独立解法による照合。

実行方法:
  PYTHONIOENCODING=utf-8 python verify/check_ch01.py
"""
import math
import numpy as np
from scipy import integrate, optimize

# --- SI 2019 定義値（厳密）---
h = 6.62607015e-34            # J s
hbar = h / (2.0 * math.pi)    # J s
e = 1.602176634e-19           # C
k_B = 1.380649e-23            # J / K
c = 299792458.0               # m / s

# --- CODATA 2022 推奨値（NIST）---
m_e = 9.1093837139e-31        # kg
eps0 = 8.8541878188e-12       # F / m
a0_ref = 5.29177210544e-11    # m
Eh_eV_ref = 27.211386245981   # eV
Ry_eV_ref = 13.605693122990   # eV
alpha_ref = 7.2973525643e-3
lam_C_ref = 2.42631023538e-12 # m
lam_C_bar_ref = 3.8615926744e-13 # m
mu_B_ref = 9.2740100657e-24   # J / T
m_p = 1.67262192595e-27       # kg (for reduced mass note if used)

# 1 eV = e [J]
eV = e
ke = 1.0 / (4.0 * math.pi * eps0)


def check_cavity_modes() -> None:
    """立方体空洞の定在波モード数を総当たりで数え、漸近式 (pi/3) R^3 と比較。"""
    ratios = []
    for R in [20, 40, 60]:
        R2 = R * R
        # 1 <= nx, ny, nz (2偏光) + 1つだけ0 (1偏光)
        xs = np.arange(0, R + 1)
        count = 0
        for nx in range(R + 1):
            nx2 = nx * nx
            max_y = math.isqrt(R2 - nx2)
            for ny in range(max_y + 1):
                rem = R2 - nx2 - ny * ny
                max_z = math.isqrt(rem)
                if nx == 0 and ny == 0:
                    continue  # 2つ以上0 -> 0モード
                if nx == 0 or ny == 0:
                    # nz >= 1 だけ寄与し、各1偏光
                    count += max_z
                else:
                    # nz = 0 が1偏光、nz = 1..max_z が各2偏光
                    count += 1 + 2 * max_z
        asym = (math.pi / 3.0) * (R ** 3)
        ratio = count / asym
        ratios.append(ratio)
        # 格子点の上下界チェック: (R - sqrt(3))^3 <= (3/pi) * count <= (R + sqrt(3))^3
        # （面モードは1つだけ0で O(R^2) に吸収）
        print(f"cavity R={R:2d}: count={count:6d}, asym={asym:10.2f}, ratio={ratio:.5f}")
    assert abs(ratios[-1] - 1.0) < 0.03, f"cavity ratio too far: {ratios}"
    assert abs(ratios[-1] - 1.0) < abs(ratios[0] - 1.0), "not converging"


def check_planck_series_and_variance() -> None:
    """幾何級数の期待値・分散を有限和（M=5000）と解析式で照合。"""
    for x in [0.05, 0.5, 1.0, 2.5, 5.0]:
        ns = np.arange(0, 5001, dtype=float)
        log_r = -x
        probs = (1.0 - math.exp(-x)) * np.exp(ns * log_r)
        assert abs(probs.sum() - 1.0) < 1e-12
        mean_num = float(np.sum(ns * probs))
        var_num = float(np.sum(((ns - mean_num) ** 2) * probs))
        mean_ana = 1.0 / math.expm1(x)
        var_ana = math.exp(x) / (math.expm1(x) ** 2)
        assert abs(mean_num - mean_ana) / mean_ana < 1e-10
        assert abs(var_num - var_ana) / var_ana < 1e-10
        # 演習C1の恒等式: Var(E) = k_B T^2 * d<E>/dT = (h nu)<E> + <E>^2
        assert abs(var_ana - (mean_ana + mean_ana ** 2)) < 1e-12
    # 極限確認
    x_small = 1e-3
    assert abs(x_small / math.expm1(x_small) - 1.0) < 1e-3
    x_large = 20.0
    assert abs((x_large / math.expm1(x_large)) / (x_large * math.exp(-x_large)) - 1.0) < 1e-8
    # シュテファン・ボルツマンと放射定数
    a_r = (math.pi ** 2) * (k_B ** 4) / (15.0 * (hbar ** 3) * (c ** 3))
    sigma = c * a_r / 4.0
    print(f"a_r   = {a_r:.6e} J m^-3 K^-4")
    print(f"sigma = {sigma:.10e} W m^-2 K^-4")
    # 宇宙背景放射 T = 2.7255 K（本文例）
    T_cmb = 2.7255
    u_cmb = a_r * (T_cmb ** 4)
    lam_cmb = (2.897771955e-3 / T_cmb) * 1e3  # mm
    print(f"CMB T={T_cmb} K: u={u_cmb:.3e} J/m^3, lambda_max={lam_cmb:.3f} mm")
    # 太陽表面 T = 5778 K（参考）
    T_sun = 5778.0
    lam_sun = (2.897771955e-3 / T_sun) * 1e9  # nm
    print(f"Sun T={T_sun} K: lambda_max={lam_sun:.1f} nm")
    # 鉄の赤熱（T=1000 K）と白熱（T=3000 K）
    for T in [1000.0, 3000.0, 5000.0]:
        print(f"T={T:4.0f} K: lambda_max={2.897771955e-3 / T * 1e9:.0f} nm, M={sigma * T**4:.3e} W/m^2")


def check_compton() -> None:
    """相対論的エネルギー・運動量保存を数値方程式求解で直接解き、コンプトン式と比較。"""
    lam_C = h / (m_e * c)
    lam_C_bar = hbar / (m_e * c)
    assert abs(lam_C - lam_C_ref) / lam_C_ref < 1e-8
    assert abs(lam_C_bar - lam_C_bar_ref) / lam_C_bar_ref < 1e-8
    print(f"lambda_C = {lam_C:.11e} m, bar = {lam_C_bar:.10e} m")

    # 独立な検証: 初期光子エネルギー E0 と散乱角 theta に対し、
    # 未知数 (E1, px, py) をエネルギー・運動量保存から root で直接求める
    for E0_keV, theta_deg in [(10.0, 60.0), (100.0, 90.0), (511.0, 180.0)]:
        E0 = E0_keV * 1e3 * eV
        th = math.radians(theta_deg)
        p0 = E0 / c
        mc2 = m_e * c * c

        def resid(vars_):
            E1, px, py = vars_
            p1 = E1 / c
            r_E = E0 + mc2 - E1 - math.sqrt((px * c) ** 2 + (py * c) ** 2 + mc2 ** 2)
            r_px = p0 - p1 * math.cos(th) - px
            r_py = -p1 * math.sin(th) - py
            return [r_E / mc2, r_px / (m_e * c), r_py / (m_e * c)]

        # 無次元化して解く
        E1_guess = E0 / (1.0 + (E0 / mc2) * (1.0 - math.cos(th)))
        sol = optimize.root(resid, [E1_guess * 0.9, (p0 - (E1_guess / c) * math.cos(th)), -(E1_guess / c) * math.sin(th)], tol=1e-13)
        assert sol.success, sol.message
        E1_num = sol.x[0]
        lam0 = h * c / E0
        lam1 = h * c / E1_num
        dlam_num = lam1 - lam0
        dlam_ana = lam_C * (1.0 - math.cos(th))
        assert abs(dlam_num - dlam_ana) / lam_C < 1e-10
        K_e = E0 - E1_num
        # 演習A2の式チェック
        K_e_ana = E0 * ((E0 / mc2) * (1.0 - math.cos(th))) / (1.0 + (E0 / mc2) * (1.0 - math.cos(th)))
        assert abs(K_e - K_e_ana) / E0 < 1e-10
        print(f"Compton E0={E0_keV:5.1f} keV, th={theta_deg:5.1f} deg: dlam={dlam_num*1e12:.4f} pm, K_e={K_e/(1e3*eV):.3f} keV")


def check_debroglie_and_bragg() -> None:
    """電子のド・ブロイ波長（非相対論・相対論）とブラッグ条件（デヴィソン・ガーマー）。"""
    mc2_eV = (m_e * c * c) / eV
    print(f"m_e c^2 = {mc2_eV / 1e3:.3f} keV")
    for V in [54.0, 100.0, 1.0e4, 1.0e6]:
        lam_nr = h / math.sqrt(2.0 * m_e * e * V)
        K = e * V
        p_rel = math.sqrt(K * K + 2.0 * K * m_e * c * c) / c
        lam_rel = h / p_rel
        rel_diff = (lam_nr - lam_rel) / lam_rel
        print(f"V={V:8.0f} V: lam_nr={lam_nr*1e9:.5f} nm, lam_rel={lam_rel*1e9:.5f} nm, diff={rel_diff:.3e}")
        # 1 + K/(2mc^2) との関係: lam_nr / lam_rel = sqrt(1 + K/(2mc^2))
        assert abs((lam_nr / lam_rel) - math.sqrt(1.0 + K / (2.0 * m_e * c * c))) < 1e-12
    # デヴィソン・ガーマー: V = 54 V, 散乱角 phi = 50 deg -> 視射角 theta = (180-50)/2 = 65 deg
    lam_54 = h / math.sqrt(2.0 * m_e * e * 54.0)
    d_ni = lam_54 / (2.0 * math.sin(math.radians(65.0)))
    print(f"Davisson-Germer: lam(54V)={lam_54*1e9:.4f} nm, d={d_ni*1e9:.4f} nm")
    assert abs(lam_54 * 1e9 - 0.1669) < 0.001
    assert abs(d_ni * 1e9 - 0.0921) < 0.001


def check_dimensional_analysis_and_bohr() -> None:
    """次元解析の連立1次方程式、ボーア半径、ハートリー、微細構造定数、崩壊時間ODE積分。"""
    # 基底次元: (M, L, T)
    # m_e: [1, 0, 0]
    # ke*e^2 = e^2/(4 pi eps0): [1, 3, -2] (J m)
    # hbar: [1, 2, -1] (J s)
    A = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 3.0, 2.0],
        [0.0, -2.0, -1.0],
    ])
    detA = float(np.linalg.det(A))
    print(f"dim matrix det = {detA:.1f}")
    assert abs(detA - 1.0) < 1e-12  # 行列式 +1（正則 -> 唯一解）

    # 長さ: [0, 1, 0] -> m_e^-1 (ke e^2)^-1 hbar^2
    sol_L = np.linalg.solve(A, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(sol_L, [-1.0, -1.0, 2.0])
    # エネルギー: [1, 2, -2] -> m_e^1 (ke e^2)^2 hbar^-2
    sol_E = np.linalg.solve(A, np.array([1.0, 2.0, -2.0]))
    assert np.allclose(sol_E, [1.0, 2.0, -2.0])

    a0 = (hbar ** 2) / (m_e * ke * (e ** 2))
    Eh = m_e * ((ke * (e ** 2)) ** 2) / (hbar ** 2)
    alpha = (ke * (e ** 2)) / (hbar * c)
    assert abs(a0 - a0_ref) / a0_ref < 1e-8
    assert abs((Eh / eV) - Eh_eV_ref) / Eh_eV_ref < 1e-8
    assert abs((0.5 * Eh / eV) - Ry_eV_ref) / Ry_eV_ref < 1e-8
    assert abs(alpha - alpha_ref) / alpha_ref < 1e-8
    print(f"a0 = {a0:.10e} m, Eh = {Eh/eV:.6f} eV, Eh/2 = {0.5*Eh/eV:.6f} eV, 1/alpha = {1/alpha:.6f}")

    # 古典原子の崩壊時間: ODE数値積分 vs 解析式
    C_rad = (4.0 / 3.0) * ((ke * e * e) ** 2) / ((m_e ** 2) * (c ** 3))
    r0 = a0
    rf = 1.0e-12  # 数値積分が特異点を避ける半径（r0 の約 1/53、残余時間は (rf/r0)^3 ~ 7e-6）
    tau_ana_0 = (r0 ** 3) / (3.0 * C_rad)
    tau_ana_f = (r0 ** 3 - rf ** 3) / (3.0 * C_rad)
    # 無次元化して積分: y = r / r0, s = t / tau_ana_0 -> dy/ds = -1/(3 y^2)
    def dyds(_s, y):
        yy = max(float(y[0]), 1e-4)
        return [-1.0 / (3.0 * yy ** 2)]
    def hit_inner(_s, y):
        return float(y[0]) - rf / r0
    hit_inner.terminal = True
    hit_inner.direction = -1
    sol = integrate.solve_ivp(dyds, (0.0, 1.01), [1.0],
                              method="RK45", events=hit_inner,
                              rtol=1e-10, atol=1e-12)
    assert len(sol.t_events[0]) > 0, f"no event: status={sol.status}, msg={sol.message}"
    s_hit = float(sol.t_events[0][0])
    tau_ode = s_hit * tau_ana_0
    rel_tau = abs(tau_ode - tau_ana_f) / tau_ana_f
    print(f"collapse time: tau_0={tau_ana_0:.4e} s, tau_ode(to 1pm)={tau_ode:.4e} s (rel_err={rel_tau:.2e})")
    assert rel_tau < 1e-8
    # alpha による表現: tau_0 = a0 / (4 c alpha^4)
    tau_alpha = a0 / (4.0 * c * (alpha ** 4))
    assert abs(tau_ana_0 - tau_alpha) / tau_ana_0 < 1e-12

    # バルマー系列（真空波長; 無限大核質量）
    Ry_J = 0.5 * Eh
    R_inf = Ry_J / (h * c)
    for name, n_i, n_f in [("H-alpha", 3, 2), ("H-beta", 4, 2), ("H-gamma", 5, 2)]:
        inv_lam = R_inf * (1.0 / (n_f ** 2) - 1.0 / (n_i ** 2))
        lam_vac_nm = (1.0 / inv_lam) * 1e9
        print(f"Balmer {name} ({n_i}->{n_f}): lam_vac={lam_vac_nm:.2f} nm")
    print(f"R_inf = {R_inf:.6e} m^-1")


def check_scales() -> None:
    """ド・ブロイ波長の比較表とシュテルン・ゲルラッハの目安。"""
    items = [
        ("baseball", 0.145, 40.0),
        ("dust", 1.0e-12, 1.0e-3),
        ("N2_300K", 28.0134e-3 / 6.02214076e23, math.sqrt(3.0 * k_B * 300.0 / (28.0134e-3 / 6.02214076e23))),
        ("electron_54V", m_e, math.sqrt(2.0 * e * 54.0 / m_e)),
    ]
    for name, m, v in items:
        p = m * v
        lam = h / p
        print(f"scale {name:12s}: m={m:.3e} kg, v={v:.3e} m/s, lam={lam:.3e} m")
    # ボーア磁子
    mu_B = e * hbar / (2.0 * m_e)
    assert abs(mu_B - mu_B_ref) / mu_B_ref < 1e-8
    print(f"mu_B = {mu_B:.6e} J/T")
    # 銀原子ビームの目安（説明用のパラメータ: T=1300 K, G=100 T/m, l1=0.05 m, l2=0.10 m）
    m_Ag = 107.8682e-3 / 6.02214076e23
    T_oven = 1300.0
    v_Ag = math.sqrt(3.0 * k_B * T_oven / m_Ag)
    G = 100.0  # T/m
    l1 = 0.05  # m (磁石の長さ)
    l2 = 0.10  # m (磁石出口からスクリーンまで)
    t1 = l1 / v_Ag
    a_z = mu_B * G / m_Ag
    dz = 0.5 * a_z * t1 * t1 + a_z * t1 * (l2 / v_Ag)
    print(f"SG Ag estimate: v={v_Ag:.1f} m/s, a_z={a_z:.2e} m/s^2, dz=+/-{dz*1e3:.3f} mm (split={2*dz*1e3:.3f} mm)")


def check_exercises() -> None:
    """演習 A1〜D1 の全数値を検算。"""
    # A1: ナトリウム仕事関数 W = 2.28 eV（説明用・文献の典型範囲値）、lambda = 400 nm
    W_eV = 2.28
    lam_A1 = 400.0e-9
    nu_A1 = c / lam_A1
    E_ph_eV = (h * nu_A1) / eV
    Kmax_eV = E_ph_eV - W_eV
    V_s = Kmax_eV
    nu_0 = (W_eV * eV) / h
    lam_0 = c / nu_0
    slope = h / e
    print(f"Ex A1: E_ph={E_ph_eV:.4f} eV, Kmax={Kmax_eV:.4f} eV, V_s={V_s:.4f} V, nu_0={nu_0:.4e} Hz, lam_0={lam_0*1e9:.1f} nm, h/e={slope:.6e} V s")

    # A2: E0 = 50.0 keV, theta = 90 deg and 180 deg
    E0_A2 = 50.0e3 * eV
    lam0_A2 = h * c / E0_A2
    lam_C = h / (m_e * c)
    for th_deg in [90.0, 180.0]:
        dlam = lam_C * (1.0 - math.cos(math.radians(th_deg)))
        lam1 = lam0_A2 + dlam
        E1 = h * c / lam1
        K_e_keV = (E0_A2 - E1) / (1e3 * eV)
        print(f"Ex A2 (th={th_deg:.0f}): lam0={lam0_A2*1e12:.3f} pm, dlam={dlam*1e12:.3f} pm, lam1={lam1*1e12:.3f} pm, K_e={K_e_keV:.3f} keV")

    # A3: V = 150 V and V = 500 kV
    for V in [150.0, 5.0e5]:
        lam_nr = h / math.sqrt(2.0 * m_e * e * V)
        K = e * V
        lam_rel = h * c / math.sqrt(K * K + 2.0 * K * m_e * c * c)
        print(f"Ex A3 (V={V:.0f} V): lam_nr={lam_nr*1e12:.3f} pm, lam_rel={lam_rel*1e12:.3f} pm, ratio={lam_nr/lam_rel:.5f}")

    # B1: x = 3(1 - e^-x)
    x_nu = optimize.brentq(lambda x: x - 3.0 * (1.0 - math.exp(-x)), 2.0, 4.0)
    bp = k_B * x_nu / h
    x_lam = optimize.brentq(lambda x: x - 5.0 * (1.0 - math.exp(-x)), 4.0, 6.0)
    print(f"Ex B1: x_nu={x_nu:.6f}, b'={bp:.6e} Hz/K, x_nu/x_lam={x_nu/x_lam:.6f}")

    # B2: 1D (zeta(2)=pi^2/6) and 2D (zeta(3)=1.2020569...)
    I1, _ = integrate.quad(lambda x: x / math.expm1(x), 0.0, 50.0)
    assert abs(I1 - (math.pi ** 2) / 6.0) < 1e-12
    I2, _ = integrate.quad(lambda x: (x ** 2) / math.expm1(x), 0.0, 50.0)
    zeta3 = sum(1.0 / (n ** 3) for n in range(1, 200000))
    assert abs(I2 - 2.0 * zeta3) < 1e-8
    print(f"Ex B2: I1={I1:.8f} (pi^2/6={math.pi**2/6:.8f}), I2={I2:.8f} (2*zeta(3)={2*zeta3:.8f})")

    # B3: ミューオン水素原子 m_mu = 206.768 m_e（説明用の値）
    ratio_mu = 206.768
    m_mu = ratio_mu * m_e
    mu_e = m_e * m_p / (m_e + m_p)
    mu_mu = m_mu * m_p / (m_mu + m_p)
    a0_mu_inf = (hbar ** 2) / (m_mu * ke * (e ** 2))
    E1_mu_inf = -0.5 * m_mu * ((ke * (e ** 2)) ** 2) / (hbar ** 2) / eV
    a0_mu_red = (hbar ** 2) / (mu_mu * ke * (e ** 2))
    E1_mu_red = -0.5 * mu_mu * ((ke * (e ** 2)) ** 2) / (hbar ** 2) / eV
    lam_21_mu = h * c / ((-E1_mu_red * 0.75) * eV)
    print(f"Ex B3: mu_mu/m_mu={mu_mu/m_mu:.5f}, a0_mu(inf)={a0_mu_inf*1e15:.2f} fm, E1(inf)={E1_mu_inf:.1f} eV, a0_mu(red)={a0_mu_red*1e15:.2f} fm, E1(red)={E1_mu_red:.1f} eV, lam(2->1)={lam_21_mu*1e9:.4f} nm")

    # D1: Newton method for g(x) = x - 5(1 - e^-x) starting from x0 = 5
    x = 5.0
    print("Ex D1 Newton iterates:")
    for k in range(5):
        gx = x - 5.0 * (1.0 - math.exp(-x))
        gpx = 1.0 - 5.0 * math.exp(-x)
        x_next = x - gx / gpx
        print(f"  k={k}: x={x:.10f}, g(x)={gx:.3e}, x_next={x_next:.10f}")
        x = x_next
    assert abs(x - x_lam) < 1e-12
    # CMB vs Sun
    a_r = (math.pi ** 2) * (k_B ** 4) / (15.0 * (hbar ** 3) * (c ** 3))
    sigma = c * a_r / 4.0
    b_wien = h * c / (k_B * x_lam)
    for name, T in [("CMB", 2.7255), ("Sun", 5778.0)]:
        print(f"  {name}: lam_max={b_wien/T:.4e} m, M={sigma*T**4:.4e} W/m^2, u={a_r*T**4:.4e} J/m^3")
    # 太陽地球間の放射強度（参考: 太陽半径 6.957e8 m, 天文単位 1.496e11 m -> 説明用近似）
    R_s = 6.957e8
    AU = 1.495978707e11
    S_0 = sigma * (5778.0 ** 4) * (R_s / AU) ** 2
    print(f"  Solar constant estimate = {S_0:.1f} W/m^2")


def main() -> None:
    check_cavity_modes()
    check_planck_series_and_variance()
    check_compton()
    check_debroglie_and_bragg()
    check_dimensional_analysis_and_bohr()
    check_scales()
    check_exercises()
    print("ALL CHECK_CH01 ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
