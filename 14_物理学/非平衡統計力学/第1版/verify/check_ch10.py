"""非平衡統計力学（PH6）第10章 検算スクリプト.

本文と解答のガウスモーメント、可解条件、輸送係数、プラントル数、
マクスウェルの予言、線形化BGKの摂動展開、例題・演習の数値を、
本文の式をそのまま写すのとは別の方法（数値積分、有限差分、行列計算）で確かめる。
不一致があれば AssertionError（終了コード非0）で停止する。
"""

import json
import pathlib
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import integrate
from scipy.special import wofz


def gh_rule_std3d(n_1d: int = 16):
    """3次元標準正規分布 N(0, I_3) の直積ガウス・エルミート求積."""
    z, w = hermgauss(n_1d)
    x = np.sqrt(2.0) * z
    wn = w / np.sqrt(np.pi)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    WX, WY, WZ = np.meshgrid(wn, wn, wn, indexing="ij")
    return np.stack([X, Y, Z], axis=-1).reshape(-1, 3), (WX * WY * WZ).reshape(-1)


def check_1_gaussian_moments():
    """(1) 2次・4次・6次のガウスモーメントを直積求積と1次元数値積分で確認."""
    c, w = gh_rule_std3d(12)  # N(0, 1)^3 の点と重み
    c2 = np.sum(c ** 2, axis=1)

    # 規格化
    assert abs(np.sum(w) - 1.0) < 1e-13
    # 1次・3次・5次は 0
    for i in range(3):
        assert abs(np.sum(w * c[:, i])) < 1e-14
        assert abs(np.sum(w * c2 * c[:, i])) < 1e-13
        assert abs(np.sum(w * (c2 ** 2) * c[:, i])) < 1e-12

    # 2次: <c_i c_j> = delta_ij
    for i in range(3):
        for j in range(3):
            expected = 1.0 if i == j else 0.0
            val = np.sum(w * c[:, i] * c[:, j])
            assert abs(val - expected) < 1e-13, (i, j, val, expected)

    # 4次: <c_i c_j c_k c_l> = d_ij d_kl + d_ik d_jl + d_il d_jk
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    expected = (
                        (1.0 if i == j and k == l else 0.0)
                        + (1.0 if i == k and j == l else 0.0)
                        + (1.0 if i == l and j == k else 0.0)
                    )
                    val = np.sum(w * c[:, i] * c[:, j] * c[:, k] * c[:, l])
                    assert abs(val - expected) < 1e-12, (i, j, k, l, val, expected)

    # 6次: <|c|^4 c_i c_j> = 35 delta_ij
    for i in range(3):
        for j in range(3):
            expected = 35.0 if i == j else 0.0
            val = np.sum(w * (c2 ** 2) * c[:, i] * c[:, j])
            assert abs(val - expected) < 1e-11, (i, j, val, expected)

    # <|c|^2 c_i c_j> = 5 delta_ij
    for i in range(3):
        for j in range(3):
            expected = 5.0 if i == j else 0.0
            val = np.sum(w * c2 * c[:, i] * c[:, j])
            assert abs(val - expected) < 1e-12, (i, j, val, expected)

    # <|c|^2> = 3, <|c|^4> = 15, <|c|^6> = 105 を 1次元動径積分 (quad) で別計算
    def rad(k):
        val, _ = integrate.quad(lambda r: (r ** k) * 4.0 * np.pi * (r ** 2) * np.exp(-0.5 * r ** 2) / (2.0 * np.pi) ** 1.5, 0.0, np.inf, epsrel=1e-11)
        return val

    assert abs(rad(2) - 3.0) < 1e-10
    assert abs(rad(4) - 15.0) < 1e-10
    assert abs(rad(6) - 105.0) < 1e-9
    # 等方性より <|c|^4 c_i^2> = (1/3) <|c|^6> = 35
    assert abs(rad(6) / 3.0 - 35.0) < 1e-9
    # オイラー方程式の圧力 p = (m/3) int |c|^2 M dv = n k_B T
    assert abs(rad(2) / 3.0 - 1.0) < 1e-10
    print("[OK] (1) Gaussian moments (2nd, 4th, 6th) via 3D GH & 1D radial quad")


def check_2_f1_solvability_and_euler():
    """(2) 1次分布 f_1 の可解条件（1, c_k, |c|^2 のモーメント = 0）を数値積分とランダム勾配で確認."""
    rng = np.random.default_rng(1001)
    # 質量・熱速度を一般的な正の値に設定して次元依存も確認
    n = 2.3
    m = 1.7
    kB = 0.8
    T = 3.1
    tau = 0.45
    vth = np.sqrt(kB * T / m)

    # 3次元求積 (c = vth * xi)
    xi, w = gh_rule_std3d(14)
    c = vth * xi
    c2 = np.sum(c ** 2, axis=1)
    M_w = n * w  # int M dv に対応する重み

    # ランダムな速度勾配行列 grad_u[i, j] = du_i / dx_j（発散 != 0 も含む）と温度勾配 grad_logT
    grad_u = rng.normal(size=(3, 3))
    grad_logT = rng.normal(size=3)

    # f_1 / M = -tau [ (m/(kB T)) (c_i c_j - (1/3) |c|^2 delta_ij) du_i/dx_j + (m|c|^2/(2 kB T) - 5/2) c . grad_logT ]
    div_u = np.trace(grad_u)
    term_u = np.zeros(len(c))
    for i in range(3):
        for j in range(3):
            term_u += (c[:, i] * c[:, j] - (c2 / 3.0) * (1.0 if i == j else 0.0)) * grad_u[i, j]
    term_u *= m / (kB * T)
    term_T = (0.5 * m * c2 / (kB * T) - 2.5) * (c @ grad_logT)
    phi1 = -tau * (term_u + term_T)

    # 可解条件: int phi1 * {1, c_k, |c|^2} * M dv = 0
    assert abs(np.sum(M_w * phi1)) < 1e-12
    for k in range(3):
        assert abs(np.sum(M_w * phi1 * c[:, k])) < 1e-12
    assert abs(np.sum(M_w * phi1 * c2)) < 1e-11

    # 別検算: D_t (log M) + c . grad(log M) がオイラー方程式を使うと phi1 / (-tau) に等しいか
    # 適当な 1 点の (n, u, T, grad_n, grad_u, grad_T) で直接計算
    u = rng.normal(size=3)
    grad_n = rng.normal(size=3)
    grad_T = T * grad_logT
    p = n * kB * T
    grad_p = kB * (T * grad_n + n * grad_T)
    # オイラー方程式（非保存形）
    Dt_n = -n * div_u
    Dt_u = -(1.0 / (m * n)) * grad_p
    Dt_T = -(2.0 / 3.0) * T * div_u

    # D_t log M + c . grad log M = (D_t + c . grad)[log n - (3/2) log T - m|c|^2/(2 kB T)]
    # ただし v を固定して微分するので (D_t + c.grad) c_i = -(D_t u_i + c_j du_i/dx_j)
    Dt_logn = Dt_n / n
    Dt_logT = Dt_T / T
    lhs = (
        Dt_logn
        + (c @ grad_n) / n
        - 1.5 * (Dt_logT + (c @ grad_logT))
        + (m / (kB * T)) * (c @ Dt_u)
        + (m / (kB * T)) * np.einsum("ni,nj,ij->n", c, c, grad_u)
        + (m * c2 / (2.0 * kB * T)) * (Dt_logT + (c @ grad_logT))
    )
    rhs = (term_u + term_T)
    assert np.max(np.abs(lhs - rhs)) < 1e-12, np.max(np.abs(lhs - rhs))
    print("[OK] (2) f_1 solvability & Euler substitution identity")


def check_3_transport_coefficients_and_prandtl():
    """(3) 数値積分から P_ij, q_i を出し、mu, kappa, bulk viscosity=0, Pr=1 を確認."""
    rng = np.random.default_rng(1002)
    n, m, kB, T, tau = 1.9, 2.5, 1.3, 2.7, 0.35
    vth = np.sqrt(kB * T / m)
    xi, w = gh_rule_std3d(14)
    c = vth * xi
    c2 = np.sum(c ** 2, axis=1)
    M_w = n * w

    grad_u = rng.normal(size=(3, 3))
    grad_T = rng.normal(size=3)
    grad_logT = grad_T / T
    div_u = np.trace(grad_u)

    # f_1 / M
    term_u = np.zeros(len(c))
    for i in range(3):
        for j in range(3):
            term_u += (c[:, i] * c[:, j] - (c2 / 3.0) * (1.0 if i == j else 0.0)) * grad_u[i, j]
    phi1 = -tau * ((m / (kB * T)) * term_u + (0.5 * m * c2 / (kB * T) - 2.5) * (c @ grad_logT))

    # 圧力テンソル P_ij = m int c_i c_j (M + f_1) dv
    P = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            P[i, j] = m * np.sum(M_w * c[:, i] * c[:, j] * (1.0 + phi1))

    mu_th = n * kB * T * tau
    p_th = n * kB * T
    P_ns = p_th * np.eye(3) - mu_th * (grad_u + grad_u.T - (2.0 / 3.0) * div_u * np.eye(3))
    assert np.allclose(P, P_ns, rtol=1e-12, atol=1e-12), (P, P_ns)
    # 対角和: tr(P) = 3 p（体積粘性率 = 0）
    assert abs(np.trace(P) - 3.0 * p_th) < 1e-12

    # 熱流 q_i = (m/2) int |c|^2 c_i (M + f_1) dv
    q = np.zeros(3)
    for i in range(3):
        q[i] = 0.5 * m * np.sum(M_w * c2 * c[:, i] * (1.0 + phi1))

    kappa_th = 2.5 * n * (kB ** 2) * T * tau / m
    q_f = -kappa_th * grad_T
    assert np.allclose(q, q_f, rtol=1e-12, atol=1e-12), (q, q_f)

    # プラントル数 Pr = c_p * mu / kappa = 1
    c_p = 2.5 * kB / m
    Pr = c_p * mu_th / kappa_th
    assert abs(Pr - 1.0) < 1e-14

    # 演習 C2: エントロピー生成率（BGK 1次）の検算
    # dot_sigma_loc = (k_B / tau) * int (f_1^2 / M) dv
    sigma_bgk = (kB / tau) * np.sum(M_w * (phi1 ** 2))
    # 流体形: (mu / T) * (1/2) sum (d_i u_j + d_j u_i - (2/3) div u d_ij)^2 + (kappa / T^2) |grad T|^2
    S_mat = grad_u + grad_u.T - (2.0 / 3.0) * div_u * np.eye(3)
    sigma_hydro = (mu_th / (2.0 * T)) * np.sum(S_mat ** 2) + (kappa_th / (T ** 2)) * np.sum(grad_T ** 2)
    assert abs(sigma_bgk - sigma_hydro) < 1e-12 * sigma_hydro, (sigma_bgk, sigma_hydro)
    assert sigma_bgk >= 0.0
    print(f"[OK] (3) mu, kappa, bulk=0, Pr={Pr:.1f}, entropy production={sigma_hydro:.6f}")


def check_4_maxwell_prediction_and_examples():
    """(4) マクスウェルの予言（n 非依存、sqrt(T) 比例）と例題・演習の数値."""
    kB = 1.38e-23
    # 空気 (例題 9.1 / 例題 10.1 / 10.2)
    m_air = 4.8e-26
    d_air = 3.7e-10
    T = 300.0
    p_atm = 1.0e5

    def mu_bgk_hs(n, T_val, m, d):
        v_avg = np.sqrt(8.0 * kB * T_val / (np.pi * m))
        nu = np.sqrt(2.0) * np.pi * (d ** 2) * n * v_avg
        tau = 1.0 / nu
        return n * kB * T_val * tau

    def mu_elem_hs(n, T_val, m, d):
        v_avg = np.sqrt(8.0 * kB * T_val / (np.pi * m))
        lam = 1.0 / (np.sqrt(2.0) * np.pi * (d ** 2) * n)
        return (1.0 / 3.0) * (m * n) * v_avg * lam

    def mu_ce_hs(T_val, m, d):
        return (5.0 / (16.0 * d ** 2)) * np.sqrt(m * kB * T_val / np.pi)

    # n を 10 倍、1/100 倍にしても変わらない
    n1 = p_atm / (kB * T)
    assert abs(mu_bgk_hs(n1, T, m_air, d_air) - mu_bgk_hs(10.0 * n1, T, m_air, d_air)) < 1e-19
    assert abs(mu_bgk_hs(n1, T, m_air, d_air) - mu_bgk_hs(0.01 * n1, T, m_air, d_air)) < 1e-19
    # T を 4 倍にすると 2 倍
    assert abs(mu_bgk_hs(n1, 4.0 * T, m_air, d_air) / mu_bgk_hs(n1, T, m_air, d_air) - 2.0) < 1e-14

    # 係数の比較
    c_bgk = mu_bgk_hs(n1, T, m_air, d_air) / (np.sqrt(m_air * kB * T / np.pi) / d_air ** 2)
    c_elem = mu_elem_hs(n1, T, m_air, d_air) / (np.sqrt(m_air * kB * T / np.pi) / d_air ** 2)
    c_ce = mu_ce_hs(T, m_air, d_air) / (np.sqrt(m_air * kB * T / np.pi) / d_air ** 2)
    assert abs(c_bgk - 0.25) < 1e-14, c_bgk
    print(f"    c_bgk = {c_bgk:.6f} (1/4={0.25:.6f}), c_elem = {c_elem:.6f} (2/(3pi)={2/(3*np.pi):.6f}), c_ce = {c_ce:.6f} (5/16={5/16:.6f})")
    assert abs(c_elem - 2.0 / (3.0 * np.pi)) < 1e-14
    assert abs(c_ce - 5.0 / 16.0) < 1e-14

    # 空気の数値 (300 K, 1.0e5 Pa)
    lam_air = 1.0 / (np.sqrt(2.0) * np.pi * (d_air ** 2) * n1)
    vth_air = np.sqrt(kB * T / m_air)
    vavg_air = np.sqrt(8.0 * kB * T / (np.pi * m_air))
    nu_air = vavg_air / lam_air
    tau_air = 1.0 / nu_air
    ell_air = vth_air * tau_air
    mu_air_bgk = mu_bgk_hs(n1, T, m_air, d_air)
    mu_air_ce = mu_ce_hs(T, m_air, d_air)
    kappa_air_bgk = 2.5 * (kB / m_air) * mu_air_bgk
    print(f"    air: n={n1:.3e}, lam={lam_air:.3e} m, vth={vth_air:.1f} m/s, vavg={vavg_air:.1f} m/s, tau={tau_air:.3e} s, ell={ell_air:.3e} m")
    print(f"    air: mu_bgk={mu_air_bgk:.3e} Pa.s, mu_ce={mu_air_ce:.3e} Pa.s, kappa_bgk={kappa_air_bgk:.4f} W/(m K)")
    # 演習 A1: 空気のクヌーセン数
    print(f"    Kn(air, L=1m)={lam_air/1.0:.2e}, Kn(air, L=1um)={lam_air/1e-6:.3f}, Kn(air, p=1Pa, L=0.1m)={lam_air*1e5/0.1:.3f}")

    # アルゴン (例題 10.2 / 演習 A2 用)
    # 300 K, m_Ar = 6.63e-26 kg, d_Ar = 3.4e-10 m (説明用の剛体球有効直径)
    m_ar = 6.63e-26
    d_ar = 3.4e-10
    mu_ar_ce = mu_ce_hs(T, m_ar, d_ar)
    mu_ar_bgk = mu_bgk_hs(n1, T, m_ar, d_ar)
    cp_ar = 2.5 * kB / m_ar
    kappa_ar_ce = cp_ar * mu_ar_ce / (2.0 / 3.0)
    kappa_ar_bgk = cp_ar * mu_ar_bgk
    print(f"    Ar (d=0.34nm): cp={cp_ar:.1f} J/(kg K), mu_ce={mu_ar_ce:.3e}, mu_bgk={mu_ar_bgk:.3e}, kappa_ce={kappa_ar_ce:.4f}, kappa_bgk={kappa_ar_bgk:.4f}")

    # ヘリウム (演習 A2 用: m_He = 6.64e-27 kg, d_He = 2.2e-10 m or 2.6e-10 m -- 第9章 A2 と合わせて 2.6e-10 m にする!)
    m_he = 6.64e-27
    d_he = 2.6e-10
    n_he = p_atm / (kB * T)
    lam_he = 1.0 / (np.sqrt(2.0) * np.pi * d_he ** 2 * n_he)
    vavg_he = np.sqrt(8.0 * kB * T / (np.pi * m_he))
    tau_he = lam_he / vavg_he
    mu_he_bgk = n_he * kB * T * tau_he
    mu_he_ce = mu_ce_hs(T, m_he, d_he)
    cp_he = 2.5 * kB / m_he
    kappa_he_bgk = cp_he * mu_he_bgk
    print(f"    He (d=0.26nm): lam={lam_he:.3e}, tau={tau_he:.3e}, mu_bgk={mu_he_bgk:.3e}, mu_ce={mu_he_ce:.3e}, cp={cp_he:.1f}, kappa_bgk={kappa_he_bgk:.4f}")
    # 実測値は He 300 K で mu ~ 1.99e-5 Pa.s, kappa ~ 0.152 W/(m K)
    # もし d_He = 2.2e-10 m なら
    mu_he_ce_22 = mu_ce_hs(T, m_he, 2.2e-10)
    print(f"    He (d=0.22nm): mu_ce={mu_he_ce_22:.3e}")

    # 本文・解答に印字した値を、許容差つきで照合する
    def close(val, printed, rel, name):
        assert abs(val - printed) <= rel * abs(printed), (name, val, printed)

    # 例題 10.1（λ = 6.8e-8 m）と演習 A1
    lam0 = 6.8e-8
    close(lam_air, lam0, 0.01, "lambda_air")
    close(lam0 / 1.0, 6.8e-8, 1e-12, "Kn L=1m")
    close(lam0 / 1.0e-6, 0.068, 1e-9, "Kn L=1um")
    close(lam0 * 1e5 / 0.10, 0.068, 1e-9, "Kn p=1Pa")
    close(lam0 * 1e7 / 0.10, 6.8, 1e-9, "Kn p=1e-2Pa")
    close(lam0 / 5.0e-6, 0.0136, 1e-9, "A1(1)")
    close(lam0 * (1e5 / 10.0) / 0.20, 3.4e-3, 1e-9, "A1(2)")
    close(lam0 * (1e5 / 0.050) / 0.20, 0.68, 1e-9, "A1(3)")
    # 例題 10.2
    close(mu_air_bgk, 1.45e-5, 0.005, "mu air BGK")
    close(mu_air_ce, 1.82e-5, 0.005, "mu air HS")
    close(cp_ar, 520.0, 0.002, "cp Ar")
    close(np.sqrt(m_ar * kB * T / np.pi) / d_ar**2, 8.09e-5, 0.002, "Ar scale")
    close(mu_ar_bgk, 2.02e-5, 0.005, "mu Ar BGK")
    close(mu_ar_ce, 2.53e-5, 0.005, "mu Ar HS")
    close(kappa_ar_bgk, 0.0105, 0.005, "kappa Ar BGK")
    close(kappa_ar_ce, 0.0197, 0.005, "kappa Ar HS")
    close(kappa_ar_ce / kappa_ar_bgk, 1.875, 1e-12, "kappa ratio")
    # 演習 A2
    mu_he_b = mu_ce_hs(T, m_he, d_he) * 4.0 / 5.0
    close(mu_he_bgk, mu_he_b, 1e-12, "He BGK = 4/5 HS")
    close(np.sqrt(m_he * kB * T / np.pi), 2.96e-24, 0.002, "He sqrt")
    close(mu_he_bgk, 1.09e-5, 0.005, "mu He BGK")
    close(mu_he_ce, 1.37e-5, 0.005, "mu He HS")
    close(cp_he, 5.20e3, 0.002, "cp He")
    close(kappa_he_bgk, 0.0568, 0.002, "kappa He")
    # 演習 A3
    close(1.01e3 * 1.85e-5 / 0.0262, 0.713, 0.001, "A3 Pr")
    print("[OK] (4) Maxwell prediction & physical numbers (printed values asserted)")


def check_5_shear_wave_expansion():
    """(5) 演習 C1: 線形化BGKずれ波の固有値展開 Gamma(alpha) = alpha^2 - alpha^4 + O(alpha^6)."""
    def exact_gamma(alpha):
        def res(g):
            a = 1.0 - g
            z = 1j * a / (np.sqrt(2.0) * alpha)
            return float(((np.sqrt(np.pi / 2.0) / alpha) * wofz(z)).real - 1.0)
        from scipy.optimize import brentq
        return brentq(res, 1e-12, 1.0 - 1e-12, xtol=1e-14)

    for alpha in [0.01, 0.02, 0.05]:
        g = exact_gamma(alpha)
        approx2 = alpha ** 2
        approx4 = alpha ** 2 - alpha ** 4
        err2 = abs(g - approx2)
        err4 = abs(g - approx4)
        # 係数 -1 の確認: (g - alpha^2) / alpha^4 -> -1 (alpha -> 0)
        # 念のため alpha^6 の係数も確認しよう!
        c4 = (g - alpha ** 2) / (alpha ** 4)
        print(f"    alpha={alpha:.2f}: g={g:.10e}, (g-a^2)/a^4={c4:.6f}, err4/a^6={(g-approx4)/alpha**6:.4f}")
        assert abs(c4 - (-1.0)) < 0.05, c4
    # 注意: (1 - gamma + i alpha xi)^{-1} の展開:
    # 1/(1 - g + i a xi) = 1/(1-g) * [1 - (i a xi)/(1-g) - a^2 xi^2/(1-g)^2 + ... + a^4 xi^4/(1-g)^4 + ...]
    # 期待値: 1/(1-g) - a^2/(1-g)^3 + 3 a^4/(1-g)^5 + O(a^6) = 1
    # g = c2 a^2 + c4 a^4 を代入:
    # 1 + g + g^2 - a^2(1 + 3g) + 3 a^4 = 1
    # a^2: c2 - 1 = 0 => c2 = 1
    # a^4: c4 + c2^2 - 3 c2 + 3 = 0 => c4 + 1 - 3 + 3 = 0 => c4 = -1 !
    print("[OK] (5) shear wave perturbation Gamma = alpha^2 - alpha^4 + O(alpha^6)")


def check_6_exercise_b3():
    """(6) 演習 B3: 1次元熱伝導・クエット流れでの f_1 の負値領域."""
    # f = M (1 + phi_1) が負になる条件の確認
    # 単純せん断流れ: phi_1 = -s * xi_x * xi_y (s = tau * du_y / dx > 0)
    # 境界 xi_x = xi_y = r で phi_1 = -s r^2 < -1 <=> r > 1/sqrt(s)
    s = 0.04
    r_crit = 1.0 / np.sqrt(s)
    assert abs(r_crit - 5.0) < 1e-14
    # 温度勾配のみ: phi_1 = -g_T * (xi_x^2 / 2 - 5/2) * xi_x (g_T = tau * v_th * d log T / dx > 0)
    # xi_x = 0, +-sqrt(5) で 0
    g_T = 0.01
    for r in [0.0, np.sqrt(5.0), -np.sqrt(5.0)]:
        val = -g_T * (0.5 * r ** 2 - 2.5) * r
        assert abs(val) < 1e-14
    # xi_x = 1 のとき: -(0.5 - 2.5)*1 = +2 g_T > 0; xi_x = 3 のとき: -(4.5 - 2.5)*3 = -6 g_T < 0
    # 大きな正の xi_x では phi_1 ~ -0.5 g_T xi_x^3 -> -inf なので必ず負になる（g_T=0.01, xi_x=7 で 1 - 1.54 = -0.54 < 0）
    assert 1.0 - g_T * (0.5 * 6.0 ** 2 - 2.5) * 6.0 > 0.0
    assert 1.0 - g_T * (0.5 * 7.0 ** 2 - 2.5) * 7.0 < 0.0
    print("[OK] (6) exercise B3 positivity violation checks")


def check_7_shear_quadrature():
    """(7) 表10.3 と本文の N_q = 160 の値、演習 B4 の比と次数を独立に計算して照合.

    行列 A の固有値問題を、固有値の満たす式 1 = sum_a w_a / (1 - Gamma + i alpha xi_a)
    と同じ行列を別に組んで解く（sim_ch10.py は読み込まない）。
    """
    def min_rate(alpha, nq):
        z, om = hermgauss(nq)
        xi = np.sqrt(2.0) * z
        w = om / np.sqrt(np.pi)
        # sqrt(w) による相似変換（固有値は変わらない）
        A = np.outer(np.sqrt(w), np.sqrt(w)) - np.diag(1.0 + 1j * alpha * xi)
        return float(np.min(-np.linalg.eigvals(A).real))

    for alpha, vals in ((1.0, (0.729, 0.723, 0.699)), (2.0, (0.794, 0.848, 0.890))):
        for nq, printed in zip((40, 80, 160), vals):
            g = min_rate(alpha, nq)
            assert abs(g - printed) < 6e-4, (alpha, nq, g, printed)

    e = [abs(min_rate(a, 80) - a**2) / a**2 for a in (0.05, 0.1, 0.2)]
    assert abs(e[0] - 0.00248) < 1e-5 and abs(e[1] - 0.00963) < 1e-5 and abs(e[2] - 0.03488) < 1e-5, e
    r1, r2 = e[1] / e[0], e[2] / e[1]
    assert abs(r1 - 3.88) < 0.01 and abs(r2 - 3.62) < 0.01, (r1, r2)
    assert abs(np.log2(r1) - 1.96) < 0.01 and abs(np.log2(r2) - 1.86) < 0.01
    print("[OK] (7) shear-wave values (N_q = 40, 80, 160) and exercise B4 ratios")


def check_8_fluid_modes():
    """(8) 演習 D1: 線形化 NSF の3モードの減衰率（mu = p tau, v_th = tau = 1）."""
    k = 1e-3
    gam = 5.0 / 3.0
    for pr in (1.0, 2.0 / 3.0):
        chi = 1.0 / pr
        # 変数 (rho'/rho, i k u, T'/T)
        A = np.array([
            [0.0, -1.0, 0.0],
            [k**2, -(4.0 / 3.0) * k**2, k**2],
            [0.0, -(gam - 1.0), -gam * chi * k**2],
        ])
        ev = np.linalg.eigvals(A)
        thermal = ev[np.argmin(np.abs(ev.imag))]
        sound = ev[np.argmax(ev.imag)]
        assert abs(-thermal.real / k**2 - 1.0 / pr) < 1e-4, (pr, thermal)
        assert abs(-sound.real / k**2 - 0.5 * (4.0 / 3.0 + 2.0 / (3.0 * pr))) < 1e-4, (pr, sound)
    print("[OK] (8) exercise D1 fluid-mode damping rates")


def check_9_c1_real_roots():
    """(9) 演習 C1(3): 実の解は alpha < alpha_c で 0 < Gamma < 1 だけ."""
    def F(eps, alpha):
        f = lambda x: eps / (eps**2 + (alpha * x) ** 2) * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
        return 2.0 * integrate.quad(f, 0.0, np.inf, limit=200)[0]

    for alpha in (0.3, 1.0, 2.0):
        assert F(1.0, alpha) < 1.0 and F(3.0, alpha) < F(1.0, alpha)
        assert F(-0.5, alpha) < 0.0
        assert abs(F(1e-4, alpha) - np.sqrt(np.pi / 2.0) / alpha) < 1e-2 / alpha**2
    print("[OK] (9) exercise C1(3) sign and bound checks")


def main():
    check_1_gaussian_moments()
    check_2_f1_solvability_and_euler()
    check_3_transport_coefficients_and_prandtl()
    check_4_maxwell_prediction_and_examples()
    check_5_shear_wave_expansion()
    check_6_exercise_b3()
    check_7_shear_quadrature()
    check_8_fluid_modes()
    check_9_c1_real_roots()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
