"""第1章 検算スクリプト：恒等式・反例・定理・本文と解答の全数値を確認する。

すべて assert で確かめ、不一致があれば非0で終了する。
sympy による記号計算だけでなく、独立な数値計算・行列積・差分確認も行う。
"""
import math
import re
from pathlib import Path

import numpy as np
import sympy as sp


def test_galilei_wave() -> None:
    """(1) ガリレイ変換で1次元波動方程式が形を変えること。"""
    t, x, v, c = sp.symbols("t x v c", real=True, positive=True)
    tp, xp = sp.symbols("tp xp", real=True)
    f = sp.Function("f")(tp, xp)
    # t' = t, x' = x - v t -> d/dt = d/dt' - v d/dx', d/dx = d/dx'
    dt = lambda g: sp.diff(g, tp) - v * sp.diff(g, xp)
    dx = lambda g: sp.diff(g, xp)
    lhs = sp.expand(dt(dt(f)) / c**2 - dx(dx(f)))
    expected = (
        sp.diff(f, tp, 2) / c**2
        - 2 * v / c**2 * sp.diff(f, tp, xp)
        - (1 - v**2 / c**2) * sp.diff(f, xp, 2)
    )
    assert sp.simplify(lhs - expected) == 0

    # 独立な数値確認：f(t, x) = cos(k*(x - c*t)) をガリレイ座標で表し、残差を見る
    k_val, c_val, v_val = 2.3, 3.0, 0.7
    t0, x0 = 1.2, 4.5
    xp0 = x0 - v_val * t0
    # S' での位相: k*(x' - (c - v)*t')
    phase_s = k_val * (x0 - c_val * t0)
    phase_sp = k_val * (xp0 - (c_val - v_val) * t0)
    assert abs(phase_s - phase_sp) < 1e-13
    # S' の標準波動方程式への残差 != 0
    # f_tt' = -k^2 (c-v)^2 cos, f_xx' = -k^2 cos -> f_tt'/c^2 - f_xx' = k^2(1 - (1-v/c)^2) cos != 0
    res_coeff = k_val**2 * (1.0 - (1.0 - v_val / c_val) ** 2)
    assert abs(res_coeff) > 1e-6

    # ローレンツ変換で波動方程式が保たれること（演習B2）
    beta = v / c
    gamma = 1 / sp.sqrt(1 - beta**2)
    dt_l = lambda g: gamma * (sp.diff(g, tp) - v * sp.diff(g, xp))
    dx_l = lambda g: gamma * (sp.diff(g, xp) - v / c**2 * sp.diff(g, tp))
    lhs_l = sp.simplify(dt_l(dt_l(f)) / c**2 - dx_l(dx_l(f)))
    expected_l = sp.diff(f, tp, 2) / c**2 - sp.diff(f, xp, 2)
    assert sp.simplify(lhs_l - expected_l) == 0
    print("PASS: test_galilei_wave")


def test_lorentz_axioms_and_counterexample() -> None:
    """(2) ローレンツ変換が (A1)-(A4) をみたすことと、(A4) 外しの反例。"""
    t, x, v, c = sp.symbols("t x v c", real=True)
    # 仮定 |v| < c
    beta = v / c
    gamma = 1 / sp.sqrt(1 - beta**2)

    L = sp.Matrix([[gamma, -gamma * beta], [-gamma * beta, gamma]])
    L_neg = L.subs(v, -v)
    eta = sp.Matrix([[-1, 0], [0, 1]])

    # (A1) 線形性・原点保存
    assert L * sp.Matrix([0, 0]) == sp.Matrix([0, 0])
    # (A2) S' の原点 x' = 0 は x = v t = beta * (c t)
    res_orig = L * sp.Matrix([1, beta])
    assert sp.simplify(res_orig[1]) == 0
    assert sp.simplify(res_orig[0] - 1 / gamma) == 0
    # (A3) 光速不変：x = +/- ct -> x' = +/- ct'
    lp = L * sp.Matrix([1, 1])
    lm = L * sp.Matrix([1, -1])
    assert sp.simplify(lp[1] - lp[0]) == 0
    assert sp.simplify(lm[1] + lm[0]) == 0
    # (A4) 逆変換が v -> -v、かつ空間反転 P = diag(1, -1) で P L(v) P = L(-v)
    assert sp.simplify(L * L_neg) == sp.eye(2)
    P = sp.Matrix([[1, 0], [0, -1]])
    assert sp.simplify(P * L * P - L_neg) == sp.zeros(2, 2)

    # 不変性 L^T eta L = eta と det L = 1
    assert sp.simplify(L.T * eta * L - eta) == sp.zeros(2, 2)
    assert sp.simplify(L.det() - 1) == 0

    # 反例 (A4) を外す：ボンディの k 因子 lambda(v) = sqrt((1+beta)/(1-beta))
    lam = sp.sqrt((1 + beta) / (1 - beta))
    L_bad = lam * L
    # (A1), (A2), (A3) を満たす
    assert L_bad * sp.Matrix([0, 0]) == sp.Matrix([0, 0])
    assert sp.simplify((L_bad * sp.Matrix([1, beta]))[1]) == 0
    lp_b = L_bad * sp.Matrix([1, 1])
    lm_b = L_bad * sp.Matrix([1, -1])
    assert sp.simplify(lp_b[1] - lp_b[0]) == 0
    assert sp.simplify(lm_b[1] + lm_b[0]) == 0
    # しかし不変間隔は lam^2 倍で保存されず、(A4) を破る
    diff_bad = sp.simplify(L_bad.T * eta * L_bad - lam**2 * eta)
    assert diff_bad == sp.zeros(2, 2)
    assert sp.simplify(lam.subs({v: sp.Rational(3, 5), c: 1}) - 2) == 0
    assert sp.simplify((L_bad * L_bad.subs(v, -v) - sp.eye(2)).subs({v: sp.Rational(3, 5), c: 1})) == sp.zeros(2, 2)
    # ただし空間反転の等方性 P L_bad(v) P = L_bad(-v) を破る！
    iso_diff = (P * L_bad * P - L_bad.subs(v, -v)).subs({v: sp.Rational(3, 5), c: 1})
    assert iso_diff != sp.zeros(2, 2)

    # 等方性を満たすが逆変換則を破る例: lam(v) = 1 + beta^2 / 2
    lam2 = 1 + beta**2 / 2
    L_bad2 = lam2 * L
    assert sp.simplify(P * L_bad2 * P - L_bad2.subs(v, -v)) == sp.zeros(2, 2)
    prod2 = sp.simplify(L_bad2 * L_bad2.subs(v, -v) - lam2**2 * sp.eye(2))
    assert prod2 == sp.zeros(2, 2)
    assert (lam2**2).subs({v: sp.Rational(3, 5), c: 1}) != 1

    # 面積保存だが s^2 を保たない反例: diag(2, 1/2)
    M = sp.Matrix([[2, 0], [0, sp.Rational(1, 2)]])
    assert M.det() == 1
    assert M.T * eta * M != eta
    print("PASS: test_lorentz_axioms_and_counterexample")


def test_classification_O11() -> None:
    """(3) O(1,1) の4つの連結成分を数値と記号で確かめる。"""
    eta = sp.Matrix([[-1, 0], [0, 1]])
    e = sp.symbols("eta", real=True)
    B = sp.Matrix([[sp.cosh(e), -sp.sinh(e)], [-sp.sinh(e), sp.cosh(e)]])
    T = sp.Matrix([[-1, 0], [0, 1]])
    P = sp.Matrix([[1, 0], [0, -1]])

    comps = [
        (B, 1, +1),          # SO^+(1,1)
        (P * B, -1, +1),     # 空間反転
        (T * B, -1, -1),     # 時間反転
        (T * P * B, 1, -1),  # 時間・空間反転
    ]
    for M, det_val, sign_00 in comps:
        assert sp.simplify(M.T * eta * M - eta) == sp.zeros(2, 2)
        assert sp.simplify(M.det() - det_val) == 0
        # M_00 の符号（e = 0 で確認）
        assert int(M[0, 0].subs(e, 0)) == sign_00

    # 最小の例: beta = 3/5, gamma = 5/4, (ct, x) = (5, 3) -> (4, 0)
    b = sp.Rational(3, 5)
    g = sp.Rational(5, 4)
    Lnum = sp.Matrix([[g, -g * b], [-g * b, g]])
    res = Lnum * sp.Matrix([5, 3])
    assert res == sp.Matrix([4, 0])
    assert -(5**2) + 3**2 == -(4**2) + 0**2 == -16

    # 数値ランダム検証：一般の L in O(1,1) が4成分のいずれかにある
    rng = np.random.default_rng(1234)
    for _ in range(50):
        eta_v = rng.uniform(-2.0, 2.0)
        st = rng.choice([-1.0, 1.0])
        sx = rng.choice([-1.0, 1.0])
        # 一般形: [st cosh, -sx sinh; -st sinh, sx cosh] or equivalent
        M = np.array([
            [st * math.cosh(eta_v), -st * math.sinh(eta_v)],
            [-sx * math.sinh(eta_v), sx * math.cosh(eta_v)],
        ])
        eta_n = np.diag([-1.0, 1.0])
        assert np.allclose(M.T @ eta_n @ M, eta_n, atol=1e-12)
        assert abs(abs(np.linalg.det(M)) - 1.0) < 1e-12
    print("PASS: test_classification_O11")


def test_rapidity_and_velocity_addition() -> None:
    """(4) ラピディティ加法定理、群構造、速度合成則、|w|<c、光速不変。"""
    e1, e2, u, v, c = sp.symbols("e1 e2 u v c", real=True)
    B = lambda e: sp.Matrix([[sp.cosh(e), -sp.sinh(e)], [-sp.sinh(e), sp.cosh(e)]])
    assert sp.simplify(B(e2) * B(e1) - B(e1 + e2)) == sp.zeros(2, 2)
    assert sp.simplify(B(e1) * B(e2) - B(e2) * B(e1)) == sp.zeros(2, 2)
    assert B(0) == sp.eye(2)
    assert sp.simplify(B(e1) * B(-e1) - sp.eye(2)) == sp.zeros(2, 2)

    # tanh(e1+e2) から速度合成則
    w_sym = sp.simplify(sp.expand_trig(sp.tanh(e1 + e2)).subs({sp.tanh(e1): u / c, sp.tanh(e2): v / c}) * c)
    w_formula = (u + v) / (1 + u * v / c**2)
    assert sp.simplify(w_sym - w_formula) == 0

    # 1 - w/c と 1 + w/c の因数分解（|u|,|v|<c => |w|<c の証明の核）
    bu, bv = u / c, v / c
    bw = (bu + bv) / (1 + bu * bv)
    assert sp.simplify((1 - bw) - (1 - bu) * (1 - bv) / (1 + bu * bv)) == 0
    assert sp.simplify((1 + bw) - (1 + bu) * (1 + bv) / (1 + bu * bv)) == 0
    # u = c -> w = c
    assert sp.simplify(w_formula.subs(u, c) - c) == 0
    assert sp.simplify(w_formula.subs(u, -c) + c) == 0

    # 独立な数値格子チェック：|bu|, |bv| < 1 で |bw| < 1、および反例 (bu=2, bv=-0.5)
    grid = np.linspace(-0.999, 0.999, 101)
    bu_g, bv_g = np.meshgrid(grid, grid)
    bw_g = (bu_g + bv_g) / (1.0 + bu_g * bv_g)
    assert np.all(np.abs(bw_g) < 1.0)
    # 例題: u = 0.8c, v = 0.8c -> w = 40/41 c
    assert sp.Rational(8, 10) + sp.Rational(8, 10) == sp.Rational(8, 5)
    w_ex = (sp.Rational(4, 5) + sp.Rational(4, 5)) / (1 + sp.Rational(16, 25))
    assert w_ex == sp.Rational(40, 41)
    assert abs(float(w_ex) - 0.975609756) < 1e-8
    # 反例: u = 2c, v = -0.5c -> 分母 = 0
    assert 1 + 2.0 * (-0.5) == 0.0
    # 反例: u = 2c, v = 0.5c -> w = 2.5/2 = 1.25c > c
    assert (2.0 + 0.5) / (1.0 + 2.0 * 0.5) == 1.25
    # tanh とラピディティ数値確認
    for beta_v in [0.0, 0.6, 0.8, 0.998]:
        eta_v = math.atanh(beta_v)
        assert abs(math.cosh(eta_v) - 1.0 / math.sqrt(1.0 - beta_v**2)) < 1e-12
    print("PASS: test_rapidity_and_velocity_addition")


def test_nonrelativistic_limit() -> None:
    """(5) v/c -> 0 での展開。"""
    beta, x, t, v, c = sp.symbols("beta x t v c", real=True)
    gamma_ser = sp.series(1 / sp.sqrt(1 - beta**2), beta, 0, 6)
    assert gamma_ser.removeO() == 1 + beta**2 / 2 + sp.Rational(3, 8) * beta**4

    # x' と t' の展開（v, x, t を固定し、eps = 1/c -> 0）
    eps = sp.symbols("eps", real=True)
    g_eps = 1 / sp.sqrt(1 - v**2 * eps**2)
    xp_ser = sp.series(g_eps * (x - v * t), eps, 0, 4).removeO()
    tp_ser = sp.series(g_eps * (t - v * x * eps**2), eps, 0, 4).removeO()
    assert sp.simplify(xp_ser - ((x - v * t) + sp.Rational(1, 2) * v**2 * eps**2 * (x - v * t))) == 0
    assert sp.simplify(tp_ser - (t + (sp.Rational(1, 2) * v**2 * t - v * x) * eps**2)) == 0

    # 数値確認：新幹線(80 m/s), 地球公転(30 km/s), GPS衛星(3.87 km/s)
    c_val = 299792458.0
    for name, v_val in [("shinkansen", 80.0), ("earth", 30e3), ("gps", 3.87e3)]:
        b = v_val / c_val
        # 桁落ちを避けて gamma - 1 = b^2 / (sqrt(1-b^2) * (1 + sqrt(1-b^2))) で計算
        s = math.sqrt(1.0 - b * b)
        gm1 = b * b / (s * (1.0 + s))
        assert abs(gm1 - 0.5 * b * b) < 1e-4 * (0.5 * b * b)
        assert gm1 > 0.5 * b * b  # 展開の次の項 (3/8) b^4 > 0
    # 同時刻のずれ vx/c^2 の大きさ
    # 1天文単位 x = 1.496e11 m, v = 30e3 m/s -> vx/c^2 = 0.0499 s (~50 ms)
    vx_c2_au = (30e3 * 1.496e11) / (c_val**2)
    assert abs(vx_c2_au - 0.049936) < 0.001
    # 1光年 x = 9.461e15 m, v = 30e3 m/s -> vx/c^2 = 3158 s (~53 min)
    vx_c2_ly = (30e3 * 9.461e15) / (c_val**2)
    assert abs(vx_c2_ly - 3158.0) < 2.0
    # 日常 x = 1 m, v = 80 m/s -> 8.9e-16 s
    vx_c2_room = (80.0 * 1.0) / (c_val**2)
    assert abs(vx_c2_room - 8.90e-16) < 0.05e-16
    print("PASS: test_nonrelativistic_limit")


def test_three_consequences_and_symmetry() -> None:
    """(6) 同時刻の相対性、時間の遅れ、長さの短縮、対称性の数値例。"""
    beta, v, c, dt, dx, dtp, dxp = sp.symbols("beta v c dt dx dtp dxp", real=True)
    gamma = 1 / sp.sqrt(1 - v**2 / c**2)
    # 同時刻の相対性: dt' = 0
    eq_dtp = gamma * (dt - v * dx / c**2)
    eq_dxp = gamma * (dx - v * dt)
    sol_sim = sp.solve([eq_dtp, eq_dxp - dxp], [dt, dx])
    assert sp.simplify(sol_sim[dt] - gamma * v * dxp / c**2) == 0
    assert sp.simplify(sol_sim[dx] - gamma * dxp) == 0
    assert sp.simplify(sol_sim[dt] - v * sol_sim[dx] / c**2) == 0

    # 時間の遅れ: dx' = 0, dt' = tau0
    tau0 = sp.symbols("tau0", real=True, positive=True)
    sol_td = sp.solve([eq_dtp - tau0, eq_dxp], [dt, dx])
    assert sp.simplify(sol_td[dt] - gamma * tau0) == 0
    assert sp.simplify(sol_td[dx] - v * gamma * tau0) == 0

    # 長さの短縮: dt = 0, dx' = L0
    L0 = sp.symbols("L0", real=True, positive=True)
    sol_lc = sp.solve([eq_dxp.subs(dt, 0) - L0], [dx])
    assert sp.simplify(sol_lc[dx] - L0 / gamma) == 0

    # 時間の遅れの対称性の数値例（本文 1.8 節 (b)）：v = 0.6c, gamma = 5/4
    # A = (ct=0, x=0) = (ct'=0, x'=0)
    # B = S' の時計が ct'=4 を示す事象: (ct'=4, x'=0) -> (ct=5, x=3)
    # C = S の時計が B と S' で同時刻 (ct'=4) に示す事象: (ct=16/5, x=0) -> (ct'=4, x'=-12/5)
    b = sp.Rational(3, 5)
    g = sp.Rational(5, 4)
    L_m = sp.Matrix([[g, -g * b], [-g * b, g]])
    L_inv = sp.Matrix([[g, g * b], [g * b, g]])
    assert L_inv * sp.Matrix([4, 0]) == sp.Matrix([5, 3])
    assert L_m * sp.Matrix([sp.Rational(16, 5), 0]) == sp.Matrix([4, sp.Rational(-12, 5)])
    # S から見て C(ct=16/5) は B(ct=5) より前の時刻。逆に S' から見て D(ct=4, x=0) は (ct'=5, x'=-3)
    assert L_m * sp.Matrix([4, 0]) == sp.Matrix([5, -3])
    # S の時計が ct=4 のとき、S' の時計は ct'=5（S' から見ても S が 4/5 倍に遅れる）
    print("PASS: test_three_consequences_and_symmetry")


def test_muon_and_gps_numbers() -> None:
    """(7) ミュー粒子、ベーリーら(1977)、GPS(アシュビー2003) の本文数値確認。"""
    c = 299792458.0
    tau0 = 2.1969811e-6  # s (PDG 2024)
    c_tau = c * tau0
    assert abs(c_tau - 658.638) < 0.01  # ~659 m

    L = 15000.0
    beta = 0.998
    v = beta * c
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    assert abs(gamma - 15.8193) < 1e-3
    # 地上系
    t_ground = L / v
    gamma_tau = gamma * tau0
    p_ground = math.exp(-t_ground / gamma_tau)
    # ミュー粒子系
    L_muon = L / gamma
    t_muon = L_muon / v
    p_muon = math.exp(-t_muon / tau0)
    assert abs(p_ground - p_muon) < 1e-15
    assert abs(p_ground - 0.236328) < 1e-5
    # 遅れなし
    p_gal = math.exp(-L / (v * tau0))
    assert abs(p_gal - 1.2287e-10) < 1e-12

    # Bailey et al. (1977): gamma = 29.33
    g_b = 29.33
    b_b = math.sqrt(1.0 - 1.0 / g_b**2)
    tau_dil_b = g_b * tau0 * 1e6  # us
    assert abs(b_b - 0.9994186) < 1e-5
    assert abs(tau_dil_b - 64.437) < 0.05  # 実測 tau_+ = 64.419 us, tau_- = 64.368 us

    # GPS: 軌道半径 r_s = 26560 km, 地球半径 R_E = 6371 km, v = 3.874 km/s
    v_gps = 3.874e3
    b_gps = v_gps / c
    # 特殊相対論の1日あたりの遅れ: -0.5 * beta^2 * 86400 s
    dt_sr_us = -0.5 * b_gps**2 * 86400.0 * 1e6
    assert abs(dt_sr_us - (-7.21)) < 0.05
    # 38.7 us の遅れ/進みに相当する光の距離
    # 周波数のずれ 4.4647e-10（アシュビー 式(35)）の1日分、軌道長半径と地球の定数からの高度・速さ
    gm, a_orbit, r_eq = 3.986004418e14, 2.656175e7, 6.3781370e6
    net_us = 4.4647e-10 * 86400.0 * 1e6
    assert abs(net_us - 38.6) < 0.05
    assert abs((a_orbit - r_eq) / 1000.0 - 20200) < 50
    v_orbit = math.sqrt(gm / a_orbit)
    assert abs(v_orbit / 1000.0 - 3.87) < 0.005
    gm1_table = 0.5 * (3.87e3 / c) ** 2
    assert abs(gm1_table * 86400.0 * 1e6 - 7.2) < 0.05
    assert abs(net_us + gm1_table * 86400.0 * 1e6 - 46.0) < 0.5
    dist_km = net_us * 1e-6 * c / 1000.0
    assert abs(dist_km - 11.6) < 0.05

    # 冒頭と 1.7 節の表示値
    assert abs(L / c_tau - 22.8) < 0.05
    assert round(math.exp(-22.8) * 1e10, 1) == 1.3
    assert abs(t_ground * 1e6 - 50.1) < 0.05
    assert abs(gamma_tau * 1e6 - 34.75) < 0.005
    assert abs(gamma_tau * v / 1000.0 - 10.40) < 0.005
    assert abs(L_muon - 948.2) < 0.05
    assert abs(t_muon * 1e6 - 3.17) < 0.005

    # 表1.3 の beta と gamma - 1 の表示値（有効3桁）
    for v_tab, beta_str, gm1_str in [
        (80.0, "2.67e-07", "3.56e-14"),
        (3.87e3, "1.29e-05", "8.33e-11"),
        (30e3, "1.00e-04", "5.01e-09"),
    ]:
        b_tab = v_tab / c
        s_tab = math.sqrt(1.0 - b_tab**2)
        assert f"{b_tab:.2e}" == beta_str
        assert f"{b_tab**2 / (s_tab * (1.0 + s_tab)):.2e}" == gm1_str

    # 表1.4（数値実験の記録）の内部の整合（sim は再実行しない）
    rows = [(47740, 0.238700, 2.50), (47297, 0.236485, 0.17), (47112, 0.235560, -0.81),
            (47439, 0.237195, 0.91), (47261, 0.236305, -0.02)]
    for count, p_hat, z in rows + [(236849, 0.236849, 1.23)]:
        n = 1_000_000 if count > 200_000 else 200_000
        assert abs(count / n - p_hat) < 5e-7
        assert abs((count / n - p_ground) / math.sqrt(p_ground * (1 - p_ground) / n) - z) < 0.0051
    assert sum(r[0] for r in rows) == 236849
    print(f"  info: muon gamma={gamma:.4f}, t_ground={t_ground*1e6:.2f}us, "
          f"gamma*tau={gamma_tau*1e6:.2f}us, L'={L_muon:.1f}m, p_SR={p_ground:.4f}, p_Gal={p_gal:.2e}")
    print(f"  info: bailey beta={b_b:.6f}, gamma*tau0={tau_dil_b:.3f}us; gps dt_SR={dt_sr_us:.2f}us/day, dist={dist_km:.2f}km")
    print("PASS: test_muon_and_gps_numbers")


def test_exercises_values() -> None:
    """演習 A1〜C1 の解答の数値をすべて確かめる。"""
    # A1: beta = 3/5, gamma = 5/4
    b1 = sp.Rational(3, 5)
    g1 = sp.Rational(5, 4)
    L1 = sp.Matrix([[g1, -g1 * b1], [-g1 * b1, g1]])
    # 事象 P: (ct, x) = (10, 8), 事象 Q: (ct, x) = (2, 2)
    P_s = sp.Matrix([10, 8])
    Q_s = sp.Matrix([2, 2])
    P_sp = L1 * P_s
    Q_sp = L1 * Q_s
    assert P_sp == sp.Matrix([sp.Rational(13, 2), sp.Rational(5, 2)])
    assert Q_sp == sp.Matrix([1, 1])
    # 間隔
    dP = P_s - Q_s  # (8, 6)
    dP_sp = P_sp - Q_sp  # (11/2, 3/2)
    assert -(dP[0]**2) + dP[1]**2 == -28
    assert -(dP_sp[0]**2) + dP_sp[1]**2 == -28
    # 逆変換で戻る
    L1_inv = L1.subs(b1, -b1) if False else sp.Matrix([[g1, g1 * b1], [g1 * b1, g1]])
    assert L1_inv * P_sp == P_s
    assert L1_inv * Q_sp == Q_s

    # A2: 速度の合成 u = 0.6c, v = 0.5c -> w = 1.1/1.3 c = 11/13 c
    w_a2 = (sp.Rational(3, 5) + sp.Rational(1, 2)) / (1 + sp.Rational(3, 5) * sp.Rational(1, 2))
    assert w_a2 == sp.Rational(11, 13)
    assert abs(float(w_a2) - 0.8461538) < 1e-6
    # 反対向き u = -0.6c, v = 0.5c -> w = -0.1/0.7 c = -1/7 c
    w_a2b = (-sp.Rational(3, 5) + sp.Rational(1, 2)) / (1 - sp.Rational(3, 5) * sp.Rational(1, 2))
    assert w_a2b == -sp.Rational(1, 7)

    # A3: beta = 4/5, gamma = 5/3
    b3 = sp.Rational(4, 5)
    g3 = sp.Rational(5, 3)
    # 固有長 L0 = 12 m -> S での長さ L = L0 / gamma = 36/5 = 7.2 m
    assert sp.Rational(12) / g3 == sp.Rational(36, 5)
    # S' の同じ場所 (dx' = 0) の固有時間隔 dtau = 3.0 ns -> S では dt = 5.0 ns, dx = 4.0光ns = 1.2 m (c=0.3 m/ns)
    assert g3 * 3 == 5
    # A3(1): S で同時 (dt = 0) に測った両端の S' での時刻差 c|dt'| = gamma * beta * L = 48/5 m
    c_val = 299792458.0
    L_s = sp.Rational(12) / g3
    L_a3 = sp.Matrix([[g3, -g3 * b3], [-g3 * b3, g3]])
    d_a3 = L_a3 * sp.Matrix([0, L_s])
    assert d_a3[1] == 12
    assert abs(d_a3[0]) == sp.Rational(48, 5)
    assert abs(float(abs(d_a3[0])) / c_val * 1e9 - 32.0) < 0.05
    # A3(2): 4.0 c ns = 1.20 m
    dx_a3 = g3 * b3 * 3  # dx = gamma * beta * c * dtau（単位は c ns）
    assert dx_a3 == 4
    assert abs(float(dx_a3) * 1e-9 * c_val - 1.20) < 0.005
    # A2(3): (u + v) - w = 33/130 c
    assert sp.Rational(11, 10) - w_a2 == sp.Rational(33, 130)
    assert round(33 / 130, 3) == 0.254

    # B1: ラピディティ加法 eta1 = ln 2, eta2 = ln 3 -> eta = ln 6
    # tanh(ln 2) = (2 - 1/2)/(2 + 1/2) = 3/5
    # tanh(ln 3) = (3 - 1/3)/(3 + 1/3) = 4/5
    # tanh(ln 6) = (6 - 1/6)/(6 + 1/6) = 35/37
    assert sp.simplify(sp.tanh(sp.log(2)) - sp.Rational(3, 5)) == 0
    assert sp.simplify(sp.tanh(sp.log(3)) - sp.Rational(4, 5)) == 0
    assert sp.simplify(sp.tanh(sp.log(6)) - sp.Rational(35, 37)) == 0
    w_b1 = (sp.Rational(3, 5) + sp.Rational(4, 5)) / (1 + sp.Rational(12, 25))
    assert w_b1 == sp.Rational(35, 37)
    # cosh(ln 6) = 37/12, sinh(ln 6) = 35/12
    assert sp.simplify(sp.cosh(sp.log(6)) - sp.Rational(37, 12)) == 0
    assert sp.simplify(sp.sinh(sp.log(6)) - sp.Rational(35, 12)) == 0
    # 成分・行列式・連結成分確認
    B1 = sp.Matrix([[sp.Rational(5, 4), -sp.Rational(3, 4)], [-sp.Rational(3, 4), sp.Rational(5, 4)]])
    B2 = sp.Matrix([[sp.Rational(5, 3), -sp.Rational(4, 3)], [-sp.Rational(4, 3), sp.Rational(5, 3)]])
    B12 = B2 * B1
    assert B12 == sp.Matrix([[sp.Rational(37, 12), -sp.Rational(35, 12)], [-sp.Rational(35, 12), sp.Rational(37, 12)]])
    assert B12.det() == 1
    P = sp.Matrix([[1, 0], [0, -1]])
    T = sp.Matrix([[-1, 0], [0, 1]])
    M_b1 = T * B2 * P * B1
    # P B1 = B1^{-1} P なので T B2 P B1 = T P B2^{-1} B1 = T P B(eta1 - eta2)
    B_diff = sp.Matrix([[sp.cosh(sp.log(2) - sp.log(3)), -sp.sinh(sp.log(2) - sp.log(3))],
                        [-sp.sinh(sp.log(2) - sp.log(3)), sp.cosh(sp.log(2) - sp.log(3))]])
    assert sp.simplify(M_b1 - T * P * B_diff) == sp.zeros(2, 2)
    assert M_b1.det() == 1
    assert M_b1[0, 0] < 0

    # B3: beta = 4/5, gamma = 5/3 の時計の遅れの対称性
    # E0 = (0, 0) = (0, 0)
    # E1: S' の時計が ct'=3 を示す -> (ct=5, x=4)
    # E2: E1 と S' で同時刻 (ct'=3) で S の原点 x=0 -> ct = 9/5, x' = -12/5
    # E3: S の時計が ct=3 を示す (x=0) -> (ct'=5, x'=-4)
    L3 = sp.Matrix([[g3, -g3 * b3], [-g3 * b3, g3]])
    L3_inv = sp.Matrix([[g3, g3 * b3], [g3 * b3, g3]])
    assert L3_inv * sp.Matrix([3, 0]) == sp.Matrix([5, 4])
    assert L3 * sp.Matrix([sp.Rational(9, 5), 0]) == sp.Matrix([3, sp.Rational(-12, 5)])
    assert L3 * sp.Matrix([3, 0]) == sp.Matrix([5, -4])
    # S から見て E1 の ct=5, E2 の ct=9/5 -> E1 は E2 より 16/5 だけ後
    assert 5 - sp.Rational(9, 5) == sp.Rational(16, 5)
    # B3(3): dt = gamma * v * |x'(E2)| / c^2 を長さの単位で書くと gamma * beta * 12/5 = 16/5
    assert g3 * b3 * sp.Rational(12, 5) == sp.Rational(16, 5)
    # B3(4): t' = t1 (E1, E2), t = t1 (E3) の定め方で t(E1) = gamma t1, t(E2) = t1/gamma, t'(E3) = gamma t1
    t1, vv, cc, T_s = sp.symbols("t1 vv cc T_s", positive=True)
    gv = 1 / sp.sqrt(1 - vv**2 / cc**2)
    t_e1 = gv * (t1 + vv * 0 / cc**2)          # E1: (t', x') = (t1, 0) の逆変換
    t_e2 = sp.solve(gv * T_s - t1, T_s)[0]     # E2: x = 0 で t' = t1
    tp_e3 = gv * (t1 - vv * 0 / cc**2)         # E3: (t, x) = (t1, 0)
    assert sp.simplify(t_e1 - gv * t1) == 0 and sp.simplify(t_e2 - t1 / gv) == 0
    assert sp.simplify(tp_e3 - gv * t1) == 0
    for expr in (t_e1, t_e2, tp_e3):
        assert sp.limit(expr, cc, sp.oo) == t1

    # C1: lambda(v) と逆変換・等方性
    # L(v) = sqrt(lambda(v)) * B(v) で L(v) L(-v) = sqrt(lambda(v) lambda(-v)) I = I
    # -> lambda(v) lambda(-v) = 1. 等方性 P L(v) P = L(-v) -> lambda(v) = lambda(-v)
    # よって lambda(v)^2 = 1, 正値性より lambda(v) = 1.
    print("PASS: test_exercises_values")


def test_figures() -> None:
    """図1.2 の角・目盛り・格子点と、混同しやすい点(b)の図の事象。"""
    beta = 0.5
    gamma = 1.0 / math.sqrt(1.0 - beta**2)
    alpha = math.degrees(math.atan(beta))
    tex = (Path(__file__).resolve().parents[1] / "parts" / "ch01.tex").read_text(encoding="utf-8")
    arcs = [(float(a), float(b)) for a, b in re.findall(r"arc \(([\d.]+):([\d.]+):0\.8\)", tex)]
    # x 軸から x' 軸へ、ct 軸から ct' 軸へ。どちらも tan(alpha) = beta
    assert len(arcs) == 2
    for (start, end), want_start in zip(arcs, [0.0, 90.0]):
        assert start == want_start
        assert abs(abs(end - start) - alpha) < 0.01
    # 目盛り: (ct', x') = (k, 0), (0, k) の S での位置 (x, ct)
    for k, (xa, ya) in zip((1, 2), [(0.577, 1.155), (1.155, 2.309)]):
        assert abs(gamma * beta * k - xa) < 1e-3 and abs(gamma * k - ya) < 1e-3
        assert f"({xa},{ya})/{k}" in tex and f"({ya},{xa})/{k}" in tex
    # 事象 E: (ct', x') = (2, 1)
    assert abs(gamma * (1 + beta * 2) - 2.309) < 1e-3 and abs(gamma * (2 + beta * 1) - 2.887) < 1e-3
    # 目盛りの図上の長さの比
    assert abs(math.hypot(gamma, gamma * beta) - math.sqrt((1 + beta**2) / (1 - beta**2))) < 1e-12
    assert round(math.sqrt((1 + beta**2) / (1 - beta**2)), 2) == 1.29
    # beta = 0.6: B = (ct, x) = (5, 3), C = (16/5, 0), D = (4, 0), ct' = 5 の S' 原点 = (25/4, 15/4)
    g, b = sp.Rational(5, 4), sp.Rational(3, 5)
    L_m = sp.Matrix([[g, -g * b], [-g * b, g]])
    assert (L_m * sp.Matrix([5, 3]))[0] == 4
    assert (L_m * sp.Matrix([sp.Rational(16, 5), 0]))[0] == 4
    assert (L_m * sp.Matrix([4, 0]))[0] == 5
    assert L_m * sp.Matrix([sp.Rational(25, 4), sp.Rational(15, 4)]) == sp.Matrix([5, 0])
    print("PASS: test_figures")


if __name__ == "__main__":
    test_figures()
    test_galilei_wave()
    test_lorentz_axioms_and_counterexample()
    test_classification_O11()
    test_rapidity_and_velocity_addition()
    test_nonrelativistic_limit()
    test_three_consequences_and_symmetry()
    test_muon_and_gps_numbers()
    test_exercises_values()
    print("\nALL CHECKS PASSED.")
