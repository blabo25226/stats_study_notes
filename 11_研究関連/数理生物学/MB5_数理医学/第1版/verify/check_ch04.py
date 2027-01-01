"""第4章「治療の数理」の独立検算スクリプト。

本文・例題・演習・反例の恒等式と数値を、本文の式を写すのとは別の方法
（sympyによる記号微分、scipyのDOP853数値積分、総当たり探索、有限パルス極限）
で検証する。不一致があれば AssertionError（非0）で終了する。

使い方:
    PYTHONIOENCODING=utf-8 python check_ch04.py
"""
from __future__ import annotations

import math
import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp


def check_log_kill() -> None:
    # 1. SymPy による検証
    t, r, kappa, N0 = sp.symbols("t r kappa N0", positive=True)
    c_fn = sp.Function("c")
    D = sp.Integral(c_fn(sp.Symbol("s")), (sp.Symbol("s"), 0, t))
    N = N0 * sp.exp(r * t - kappa * D)
    resid = sp.simplify(sp.diff(N, t) - (r - kappa * c_fn(t)) * N)
    assert resid == 0, f"log-kill residual: {resid}"

    # 2. 非定数・区分的連続 c(t) に対する独立数値積分 (DOP853)
    r_v, k_v, N0_v = 0.03, 0.4, 1e9

    def c_piece(s: float) -> float:
        if s < 5.0:
            return 0.2 + 0.05 * math.sin(s)
        elif s < 12.0:
            return 0.0
        else:
            return 0.35

    def D_quad(tv: float) -> float:
        val, _ = scipy.integrate.quad(c_piece, 0.0, tv, points=[5.0, 12.0], epsabs=1e-13, epsrel=1e-13)
        return val

    # 不連続点で区間を分割して積分
    t_pts = [0.0, 5.0, 12.0, 20.0]
    y_cur = N0_v
    for a, b in zip(t_pts[:-1], t_pts[1:]):
        sol = solve_ivp(
            lambda s, y: [(r_v - k_v * c_piece(0.5 * (a + b) if a == 12.0 or a == 5.0 else min(s, 5.0 - 1e-15))) * y[0]],
            (a, b), [y_cur], method="DOP853", rtol=1e-12, atol=1e-14,
        )
        assert sol.success
        y_cur = float(sol.y[0, -1])
    exact_20 = N0_v * math.exp(r_v * 20.0 - k_v * D_quad(20.0))
    assert abs(math.log(y_cur / exact_20)) < 1e-10

    # 3. 周期投与のステップ再帰との照合（例題4.1）
    r_ex, k_ex, N0_ex, tau_ex, d_ex = 0.02, 0.5, 1e9, 20.0, 2.0
    n_cur = N0_ex
    for _ in range(3):
        n_cur *= math.exp(r_ex * tau_ex - k_ex * d_ex)
    formula_ex = N0_ex * math.exp(3 * (r_ex * tau_ex - k_ex * d_ex))
    assert abs(math.log(n_cur / formula_ex)) < 1e-13
    # 縮小条件
    assert k_ex * d_ex > r_ex * tau_ex
    # e^{-1.8} の数値確認
    assert abs(math.exp(-1.8) - 0.1652988882) < 1e-8
    # 付表の値 (e^{-1} ~ 0.3679, e^{-0.8} ~ 0.4493) の積
    tbl_val = 0.3679 * 0.4493
    assert abs(tbl_val - math.exp(-1.8)) < 1e-4

    # 4. 演習4.1 (A1) の検算
    r_a1, k_a1, N0_a1, tau_a1, d_a1 = 0.05, 0.4, 1e8, 10.0, 3.0
    kill_frac = 1.0 - math.exp(-k_a1 * d_a1)
    assert abs(kill_frac - (1.0 - math.exp(-1.2))) < 1e-12
    assert abs(r_a1 * tau_a1 / k_a1 - 1.25) < 1e-12
    # 1回目 t=0^+, 2回目 t=10^+, ..., 5回目 t=40^+
    n_a1 = N0_a1
    for j in range(5):
        n_a1 *= math.exp(-k_a1 * d_a1)  # 投与
        if j < 4:
            n_a1 *= math.exp(r_a1 * tau_a1)  # 成長
    formula_a1 = N0_a1 * math.exp(4 * r_a1 * tau_a1 - 5 * k_a1 * d_a1)
    assert abs(math.log(n_a1 / formula_a1)) < 1e-13
    assert abs(4 * r_a1 * tau_a1 - 5 * k_a1 * d_a1 - (-4.0)) < 1e-12
    # 付表値 e^{-4} = (e^{-1})^4 ~ 0.3679^4
    assert abs(0.3679**4 - math.exp(-4.0)) < 1e-4
    # 1回投与の殺傷割合: 付表 e^{-1.2} = e^{-1} e^{-0.2} ~ 0.3679 * 0.8187
    assert abs((1.0 - 0.3679 * 0.8187) - kill_frac) < 1e-4

    print("check_log_kill: PASS")


def check_gompertz_log_kill() -> None:
    # 1. SymPy による検証
    t, rho, K, kappa, y0 = sp.symbols("t rho K kappa y0", positive=True)
    s = sp.Symbol("s")
    c_fn = sp.Function("c")
    y = y0 * sp.exp(-rho * t) - kappa * sp.exp(-rho * t) * sp.Integral(sp.exp(rho * s) * c_fn(s), (s, 0, t))
    N = K * sp.exp(y)
    resid = sp.simplify(sp.expand_log(sp.diff(N, t) - (rho * N * sp.log(K / N) - kappa * c_fn(t) * N), force=True))
    assert resid == 0, f"gompertz log-kill residual: {resid}"

    # 2. 独立数値積分 (DOP853) と定数変化法の照合
    rho_v, K_v, k_v, N0_v = 0.05, 1e10, 0.8, 1e8

    def c_fn_v(tv: float) -> float:
        return 0.1 + 0.08 * math.cos(0.3 * tv)

    sol = solve_ivp(
        lambda tv, state: [rho_v * state[0] * math.log(K_v / state[0]) - k_v * c_fn_v(tv) * state[0]],
        (0.0, 25.0), [N0_v], method="DOP853", rtol=1e-12, atol=1e-14,
    )
    assert sol.success
    N_num = float(sol.y[0, -1])
    y0_v = math.log(N0_v / K_v)
    I_val, _ = scipy.integrate.quad(lambda sv: math.exp(-rho_v * (25.0 - sv)) * c_fn_v(sv), 0.0, 25.0, epsabs=1e-13, epsrel=1e-13)
    N_exact = K_v * math.exp(y0_v * math.exp(-rho_v * 25.0) - k_v * I_val)
    assert abs(math.log(N_num / N_exact)) < 1e-10

    # 3. 例題4.2: rho=0.05, K=1e10, N0=1e8, D=1, kappa=1, s=0 vs s=20 at t=20^+
    # 早い投与 s=0: delta y = -e^{-1}
    # 遅い投与 s=20: delta y = -1
    dy_early = -math.exp(-1.0)
    dy_late = -1.0
    ratio_late_over_early = math.exp(dy_late - dy_early)
    assert ratio_late_over_early < 1.0
    # 付表 e^{-1} ~ 0.3679, e^{-0.6321} ~ e^{-0.6} e^{-0.0321}
    assert abs(ratio_late_over_early - math.exp(-(1.0 - math.exp(-1.0)))) < 1e-12

    # 4. 演習4.2 (A2): rho=0.05, kappa=1, K=1e10, N0=1e9, d=1, s=0 vs s=10 at t=10^+
    dy_diff_a2 = -(1.0 - math.exp(-0.5))
    assert abs(dy_diff_a2 - (-0.3934693403)) < 1e-8
    assert abs(-(1.0 - 0.6065) - dy_diff_a2) < 1e-4

    print("check_gompertz_log_kill: PASS")


def check_norton_simon() -> None:
    # 1. SymPy による時間付け替え検証（ロジスティック）
    t, r, K, kappa, N0 = sp.symbols("t r K kappa N0", positive=True)
    s = sp.Symbol("s")
    c_fn = sp.Function("c")
    u = t - kappa * sp.Integral(c_fn(s), (s, 0, t))
    N_log = K * N0 / (N0 + (K - N0) * sp.exp(-r * u))
    resid_log = sp.simplify(sp.diff(N_log, t) - r * N_log * (1 - N_log / K) * (1 - kappa * c_fn(t)))
    assert resid_log == 0, f"NS logistic residual: {resid_log}"

    # 2. 独立数値積分 (DOP853) とロジスティック時間付け替えの照合
    r_v, K_v, k_v, N0_v = 0.04, 1e10, 1.5, 5e8

    def c_ns(tv: float) -> float:
        return 0.5 + 0.4 * math.sin(0.5 * tv)

    sol = solve_ivp(
        lambda tv, st: [r_v * st[0] * (1.0 - st[0] / K_v) * (1.0 - k_v * c_ns(tv))],
        (0.0, 30.0), [N0_v], method="DOP853", rtol=1e-12, atol=1e-14,
    )
    assert sol.success
    D_30, _ = scipy.integrate.quad(c_ns, 0.0, 30.0, epsabs=1e-13, epsrel=1e-13)
    u_30 = 30.0 - k_v * D_30
    N_log_exact = K_v * N0_v / (N0_v + (K_v - N0_v) * math.exp(-r_v * u_30))
    assert abs(math.log(float(sol.y[0, -1]) / N_log_exact)) < 1e-10

    # 3. 定理4.6 の仮定(H2)の反例: べき乗則 N' = a N^{1/2}
    # N_free(u) = (sqrt(N0) + a*u/2)^2 が u = -2 sqrt(N0)/a で 0 に到達する
    a_p, N0_p = 1.0, 4.0
    u_hit = -2.0 * math.sqrt(N0_p) / a_p
    assert u_hit == -4.0
    assert (math.sqrt(N0_p) + 0.5 * a_p * u_hit) ** 2 == 0.0

    # 4. 系4.7(ii): 瞬間投与の最小値 u_min を総当たりで検証
    # Case B: tau < kappa * d
    for tau, kd, n in [(14.0, 25.0, 4), (21.0, 25.0, 4), (10.0, 12.0, 5)]:
        vals = [(k - 1) * tau - k * kd for k in range(1, n + 1)]
        assert abs(min(vals) - ((n - 1) * tau - n * kd)) < 1e-12
        assert int(np.argmin(vals)) == n - 1  # 最終回で最小

    # Case A: tau >= kappa * d
    for tau, kd, n in [(30.0, 25.0, 4), (25.0, 25.0, 4), (15.0, 10.0, 6)]:
        vals = [(k - 1) * tau - k * kd for k in range(1, n + 1)]
        assert abs(min(vals) - (-kd)) < 1e-12
        assert int(np.argmin(vals)) == 0  # 初回で最小

    # 有限パルス幅 delta -> 0 の収束確認（Case B と Case A）
    for tau, kd, n, expected in [(14.0, 25.0, 4, -58.0), (30.0, 25.0, 4, -25.0)]:
        errs = []
        for delta in (1.0, 0.2, 0.05):
            # パルス終了時刻 (k-1)*tau + delta で最小候補
            u_ends = [(k - 1) * tau + delta - k * kd for k in range(1, n + 1)]
            errs.append(abs(min(u_ends) - expected))
        assert errs[2] < errs[1] < errs[0] and errs[2] <= 0.05 + 1e-12

    # 5. 系4.7(iii): 指数成長 G(N)=rN で NS が対数殺傷と一致、底の tau 依存性
    r_e, kd_e, N0_e, n_e = 0.05, 20.0, 1e8, 3
    # Case A (tau = 25, 30 >= 20): 底は同じ
    nmin_25 = N0_e * math.exp(r_e * min((k - 1) * 25.0 - k * kd_e for k in range(1, n_e + 1)))
    nmin_30 = N0_e * math.exp(r_e * min((k - 1) * 30.0 - k * kd_e for k in range(1, n_e + 1)))
    assert abs(nmin_25 - nmin_30) < 1e-6
    assert abs(nmin_25 - N0_e * math.exp(-r_e * kd_e)) < 1e-6
    # Case B (tau = 10, 15 < 20): tau が小さいほど底が深い
    nmin_10 = N0_e * math.exp(r_e * min((k - 1) * 10.0 - k * kd_e for k in range(1, n_e + 1)))
    nmin_15 = N0_e * math.exp(r_e * min((k - 1) * 15.0 - k * kd_e for k in range(1, n_e + 1)))
    assert nmin_10 < nmin_15 < nmin_25

    # 6. 演習4.8 (C1) の総当たり確認
    rho_c, K_c, N0_c, D_c, T_c = 0.05, 1e10, 1e9, 10.0, 20.0
    # (1) NS 評価時刻 T での一致
    y0_c = math.log(N0_c / K_c)
    vals_T = set()
    best_ns_min = float("inf")
    best_ns_cfg = None
    best_lk_end = float("inf")
    best_lk_cfg = None
    for s2 in np.linspace(0.5, 19.5, 39):
        for d1 in np.linspace(0.0, D_c, 41):
            d2 = D_c - d1
            # NS: u(T) = T - D
            uT = T_c - D_c
            vals_T.add(round(uT, 10))
            # NS min over [0, T]
            u_min = min(-d1, s2 - D_c)
            if u_min < best_ns_min:
                best_ns_min = u_min
                best_ns_cfg = (s2, d1, d2)
            # Gompertz log-kill: y(T) = y0*e^{-rho*T} - d1*e^{-rho*T} - d2*e^{-rho*(T-s2)}
            yT_lk = y0_c * math.exp(-rho_c * T_c) - d1 * math.exp(-rho_c * T_c) - d2 * math.exp(-rho_c * (T_c - s2))
            if yT_lk < best_lk_end:
                best_lk_end = yT_lk
                best_lk_cfg = (s2, d1, d2)
    assert len(vals_T) == 1
    # NS で底を最も深くするのは d1 = D (または s2 -> 0) で u_min = -D
    assert abs(best_ns_min - (-D_c)) < 1e-12
    assert abs(best_ns_cfg[1] - D_c) < 1e-9 or best_ns_cfg[0] < 1.0
    # ゴンペルツ対数殺傷で最終時刻を最小にするのは d2 = D, s2 -> T
    assert abs(best_lk_cfg[2] - D_c) < 1e-9 and best_lk_cfg[0] == 19.5

    # 7. 例題4.3: r=0.04, kappa=1, N0=1e8, n=3, d=10, tau=12, 15, 7
    assert abs(math.exp(-0.4) - 0.670320046) < 1e-7
    assert abs(0.6703 - math.exp(-0.4)) < 1e-4
    assert abs(math.exp(-0.64) - 0.527292424) < 1e-7
    assert abs(0.5488 * 0.9608 - math.exp(-0.64)) < 1e-4
    assert abs(math.exp(-0.24) - 0.786627861) < 1e-7

    print("check_norton_simon: PASS")


def check_competition_and_counterexamples() -> None:
    # 1. 競争模型の比較定理と理論式 (DOP853)
    rS, rR, K, kappa = 0.04, 0.025, 1e10, 1.0
    N_star = 0.5 * K
    S0, R0 = 0.99 * N_star, 0.01 * N_star
    R_th = 0.40 * K
    c_max = 0.10

    # c_1(t) = 0 (無治療): N_1(t) >= N_2(t) (MTD)
    def solve_comp_const(c_val: float, t_end: float, s0: float = S0, r0: float = R0):
        return solve_ivp(
            lambda tv, st: [
                rS * st[0] * (1.0 - (st[0] + st[1]) / K) - kappa * c_val * st[0],
                rR * st[1] * (1.0 - (st[0] + st[1]) / K),
            ],
            (0.0, t_end), [s0, r0], method="DOP853", rtol=1e-11, atol=1e-13,
            t_eval=np.linspace(0.0, t_end, 401),
        )

    s_free = solve_comp_const(0.0, 120.0)
    s_mtd = solve_comp_const(c_max, 120.0)
    assert s_free.success and s_mtd.success
    # 正の不変性と上界
    M0 = max(K, S0 + R0)
    assert np.all(s_free.y >= 0.0) and np.all(s_mtd.y >= 0.0)
    assert np.all(s_free.y[0] + s_free.y[1] <= M0 + 1e-3)
    assert np.all(s_mtd.y[0] + s_mtd.y[1] <= M0 + 1e-3)
    # 比較定理: N_free >= N_mtd => R_free <= R_mtd
    assert np.all(s_free.y[0] + s_free.y[1] >= s_mtd.y[0] + s_mtd.y[1] - 1e-3)
    assert np.all(s_free.y[1] <= s_mtd.y[1] + 1e-3)
    assert s_free.y[1, -1] < s_mtd.y[1, -1]

    # 2. T_AT, T_MTD_ideal, R_cap, T_cap, T_fail
    T_AT = math.log(R_th / R0) / (rR * (1.0 - N_star / K))
    T_MTD = math.log(R_th * (K - R0) / (R0 * (K - R_th))) / rR
    assert T_AT > T_MTD
    # 即時根絶 (S0=0) での DOP853 照合
    s_ideal = solve_comp_const(c_max, T_MTD, s0=0.0, r0=R0)
    assert abs(float(s_ideal.y[1, -1]) - R_th) / R_th < 1e-9

    # フィードバック制御 c*(t) の厳密検証
    def c_star(tv: float) -> float:
        rt = R0 * math.exp(rR * (1.0 - N_star / K) * tv)
        st = N_star - rt
        return (1.0 / kappa) * (rS + rR * (rt / st)) * (1.0 - N_star / K)

    s_at = solve_ivp(
        lambda tv, st: [
            rS * st[0] * (1.0 - (st[0] + st[1]) / K) - kappa * c_star(tv) * st[0],
            rR * st[1] * (1.0 - (st[0] + st[1]) / K),
        ],
        (0.0, T_AT), [S0, R0], method="DOP853", rtol=1e-11, atol=1e-13,
    )
    assert s_at.success
    assert abs((s_at.y[0, -1] + s_at.y[1, -1]) - N_star) / N_star < 1e-9
    assert abs(s_at.y[1, -1] - R_th) / R_th < 1e-9
    # R_cap と T_cap
    q_cap = (1.0 / rR) * (kappa * c_max / (1.0 - N_star / K) - rS)
    R_cap = (q_cap / (1.0 + q_cap)) * N_star
    assert R_cap < N_star and R_cap > R_th
    T_cap = math.log(R_cap / R0) / (rR * (1.0 - N_star / K))
    assert abs(c_star(T_cap) - c_max) < 1e-12
    T_fail = math.log(N_star / R0) / (rR * (1.0 - N_star / K))
    assert T_cap < T_fail

    # 3. 演習4.5 (B2)(3): c(t) < 0 を許すと上界が壊れる例
    # c(t) = -1, K = 100, S0 = 50, R0 = 50, rS = 1, rR = 1, kappa = 1
    s_neg = solve_ivp(
        lambda tv, st: [st[0] * (1.0 - (st[0] + st[1]) / 100.0) + st[0], st[1] * (1.0 - (st[0] + st[1]) / 100.0)],
        (0.0, 5.0), [50.0, 50.0], method="DOP853", rtol=1e-11, atol=1e-13,
    )
    assert s_neg.success
    assert s_neg.y[0, -1] + s_neg.y[1, -1] > 150.0  # max(K, N0) = 100 を大きく超える

    # 4. 反例4.12 / 演習4.9 (C2): 変異 S -> R の検証
    mu = 1e-7
    # (1) K = inf: c1 >= c2 => R1 <= R2
    def solve_mut_inf(c_val: float):
        return solve_ivp(
            lambda tv, st: [(rS - kappa * c_val - mu) * st[0], rR * st[1] + mu * st[0]],
            (0.0, 100.0), [S0, 0.0], method="DOP853", rtol=1e-11, atol=1e-13,
            t_eval=np.linspace(0.0, 100.0, 101),
        )

    m1 = solve_mut_inf(0.10)
    m2 = solve_mut_inf(0.02)
    assert np.all(m1.y[1] <= m2.y[1] + 1e-6)
    assert m1.y[1, -1] < m2.y[1, -1]

    # (3) K < inf での t=0 における dR/dt 逆転条件
    # dR_AT(0) - dR_MTD(0) = mu*(N* - R0) - rR*R0*(N* - R0)/K = (N* - R0)*(mu - rR*R0/K)
    # ゆえに R0 < mu * K / rR が厳密条件!
    R0_crit = mu * K / rR  # 1e-7 * 1e10 / 0.025 = 40000
    assert abs(R0_crit - 40000.0) < 1e-9
    for r0_test, expect_at_greater in [(10000.0, True), (39000.0, True), (41000.0, False), (1e6, False)]:
        dR_at = rR * r0_test * (1.0 - N_star / K) + mu * (N_star - r0_test)
        dR_mtd = rR * r0_test * (1.0 - r0_test / K)
        assert (dR_at > dR_mtd) == expect_at_greater

    # 5. 反例4.13 / 演習4.6 (B3): E_max 型の凹性と累積効果差
    c, c50, kap = sp.symbols("c c50 kap", positive=True)
    phi = kap * c / (c + c50)
    phi2 = sp.simplify(sp.diff(phi, c, 2))
    assert sp.simplify(phi2 - (-2 * kap * c50 / (c + c50) ** 3)) == 0
    c0 = sp.Symbol("c0", positive=True)
    diff_2pt = sp.simplify(2 * phi.subs(c, c0) - phi.subs(c, 2 * c0))
    assert sp.simplify(diff_2pt - 2 * kap * c0**2 / ((c0 + c50) * (2 * c0 + c50))) == 0
    # 一般の n 分割を数値で検証
    rng = np.random.default_rng(12345)
    for _ in range(100):
        vec = rng.uniform(0.0, 5.0, size=6)
        mean_c = float(np.mean(vec))
        lhs = float(np.mean(2.0 * vec / (vec + 1.5)))
        rhs = 2.0 * mean_c / (mean_c + 1.5)
        assert lhs <= rhs + 1e-13

    # 6. 例題4.4: K=1e10, N*=0.5K, R0=0.05K, S0=0.45K, rR=0.02, rS=0.04, kappa=1, c_max=0.10, R_th=0.25K
    T_mtd_ex4 = (1.0 / 0.02) * math.log((0.25 * 0.95) / (0.05 * 0.75))
    T_at_ex4 = (1.0 / (0.02 * 0.5)) * math.log(0.25 / 0.05)
    q_ex4 = (0.10 / 0.5 - 0.04) / 0.02
    assert abs(q_ex4 - 8.0) < 1e-12
    R_cap_ex4 = (8.0 / 9.0) * 0.5 * 1e10
    T_cap_ex4 = (1.0 / (0.02 * 0.5)) * math.log(80.0 / 9.0)
    assert abs(math.log(19.0 / 3.0) - 1.84582669) < 1e-6
    assert abs(T_mtd_ex4 - 92.2913345) < 1e-4
    assert abs(T_at_ex4 - 160.9437912) < 1e-4
    assert abs(R_cap_ex4 - (4.0 / 9.0) * 1e10) < 1e-3
    assert abs(math.log(80.0 / 9.0) - 2.18480206) < 1e-6
    assert abs(T_cap_ex4 - 218.480206) < 1e-4

    print("check_competition_and_counterexamples: PASS")


def check_review_points() -> None:
    # 例題4.1(3): t=60^- は4回目の投与の直前で、投与は3回（t=0,20,40）
    doses = sum(1 for k in range(10) if k * 20.0 < 60.0)
    assert doses == 3
    # 幅の狭いパルス（面積 d=2）で y=log N の微分方程式 y'=r-kappa*c を t=60 の直前まで数値積分する
    w, y60 = 1e-3, math.log(1e9)
    for k in range(3):
        t0 = 20.0 * k
        for a, b, c in ((t0, t0 + w, 2.0 / w), (t0 + w, t0 + 20.0, 0.0)):
            seg = solve_ivp(lambda t, y, c=c: [0.02 - 0.5 * c], (a, b), [y60],
                            method="DOP853", rtol=1e-12, atol=1e-12)
            y60 = seg.y[0, -1]
    assert abs(y60 - math.log(1e9 * math.exp(-1.8))) < 1e-9

    K, Ns = 1e10, 5e9

    def rhs(t, y, c, rs, rr):
        f = 1.0 - (y[0] + y[1]) / K
        return [rs * y[0] * f - c * y[0], rr * y[1] * f]

    # 実験(ii): MTD の総数が N* を越える時刻（約218.88日）
    def ev(t, y, *args):
        return y[0] + y[1] - Ns

    ev.direction = 1
    sol = solve_ivp(rhs, (0.0, 260.0), [0.99 * Ns, 0.01 * Ns], args=(0.10, 0.04, 0.025),
                    method="DOP853", rtol=1e-12, atol=1e-6, events=ev, dense_output=True)
    cross = [t for t in sol.t_events[0] if t > 1.0][0]
    assert 218.875 < cross < 218.89
    assert 1.0e6 < float(sum(sol.sol(218.9))) - Ns < 1.12e6

    # 定理4.9の後の例: 治療した側の総数が無治療より多くなる
    te = np.linspace(0.0, 54.0, 55)
    tot = []
    for c in (0.0, 0.02):
        y = solve_ivp(rhs, (0.0, 54.0), [4.9e9, 1e8], args=(c, 0.01, 0.2),
                      method="DOP853", rtol=1e-11, atol=1e-6, t_eval=te).y
        tot.append(y[0, -1] + y[1, -1])
    assert 1.85e8 < tot[1] - tot[0] < 1.95e8

    # 系4.10の極限: T_fail > T_MTD(N*)
    for rR, R0, N_star in [(0.025, 5e7, 5e9), (0.02, 4e9, 5e9), (0.1, 1e3, 9.9e9)]:
        t_fail = math.log(N_star / R0) / (rR * (1.0 - N_star / K))
        t_mtd = math.log(N_star * (K - R0) / (R0 * (K - N_star))) / rR
        assert t_fail > t_mtd

    # 演習4.7(2): 旧条件 kappa c_max > r_S(1-N*/K) だけでは R_cap<R0 になりうる
    q = (0.021 / 0.5 - 0.04) / 0.02
    assert 0.021 > 0.04 * 0.5 and q / (1.0 + q) * Ns < 0.4 * K
    assert 0.021 < (0.04 + 0.02 * 0.4 * K / (Ns - 0.4 * K)) * 0.5

    # 演習4.8(3): 対数殺傷でも底は d1=D の早い一括投与が最も深い
    y0, D, rho = math.log(0.1), 10.0, 0.05
    for s2 in np.linspace(0.5, 19.5, 39):
        for d1 in np.linspace(0.0, D, 41)[:-1]:
            low = min(y0 - d1, (y0 - d1) * math.exp(-rho * s2) - (D - d1))
            assert low > y0 - D

    print("check_review_points: PASS")


def main() -> None:
    check_log_kill()
    check_gompertz_log_kill()
    check_norton_simon()
    check_competition_and_counterexamples()
    check_review_points()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
