"""第14章（摂動論・KAM・カオス）の検算スクリプト。

本文と解答の主張を、本文の式を写すのとは別の方法（数値積分、陰関数の直接求解、
有限差分ヤコビアン、QR分解による2つのリヤプノフ指数など）で検証する。
不一致なら AssertionError（非0終了）。
"""
import math
import sys

import numpy as np

TWO_PI = 2.0 * math.pi
PHI = (math.sqrt(5.0) - 1.0) / 2.0


def check_1_homological_eq():
    """(1) 具体的な三角多項式で、1次の正準変換後の H の theta 依存が O(eps^2) になることを検証。

    H_0(J1, J2) = 0.5*J1^2 + 0.5*J2^2 + 0.3*J1*J2  (非退化: det Hess = 1 - 0.09 = 0.91 != 0)
    H_1(theta1, theta2, J1, J2) = 0.5*J1 + 1.0*cos(theta1) + 0.7*cos(theta1 - theta2) + 0.4*sin(2*theta1 + theta2)
    平均 <H_1> = 0.5*J1。
    """
    def H0(J1, J2):
        return 0.5 * J1**2 + 0.5 * J2**2 + 0.3 * J1 * J2

    def omega(J1, J2):
        return J1 + 0.3 * J2, J2 + 0.3 * J1

    def H1(t1, t2, J1, J2):
        return (0.5 * J1
                + 1.0 * math.cos(t1)
                + 0.7 * math.cos(t1 - t2)
                + 0.4 * math.sin(2.0 * t1 + t2))

    # 実形式の W_1:
    #   cos(k.th) の項の解は -(a / (k.w)) sin(k.th)
    #   sin(k.th) の項の解は +(b / (k.w)) cos(k.th)
    # 検算のため w . d_th W_1 = -(H1 - <H1>) を確かめる。
    modes = [
        (1, 0, "cos", 1.0),
        (1, -1, "cos", 0.7),
        (2, 1, "sin", 0.4),
    ]

    def W1_dtheta(t1, t2, J1p, J2p):
        w1, w2 = omega(J1p, J2p)
        d1 = 0.0
        d2 = 0.0
        for k1, k2, kind, coeff in modes:
            kw = k1 * w1 + k2 * w2
            arg = k1 * t1 + k2 * t2
            if kind == "cos":
                # W1 term = -(coeff/kw) sin(arg) -> dW1/dth_i = -(coeff*k_i/kw) cos(arg)
                fac = -(coeff / kw) * math.cos(arg)
            else:
                # W1 term = +(coeff/kw) cos(arg) -> dW1/dth_i = -(coeff*k_i/kw) sin(arg)
                fac = -(coeff / kw) * math.sin(arg)
            d1 += fac * k1
            d2 += fac * k2
        return d1, d2

    def W1_dJ(t1, t2, J1p, J2p):
        # 中心差分で dW1/dJ' を計算（式の写し間違いを避ける）
        h = 1e-7
        def W1_val(j1, j2):
            w1, w2 = omega(j1, j2)
            s = 0.0
            for k1, k2, kind, coeff in modes:
                kw = k1 * w1 + k2 * w2
                arg = k1 * t1 + k2 * t2
                s += (-(coeff / kw) * math.sin(arg)) if kind == "cos" else ((coeff / kw) * math.cos(arg))
            return s
        return (
            (W1_val(J1p + h, J2p) - W1_val(J1p - h, J2p)) / (2.0 * h),
            (W1_val(J1p, J2p + h) - W1_val(J1p, J2p - h)) / (2.0 * h),
        )

    # 非共鳴な作用点 (J1', J2') = (1.3, 2.7)
    J1p, J2p = 1.3, 2.7
    w1, w2 = omega(J1p, J2p)
    for k1, k2, _, _ in modes:
        assert abs(k1 * w1 + k2 * w2) > 0.1

    # ホモロジー方程式を16点でチェック
    rng = np.random.default_rng(14)
    ths = rng.uniform(0.0, TWO_PI, size=(16, 2))
    for t1, t2 in ths:
        d1, d2 = W1_dtheta(t1, t2, J1p, J2p)
        res = w1 * d1 + w2 * d2 + (H1(t1, t2, J1p, J2p) - 0.5 * J1p)
        assert abs(res) < 1e-12, f"homological residual {res}"

    # eps を半分にするごとに、変換後 H の theta 依存の振れ幅が 1/4 になることを確認
    def H_tilde_variation(eps):
        vals = []
        for t1p, t2p in ths:
            # 固定点反復で theta' = theta + eps * dW1/dJ'(theta, J') を解く
            t1, t2 = t1p, t2p
            for _ in range(40):
                dj1, dj2 = W1_dJ(t1, t2, J1p, J2p)
                t1_n, t2_n = t1p - eps * dj1, t2p - eps * dj2
                if max(abs(t1_n - t1), abs(t2_n - t2)) < 1e-14:
                    t1, t2 = t1_n, t2_n
                    break
                t1, t2 = t1_n, t2_n
            dt1, dt2 = W1_dtheta(t1, t2, J1p, J2p)
            J1 = J1p + eps * dt1
            J2 = J2p + eps * dt2
            vals.append(H0(J1, J2) + eps * H1(t1, t2, J1, J2) - (H0(J1p, J2p) + eps * 0.5 * J1p))
        return max(vals) - min(vals)

    v1 = H_tilde_variation(0.02)
    v2 = H_tilde_variation(0.01)
    v3 = H_tilde_variation(0.005)
    r1 = v1 / v2
    r2 = v2 / v3
    assert 3.9 < r1 < 4.1, f"ratio1={r1}"
    assert 3.9 < r2 < 4.1, f"ratio2={r2}"
    print(f"[PASS] check_1: H_tilde var(0.02)={v1:.3e}, var(0.01)={v2:.3e} (ratio {r1:.3f}), var(0.005)={v3:.3e} (ratio {r2:.3f})")

    # 演習 C1: H = 0.5*(J1^2 + J2^2) + eps*cos(theta1 - theta2)
    J1c, J2c = 1.0, 2.5
    def c1_var(eps):
        vals = []
        for t1p, t2p in ths:
            # W1 = -sin(th1-th2)/(J1'-J2')
            diff = J1c - J2c
            t1, t2 = t1p, t2p
            for _ in range(40):
                # dW1/dJ1' = +sin(th1-th2)/diff^2, dW1/dJ2' = -sin(th1-th2)/diff^2
                s = math.sin(t1 - t2) / (diff * diff)
                t1_n, t2_n = t1p - eps * s, t2p + eps * s
                if max(abs(t1_n - t1), abs(t2_n - t2)) < 1e-14:
                    t1, t2 = t1_n, t2_n
                    break
                t1, t2 = t1_n, t2_n
            c = math.cos(t1 - t2) / diff
            J1 = J1c - eps * c
            J2 = J2c + eps * c
            vals.append(0.5 * (J1**2 + J2**2) + eps * math.cos(t1 - t2) - 0.5 * (J1c**2 + J2c**2))
        return max(vals) - min(vals)
    cv1, cv2 = c1_var(0.02), c1_var(0.01)
    assert 3.9 < cv1 / cv2 < 4.1
    # 解析的な2次項は (eps^2 / (J1'-J2')^2) * cos^2(th1-th2) に厳密に一致する（高次項なし）
    diff = J1c - J2c
    for eps_t in (0.02, 0.01):
        max_err = 0.0
        for t1p, t2p in ths:
            t1, t2 = t1p, t2p
            for _ in range(40):
                s = math.sin(t1 - t2) / (diff * diff)
                t1_n, t2_n = t1p - eps_t * s, t2p + eps_t * s
                if max(abs(t1_n - t1), abs(t2_n - t2)) < 1e-14:
                    t1, t2 = t1_n, t2_n
                    break
                t1, t2 = t1_n, t2_n
            c = math.cos(t1 - t2) / diff
            J1 = J1c - eps_t * c
            J2 = J2c + eps_t * c
            num_rem = 0.5 * (J1**2 + J2**2) + eps_t * math.cos(t1 - t2) - 0.5 * (J1c**2 + J2c**2)
            ana_rem = (eps_t**2 / (diff * diff)) * (math.cos(t1 - t2) ** 2)
            max_err = max(max_err, abs(num_rem - ana_rem))
        assert max_err < 1e-14, f"exact C1 remainder mismatch {max_err}"
    print(f"[PASS] check_1_C1: var(0.02)={cv1:.3e}, var(0.01)={cv2:.3e}, ratio={cv1/cv2:.3f}, exact O(eps^2) match")


def check_2_diophantine():
    """(2) 黄金比と白銀比の下界、ディリクレの近似定理、測度の和の上界。"""
    # 黄金比 alpha = (sqrt(5)-1)/2: |q(q*alpha - p)| >= 1/(sqrt(5)+1)
    bound_gold = 1.0 / (math.sqrt(5.0) + 1.0)
    min_val_gold = float("inf")
    for q in range(1, 2001):
        p = round(q * PHI)
        val = q * abs(q * PHI - p)
        assert val >= bound_gold - 1e-12, f"golden bound failed at q={q}: {val}"
        min_val_gold = min(min_val_gold, val)
    # q=1 では |1*phi - 1| = 1 - phi = (3 - sqrt(5))/2 ≈ 0.3820（1/sqrt(5) より小さい）
    assert abs(1 * abs(PHI - 1.0) - (3.0 - math.sqrt(5.0)) / 2.0) < 1e-12
    # 大きい q では liminf q|q*phi - p| = 1/sqrt(5) ≈ 0.4472
    min_large = min(q * abs(q * PHI - round(q * PHI)) for q in range(50, 2001))
    assert min_large > 1.0 / math.sqrt(5.0) - 1e-3

    # 白銀比 alpha_s = sqrt(2)-1 (演習 B2): alpha^2 + 2*alpha - 1 = 0
    # 同じ議論で |q(q*alpha_s - p)| >= 1 / (2*sqrt(2) + 1)
    alpha_s = math.sqrt(2.0) - 1.0
    bound_silver = 1.0 / (2.0 * math.sqrt(2.0) + 1.0)
    min_val_silver = float("inf")
    for q in range(1, 2001):
        p = round(q * alpha_s)
        val = q * abs(q * alpha_s - p)
        assert val >= bound_silver - 1e-12, f"silver bound failed at q={q}: {val}"
        min_val_silver = min(min_val_silver, val)

    # ディリクレの近似定理: alpha = pi - 3, N = 50
    alpha_pi = math.pi - 3.0
    N = 50
    found = any(abs(q * alpha_pi - round(q * alpha_pi)) < 1.0 / N for q in range(1, N + 1))
    assert found

    # 測度上界: tau = 2, gamma = 0.05, q = 1..200 の悪い区間の和集合の測度を計算
    tau = 2.0
    gamma = 0.05
    intervals = []
    for q in range(1, 201):
        rad = gamma / (q ** (tau + 1.0))
        for p in range(0, q + 1):
            lo = max(0.0, p / q - rad)
            hi = min(1.0, p / q + rad)
            if hi > lo:
                intervals.append((lo, hi))
    intervals.sort()
    merged_len = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged_len += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    merged_len += cur_hi - cur_lo
    upper = 2.0 * gamma * (math.pi**2 / 6.0)
    assert merged_len <= upper + 1e-12
    print(
        f"[PASS] check_2: min_gold={min_val_gold:.4f}>={bound_gold:.4f}, "
        f"min_silver={min_val_silver:.4f}>={bound_silver:.4f}, "
        f"bad_meas(tau=2,gam=0.05,q<=200)={merged_len:.5f}<={upper:.5f}"
    )


def check_3_anharmonic_freq():
    """(3) H = p^2/2 + q^2/2 + eps*q^4/4 の振動数の1次のずれ (3/4)*eps*J を2つの独立法で検証。

    方法A: 周期 T(E) = 4 int_0^{q_+} dq / sqrt(2(E - U(q))) を変数変換 q = q_+ sin(phi) で高精度計算。
    方法B: 運動方程式 q'' = -q - eps*q^3 の速度ベレ法による長時間積分からゼロ交差周期を抽出。
    """
    E = 1.0
    eps = 0.01

    def period_quad(eps_val, E_val):
        # q_+^2/2 + eps*q_+^4/4 = E
        if eps_val == 0.0:
            qp = math.sqrt(2.0 * E_val)
        else:
            qp = math.sqrt((-1.0 + math.sqrt(1.0 + 4.0 * eps_val * E_val)) / eps_val)
        # q = qp * sin(phi), phi in [0, pi/2]
        # 2(E - U(q)) = (qp^2 - q^2)(1 + (eps/2)(qp^2 + q^2))
        phis = np.linspace(0.0, 0.5 * math.pi, 4001)
        dphi = phis[1] - phis[0]
        qs = qp * np.sin(phis)
        denom = np.sqrt(1.0 + 0.5 * eps_val * (qp * qp + qs * qs))
        # 中点則（端点特異点が完全に消えているので高精度）
        phis_m = 0.5 * (phis[:-1] + phis[1:])
        qs_m = qp * np.sin(phis_m)
        denom_m = np.sqrt(1.0 + 0.5 * eps_val * (qp * qp + qs_m * qs_m))
        return 4.0 * float(np.sum(1.0 / denom_m) * dphi)

    def action_quad(eps_val, E_val):
        if eps_val == 0.0:
            qp = math.sqrt(2.0 * E_val)
        else:
            qp = math.sqrt((-1.0 + math.sqrt(1.0 + 4.0 * eps_val * E_val)) / eps_val)
        phis = np.linspace(0.0, 0.5 * math.pi, 4001)
        dphi = phis[1] - phis[0]
        phis_m = 0.5 * (phis[:-1] + phis[1:])
        qs_m = qp * np.sin(phis_m)
        integrand = (qp * np.cos(phis_m))**2 * np.sqrt(1.0 + 0.5 * eps_val * (qp * qp + qs_m * qs_m))
        return (2.0 / math.pi) * float(np.sum(integrand) * dphi)

    # 作用変数と dJ/dE = T/(2pi) の確認
    dE = 1e-5
    dJdE = (action_quad(eps, E + dE) - action_quad(eps, E - dE)) / (2.0 * dE)
    T_val = period_quad(eps, E)
    assert abs(dJdE - T_val / TWO_PI) < 1e-7

    # 固定 J = 1.0 での 1次振動数シフト (dw/deps)|_{eps=0} = 3/4 * J
    J_target = 1.0
    def w_at_J(eps_val):
        # 二分法で E(J_target) を求める
        lo, hi = 0.5, 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if action_quad(eps_val, mid) < J_target:
                lo = mid
            else:
                hi = mid
        return TWO_PI / period_quad(eps_val, 0.5 * (lo + hi))

    slope_num = (w_at_J(eps) - w_at_J(0.0)) / eps
    slope_theo = 0.75 * J_target
    assert abs(slope_num - slope_theo) < 0.01, f"slope_num={slope_num}, theo={slope_theo}"

    # 方法B: 速度ベレ法で E=1.0, eps=0.04 の周期を直接測定
    eps_b = 0.04
    qp_b = math.sqrt((-1.0 + math.sqrt(1.0 + 4.0 * eps_b * E)) / eps_b)
    dt = 0.002
    n_steps = 80000
    q, p = qp_b, 0.0
    crossings = []
    for i in range(n_steps):
        t = i * dt
        p_half = p - 0.5 * dt * (q + eps_b * q**3)
        q_new = q + dt * p_half
        p_new = p_half - 0.5 * dt * (q_new + eps_b * q_new**3)
        if q < 0.0 and q_new >= 0.0:
            frac = -q / (q_new - q)
            crossings.append(t + frac * dt)
        q, p = q_new, p_new
    T_ode = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    T_q = period_quad(eps_b, E)
    w_ode = TWO_PI / T_ode
    w_q = TWO_PI / T_q
    w_pert_E = 1.0 + (3.0 / 4.0) * eps_b * E
    assert abs(T_ode - T_q) < 1e-4
    # O(eps^2) の残差（eps=0.04 で約 -1.58e-3）を見込んで 2e-3 で確認
    assert abs(w_ode - w_pert_E) < 2e-3
    slope_E = (TWO_PI / period_quad(0.005, E) - 1.0) / 0.005
    assert abs(slope_E - 0.75 * E) < 0.01

    # 演習 A2: 3次の摂動 H = p^2/2 + q^2/2 + eps*q^3 の1次のずれは 0
    def period_cubic(eps_val, E_val):
        # q^2/2 + eps*q^3 = E の2つの根 q_- < 0 < q_+ をニュートン法で求める
        def U(q):
            return 0.5 * q * q + eps_val * q**3
        def dU(q):
            return q + 3.0 * eps_val * q * q
        qp = math.sqrt(2.0 * E_val)
        qm = -math.sqrt(2.0 * E_val)
        for _ in range(30):
            qp -= (U(qp) - E_val) / dU(qp)
            qm -= (U(qm) - E_val) / dU(qm)
        mid = 0.5 * (qp + qm)
        half = 0.5 * (qp - qm)
        phis = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 4001)
        dphi = phis[1] - phis[0]
        phis_m = 0.5 * (phis[:-1] + phis[1:])
        qs_m = mid + half * np.sin(phis_m)
        rad = np.maximum(2.0 * (E_val - U(qs_m)), 1e-30)
        return 2.0 * float(np.sum(half * np.cos(phis_m) / np.sqrt(rad)) * dphi)

    w_c_pos = TWO_PI / period_cubic(0.01, 0.5)
    w_c_neg = TWO_PI / period_cubic(-0.01, 0.5)
    # 対称性から1次項は 0（2次項は eps^2 の桁）
    assert abs(w_c_pos - 1.0) < 1e-3
    assert abs(w_c_pos - w_c_neg) < 1e-6

    # 演習 B1: H = p^2/2 + q^2/2 + eps*q^6 -> <sin^6> = 5/16, <H1> = (5/2) J^3, dw = (15/2) eps J^2
    # 直接確認: 1周期平均
    ths = np.linspace(0.0, TWO_PI, 10000, endpoint=False)
    avg_sin6 = float(np.mean(np.sin(ths) ** 6))
    assert abs(avg_sin6 - 5.0 / 16.0) < 1e-12
    print(
        f"[PASS] check_3: q4 dw/deps(J=1)={slope_num:.5f} (theo 0.75), "
        f"ODE w={w_ode:.6f} vs quad {w_q:.6f} vs 1st-ord {w_pert_E:.6f}, "
        f"q3 |w(0.01)-w(-0.01)|={abs(w_c_pos-w_c_neg):.2e}"
    )


def check_4_standard_map():
    """(4) 標準写像の面積保存（解析 & 有限差分）と固定点 (0,0), (pi,0) の型。"""
    def F(th, p, K):
        pn = p + K * math.sin(th)
        tn = th + pn
        return tn, pn

    def DF_fd(th, p, K, h=1e-7):
        t_xp, p_xp = F(th + h, p, K)
        t_xm, p_xm = F(th - h, p, K)
        t_yp, p_yp = F(th, p + h, K)
        t_ym, p_ym = F(th, p - h, K)
        return np.array([
            [(t_xp - t_xm) / (2.0 * h), (t_yp - t_ym) / (2.0 * h)],
            [(p_xp - p_xm) / (2.0 * h), (p_yp - p_ym) / (2.0 * h)],
        ])

    # 面積保存
    for K in [0.0, 0.5, 1.3, 4.5]:
        for th, p in [(0.0, 0.0), (math.pi, 0.0), (1.23, 2.34)]:
            J = DF_fd(th, p, K)
            assert abs(np.linalg.det(J) - 1.0) < 1e-8
            tr = float(np.trace(J))
            if (th, p) == (0.0, 0.0):
                assert abs(tr - (2.0 + K)) < 1e-8
                if K > 0.0:
                    eigs = np.linalg.eigvals(J)
                    assert all(abs(e.imag) < 1e-8 for e in eigs)
                    assert max(abs(eigs)) > 1.0
            elif (th, p) == (math.pi, 0.0):
                assert abs(tr - (2.0 - K)) < 1e-8
                eigs = np.linalg.eigvals(J)
                if 0.0 < K < 4.0:
                    assert all(abs(abs(e) - 1.0) < 1e-7 for e in eigs)
                    assert max(abs(e.imag) for e in eigs) > 1e-3
                elif K > 4.0:
                    assert all(abs(e.imag) < 1e-8 for e in eigs)
                    assert max(abs(eigs)) > 1.0
    # 演習 A3: 逆写像が元に戻ることを確認
    K = 1.7
    th, p = 1.1, -0.8
    tn, pn = F(th, p, K)
    th_back = tn - pn
    p_back = pn - K * math.sin(th_back)
    assert abs(th_back - th) < 1e-14 and abs(p_back - p) < 1e-14
    print("[PASS] check_4: area preservation det=1, fixed points (0,0) & (pi,0) types, inverse map")


def check_5_lyapunov_sum_zero():
    """(5) QR 分解で2つのリヤプノフ指数を求め、和が 0 になることと K=0 で両方 0 を確認。"""
    def two_lyap(K, th0, p0, n_steps):
        th, p = th0, p0
        Q = np.eye(2)
        s = np.zeros(2)
        for _ in range(n_steps):
            c = K * math.cos(th)
            DF = np.array([[1.0 + c, 1.0], [c, 1.0]])
            Q, R = np.linalg.qr(DF @ Q)
            s += np.log(np.abs(np.diag(R)))
            p = p + K * math.sin(th)
            th = (th + p) % TWO_PI
        return s / n_steps

    l0 = two_lyap(0.0, 0.0, TWO_PI * PHI, 5000)
    assert max(abs(l0)) < 0.005
    assert abs(l0[0] + l0[1]) < 1e-12

    l2 = two_lyap(2.0, 0.1, 0.0, 10000)
    assert l2[0] > 0.1 and l2[1] < -0.1
    assert abs(l2[0] + l2[1]) < 1e-12

    l5 = two_lyap(5.0, 0.1, 0.0, 10000)
    assert l5[0] > 0.5 and l5[1] < -0.5
    assert abs(l5[0] + l5[1]) < 1e-12
    print(
        f"[PASS] check_5: K=0 -> ({l0[0]:.5f}, {l0[1]:.5f}) sum={l0.sum():.1e}; "
        f"K=2 -> ({l2[0]:.5f}, {l2[1]:.5f}) sum={l2.sum():.1e}; "
        f"K=5 -> ({l5[0]:.5f}, {l5[1]:.5f}) sum={l5.sum():.1e}"
    )


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    check_1_homological_eq()
    check_2_diophantine()
    check_3_anharmonic_freq()
    check_4_standard_map()
    check_5_lyapunov_sum_zero()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
