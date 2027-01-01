"""第4章「パターン選択と弱非線形解析」の検算スクリプト。

本文・例題・演習解答に登場する恒等式・閉じた解・平衡点・安定性境界・
多重尺度展開の係数・固有値を、本文の式を写すのとは別の方法（数値積分、
数値微分、細かい格子走査、記号計算など）で検証する。不一致なら非0で終了する。

使い方:
    PYTHONIOENCODING=utf-8 python verify/check_ch04.py
"""
import math
import numpy as np


def rk4_scalar(f, y0, t_end, n_steps):
    dt = t_end / n_steps
    y = y0
    for i in range(n_steps):
        t = i * dt
        k1 = f(t, y)
        k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = f(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def check_stuart_landau():
    """(1) スチュアート・ランダウ方程式 A' = sigma*A - g*A^3 の閉じた解と漸近挙動。"""
    # 超臨界 g > 0
    for sigma, g, A0, t_end in [
        (0.5, 2.0, 0.1, 4.0),
        (0.5, 2.0, -1.2, 4.0),
        (0.0, 1.5, 0.8, 5.0),
        (-0.4, 1.0, 1.5, 3.0),
    ]:
        def rhs(t, A, s=sigma, gg=g):
            return s * A - gg * A**3

        y_num = rk4_scalar(rhs, A0, t_end, 2000)
        if sigma != 0.0:
            denom = g / sigma + (1.0 / (A0**2) - g / sigma) * math.exp(-2.0 * sigma * t_end)
            y_ex = math.copysign(1.0 / math.sqrt(denom), A0)
        else:
            y_ex = math.copysign(1.0 / math.sqrt(1.0 / (A0**2) + 2.0 * g * t_end), A0)
        err = abs(y_num - y_ex)
        assert err < 1e-10, f"SL mismatch: {sigma},{g},{A0} err={err}"

    # 収束速度の確認: sigma > 0 では A(t) - A* ~ C * exp(-2*sigma*t)
    sigma, g, A0 = 0.5, 2.0, 0.1
    A_star = math.sqrt(sigma / g)
    t1, t2 = 12.0, 14.0
    def exact_sl(t):
        d = g / sigma + (1.0 / A0**2 - g / sigma) * math.exp(-2.0 * sigma * t)
        return 1.0 / math.sqrt(d)
    rate_est = -math.log((A_star - exact_sl(t2)) / (A_star - exact_sl(t1))) / (t2 - t1)
    assert abs(rate_est - 2.0 * sigma) < 1e-4, f"SL rate={rate_est}"

    # sigma = 0 では A(t) ~ 1/sqrt(2*g*t)
    g = 1.5
    t_big = 1e4
    A_big = 1.0 / math.sqrt(1.0 / (0.8**2) + 2.0 * g * t_big)
    ratio = A_big * math.sqrt(2.0 * g * t_big)
    assert abs(ratio - 1.0) < 1e-4, f"SL sigma=0 ratio={ratio}"

    # 亜臨界 g < 0, sigma < 0: 爆発時刻の検証
    sigma, g = -1.0, -2.0  # A' = -A + 2A^3, threshold sqrt(sigma/g) = 1/sqrt(2)
    thresh = math.sqrt(sigma / g)
    A0 = 1.0  # > 1/sqrt(2)
    # 爆発時刻: g/sigma + (1/A0^2 - g/sigma) exp(-2*sigma*t*) = 0
    # => exp(-2*sigma*t*) = (g/sigma) / (g/sigma - 1/A0^2)
    ratio_t = (g / sigma) / (g / sigma - 1.0 / A0**2)
    t_blow = -math.log(ratio_t) / (2.0 * sigma)
    assert abs(t_blow - 0.5 * math.log(2.0)) < 1e-12
    # t_blow の手前までは有限で閉じた解と一致
    t_test = 0.8 * t_blow
    y_num = rk4_scalar(lambda t, A: sigma * A - g * A**3, A0, t_test, 4000)
    d = g / sigma + (1.0 / A0**2 - g / sigma) * math.exp(-2.0 * sigma * t_test)
    assert d > 0
    y_ex = 1.0 / math.sqrt(d)
    assert abs(y_num - y_ex) < 1e-9
    # threshold 未満なら 0 に減衰
    y_sub = rk4_scalar(lambda t, A: sigma * A - g * A**3, 0.99 * thresh, 20.0, 2000)
    assert abs(y_sub) < 1e-5
    print("[OK] Stuart-Landau closed form, rates, and blowup time")


def check_cubic_quintic():
    """(2) A' = sigma*A + a*A^3 - A^5 (a>0) の平衡点・安定性・マクスウェル点・ポテンシャル。"""
    for a in [0.5, 1.0, 2.0, 3.0]:
        sigma_sn = -a**2 / 4.0
        sigma_M = -3.0 * a**2 / 16.0

        def V(A, s, aa=a):
            return -0.5 * s * A**2 - 0.25 * aa * A**4 + (1.0 / 6.0) * A**6

        def f(A, s, aa=a):
            return s * A + aa * A**3 - A**5

        # ポテンシャル V'(A) = -f(A) を数値微分で確認
        eps = 1e-6
        for A in [-1.5, -0.3, 0.4, 1.2]:
            dV = (V(A + eps, 0.1) - V(A - eps, 0.1)) / (2.0 * eps)
            assert abs(dV + f(A, 0.1)) < 1e-8

        # マクスウェル点で V(A_+) == V(0) == 0 かつ f(A_+) == 0
        disc_M = a**2 + 4.0 * sigma_M
        assert abs(disc_M - a**2 / 4.0) < 1e-12
        A_plus_sq = (a + math.sqrt(disc_M)) / 2.0
        assert abs(A_plus_sq - 3.0 * a / 4.0) < 1e-12
        A_plus = math.sqrt(A_plus_sq)
        assert abs(f(A_plus, sigma_M)) < 1e-12
        assert abs(V(A_plus, sigma_M) - V(0.0, sigma_M)) < 1e-12

        # 数値的に V(A_+) = 0 の根を探して sigma_M と一致するか確認
        lo, hi = sigma_sn, 0.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            Ap = math.sqrt((a + math.sqrt(max(0.0, a**2 + 4.0 * mid))) / 2.0)
            if V(Ap, mid) > 0:
                lo = mid
            else:
                hi = mid
        assert abs(0.5 * (lo + hi) - sigma_M) < 1e-12

        # 安定性符号を数値微分 f'(A) で検証
        for s in [sigma_sn - 0.1, 0.5 * sigma_sn, 0.5]:
            fp0 = (f(eps, s) - f(-eps, s)) / (2.0 * eps)
            if s < 0:
                assert fp0 < 0
            else:
                assert fp0 > 0
            if s > sigma_sn:
                Ap = math.sqrt((a + math.sqrt(a**2 + 4.0 * s)) / 2.0)
                fpp = (f(Ap + eps, s) - f(Ap - eps, s)) / (2.0 * eps)
                assert abs(f(Ap, s)) < 1e-10
                assert fpp < 0  # 上枝は安定
                if s < 0:
                    Am = math.sqrt((a - math.sqrt(a**2 + 4.0 * s)) / 2.0)
                    fpm = (f(Am + eps, s) - f(Am - eps, s)) / (2.0 * eps)
                    assert abs(f(Am, s)) < 1e-10
                    assert fpm > 0  # 中間枝は不安定

    # 本文・例題・演習の具体値 (a = 2): 平衡点を多項式の根として数値で求める
    def positive_roots(s):
        rs = np.roots([-1.0, 0.0, 2.0, 0.0, s, 0.0])
        return sorted(r.real for r in rs if abs(r.imag) < 1e-6 and r.real > 1e-6)

    assert len(positive_roots(-1.0 - 1e-4)) == 0 and len(positive_roots(-1.0 + 1e-4)) == 2  # sigma_sn = -1
    Am, Ap = positive_roots(-0.75)
    assert abs(Ap - math.sqrt(1.5)) < 1e-10 and abs(Am - math.sqrt(0.5)) < 1e-10
    grid = np.linspace(0.0, Ap, 20001)  # V(A_+) = -int_0^{A_+} f dA = 0 がマクスウェル点
    fv = -0.75 * grid + 2.0 * grid**3 - grid**5
    assert abs(np.sum(0.5 * (fv[1:] + fv[:-1]) * np.diff(grid))) < 1e-8

    # 定理 (c): 固定した sigma での長時間の行き先
    for s, A0, target in [(0.3, 0.01, None), (-1.2, 2.0, 0.0), (-0.75, 0.75, math.sqrt(1.5)), (-0.75, 0.65, 0.0)]:
        end = rk4_scalar(lambda t, A, ss=s: ss * A + 2.0 * A**3 - A**5, A0, 200.0, 20000)
        if target is None:
            target = positive_roots(s)[-1]
        assert abs(end - target) < 1e-6, (s, A0, end)
    print("[OK] Cubic-quintic equilibria, stability, potential, Maxwell point")


def check_lyapunov_and_truncation():
    """(3) リヤプノフ汎関数の微分 (dF/dt = -int u_t^2 dx) と (4) 1モード射影係数 3/4。"""
    # (3) 複数の滑らかな周期関数で F[u] の時間微分を擬スペクトルで検証
    N = 128
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    k = np.fft.fftfreq(N, d=1.0 / N)  # 周期 2pi なので整数波数

    def apply_L(u, eps):
        u_hat = np.fft.fft(u)
        return np.fft.ifft((eps - (1.0 - k**2)**2) * u_hat).real

    def lyap_F(u, eps):
        u_hat = np.fft.fft(u)
        op_u = np.fft.ifft((1.0 - k**2) * u_hat).real
        integrand = -0.5 * eps * u**2 + 0.5 * op_u**2 + 0.25 * u**4
        return (2.0 * np.pi / N) * np.sum(integrand)

    for eps, u0 in [
        (0.2, 0.7 * np.cos(x) + 0.3 * np.sin(2 * x) - 0.2 * np.cos(3 * x)),
        (-0.1, 0.5 * np.cos(x) + 0.4 * np.cos(2 * x + 0.5)),
    ]:
        u_t = apply_L(u0, eps) - u0**3
        dt = 1e-6
        dF_num = (lyap_F(u0 + dt * u_t, eps) - lyap_F(u0 - dt * u_t, eps)) / (2.0 * dt)
        dF_ex = -(2.0 * np.pi / N) * np.sum(u_t**2)
        assert abs(dF_num - dF_ex) < 1e-8 * (1.0 + abs(dF_ex)), f"{dF_num} vs {dF_ex}"

    # (4) 1モード射影係数: (1/pi) int_0^{2pi} cos^3(x) cos(x) dx = 3/4
    x_q = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    proj = (2.0 / len(x_q)) * np.sum(np.cos(x_q)**4)
    assert abs(proj - 0.75) < 1e-13
    # cos(3x) への射影は 1/4
    proj3 = (2.0 / len(x_q)) * np.sum(np.cos(x_q)**3 * np.cos(3.0 * x_q))
    assert abs(proj3 - 0.25) < 1e-13
    # 他のモード (例 cos 2x, sin x) は 0
    assert abs((2.0 / len(x_q)) * np.sum(np.cos(x_q)**3 * np.cos(2.0 * x_q))) < 1e-13
    assert abs((2.0 / len(x_q)) * np.sum(np.cos(x_q)**3 * np.sin(x_q))) < 1e-13

    # 振幅 2*sqrt(eps/3) の具体値
    for eps in [0.01, 0.04, 0.09]:
        amp = 2.0 * math.sqrt(eps / 3.0)
        assert abs(eps * amp - 0.75 * amp**3) < 1e-15
    assert abs(2.0 * math.sqrt(0.01 / 3.0) - 0.11547005383792515) < 1e-12
    assert abs(2.0 * math.sqrt(0.04 / 3.0) - 0.2309401076758503) < 1e-12
    assert abs(2.0 * math.sqrt(0.09 / 3.0) - 0.34641016151377546) < 1e-12
    print("[OK] Lyapunov derivative and single-mode projection coefficients")


def check_eckhaus():
    """(5) 実係数ギンツブルグ・ランダウ方程式 A_T = A + A_XX - |A|^2 A のエックハウス不安定性。"""
    # 平面波 A = r0 * exp(i*q*X), r0 = sqrt(1 - q^2), q^2 < 1
    # 複素摂動 A = (r0 + u + i*v) * exp(i*q*X) で線形化して数値ヤコビアンから固有値を直接計算
    def max_growth_numerical(q, ell):
        r0 = math.sqrt(1.0 - q**2)
        # モード ell での (u_hat, v_hat) 2x2 行列を直接差分で構築
        # A_T = A + A_XX - |A|^2 A
        # u_T = (1 - q^2 - 3r0^2 - ell^2) u - 2q(i*ell) v  -> wait: d_X(u+iv) -> i*ell (u+iv)
        # 複素 2x2: [u, v]^T (exp(i*ell*X) の係数)
        M = np.array([
            [1.0 - q**2 - 3.0 * r0**2 - ell**2, -2.0 * 1j * q * ell],
            [2.0 * 1j * q * ell, 1.0 - q**2 - r0**2 - ell**2],
        ], dtype=complex)
        # 検算: u_hat, v_hat の式と A = (r0 + dA) exp(iqX), dA = a_+ e^{i ell X} + conj(a_-) e^{-i ell X}
        # が同じ固有値を与えることを確認
        M_pm = np.array([
            [1.0 - (q + ell)**2 - 2.0 * r0**2, -r0**2],
            [-r0**2, 1.0 - (q - ell)**2 - 2.0 * r0**2],
        ], dtype=float)
        ev1 = np.linalg.eigvals(M)
        ev2 = np.linalg.eigvals(M_pm)
        assert np.max(np.abs(np.sort(ev1.real) - np.sort(ev2.real))) < 1e-12
        assert np.max(np.abs(ev1.imag)) < 1e-12
        return float(np.max(ev2.real))

    # 細かい格子走査: 境界 q^2 = 1/3 から delta = 0.005 離れた点で完全一致
    q_crit = 1.0 / math.sqrt(3.0)
    ells = np.concatenate([
        np.linspace(1e-4, 0.05, 100),
        np.linspace(0.05, 2.5, 200),
    ])
    delta = 0.005
    for q in np.linspace(-0.98, 0.98, 197):
        if abs(q**2 - 1.0 / 3.0) < delta:
            continue
        max_ev = max(max_growth_numerical(q, ell) for ell in ells)
        if q**2 < 1.0 / 3.0:
            assert max_ev < 0.0, f"Expected stable at q={q}, got {max_ev}"
        else:
            assert max_ev > 0.0, f"Expected unstable at q={q}, got {max_ev}"

    # 境界 q^2 = 1/3 ちょうどで max_ev(ell) < 0 (all ell > 0) かつ lim_{ell->0} mu_+/ell^4 = -3/4
    for ell in [1e-3, 1e-2, 0.1, 0.5, 1.0]:
        ev = max_growth_numerical(q_crit, ell)
        assert ev < 0.0, f"At critical q, ell={ell}, ev={ev}"
    ell_s = 1e-2
    ev_s = max_growth_numerical(q_crit, ell_s)
    # 展開: r0^2 = 2/3, tr = -2*r0^2 - 2*ell^2, det = ell^2 * (ell^2 + 2*(1 - 3q^2))
    # q^2 = 1/3 => det = ell^4, tr -> -4/3 => mu_+ ~ -ell^4 / (4/3) = -3/4 * ell^4
    assert abs(ev_s / (ell_s**4) - (-0.75)) < 1e-3, f"ev_s/ell^4={ev_s/ell_s**4}"

    # q = 0.7 (q^2 = 0.49 > 1/3) での具体値確認
    q = 0.7
    r02 = 1.0 - q**2
    ell = 0.2
    ev_num = max_growth_numerical(q, ell)
    # 2次方程式: mu^2 + (2*r02 + 2*ell^2)*mu + ell^2*(ell^2 + 2*(1 - 3*q^2)) = 0
    b = 2.0 * (r02 + ell**2)
    c = ell**2 * (ell**2 + 2.0 * (1.0 - 3.0 * q**2))
    ev_quad = (-b + math.sqrt(b**2 - 4.0 * c)) / 2.0
    assert abs(ev_num - ev_quad) < 1e-12
    assert ev_num > 0.0

    # 長波長不安定化の範囲: 0 < ell^2 < 2*(3*q^2 - 1)
    ell_max = math.sqrt(2.0 * (3.0 * q**2 - 1.0))
    assert max_growth_numerical(q, 0.99 * ell_max) > 0.0
    assert max_growth_numerical(q, 1.01 * ell_max) < 0.0

    # スウィフト・ホーエンバーグ方程式との対応: X = 2*tilde_X なので k = 1 + eps^{1/2} * q / 2
    # 存在帯: |k-1| < sqrt(eps)/2, 安定帯: |k-1| <= sqrt(eps)/(2*sqrt(3))
    for eps in [0.01, 0.04, 0.09]:
        half_ex = 0.5 * math.sqrt(eps)
        half_st = half_ex / math.sqrt(3.0)
        assert abs(half_st / half_ex - 1.0 / math.sqrt(3.0)) < 1e-14
        # 端での線形成長率 eps - (1 - k^2)^2 = eps - (2(k-1) + (k-1)^2)^2 ~ eps - 4*(k-1)^2 = 0
        k_edge = 1.0 + half_ex
        lin_edge = eps - (1.0 - k_edge**2)**2
        assert abs(lin_edge) < 2.0 * eps**1.5

    # 実数値チェック: 1/sqrt(3)
    assert abs(1.0 / math.sqrt(3.0) - 0.5773502691896258) < 1e-12
    print("[OK] Eckhaus instability condition, equality case, SH mapping")


def check_multiscale_coeffs():
    """(6) 多重尺度展開の係数 4 と 3 を、SH 方程式の分散関係と 1 モード展開・3倍波消去で検算。"""
    # 線形演算子 L_0 = -(1 + d_x^2)^2 を e^{i(1+delta)x} に作用させた係数:
    # -(1 - (1+delta)^2)^2 = -(2*delta + delta^2)^2 = -4*delta^2 - 4*delta^3 - delta^4
    # => delta^2 の係数は -4 なので、d_x -> d_x + eps^{1/2} d_X で +4 A_{XX} e^{ix} が出る!
    delta = 1e-4
    # 数値2階微分で -(1 - k^2)^2 の k=1 での 2階微分/2! を確認
    def disp(k):
        return -(1.0 - k**2)**2
    d2 = (disp(1.0 + delta) - 2.0 * disp(1.0) + disp(1.0 - delta)) / (delta**2)
    c_diff = 0.5 * d2
    assert abs(c_diff - (-4.0)) < 1e-5, f"c_diff={c_diff}"

    # 3次項 -(u_1)^3 の e^{ix} の係数: u_1 = A e^{ix} + conj(A) e^{-ix}
    # ランダムな複素 A でフーリエ係数を数値計算
    N = 128
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    for A in [0.5 + 0.3j, -0.7 + 0.2j, 1.0 + 0.0j]:
        u1 = (A * np.exp(1j * x) + np.conj(A) * np.exp(-1j * x)).real
        rhs = -(u1**3)
        c1 = np.sum(rhs * np.exp(-1j * x)) / N
        c3 = np.sum(rhs * np.exp(-3j * x)) / N
        assert abs(c1 - (-3.0 * (abs(A)**2) * A)) < 1e-12
        assert abs(c3 - (-(A**3))) < 1e-12
        # 他のモードは 0
        hat = np.fft.fft(rhs) / N
        hat[1] = 0
        hat[-1] = 0
        hat[3] = 0
        hat[-3] = 0
        assert np.max(np.abs(hat)) < 1e-12

    # 1モード展開 u = a(t) cos(x) = (a/2) e^{ix} + (a/2) e^{-ix} => A = a/2 (実)
    # A_T = A - 3|A|^2 A, T = eps*t => eps*(a'/eps)/2 = a/2 - 3*(a/2)^3
    # => a' = eps*a - (3/4)*a^3  (ここで A は eps^{-1/2} スケールされているので a = 2*eps^{1/2}*A)
    eps = 0.04
    A_stat = 1.0 / math.sqrt(3.0)
    a_from_A = 2.0 * math.sqrt(eps) * A_stat
    a_from_1mode = 2.0 * math.sqrt(eps / 3.0)
    assert abs(a_from_A - a_from_1mode) < 1e-15

    # スケール変換 A_T = A + 4 A_{XX} - 3 |A|^2 A -> tilde{A}_T = tilde{A} + tilde{A}_{tilde{X}tilde{X}} - |tilde{A}|^2 tilde{A}
    # X = 2 * tilde{X}, A = tilde{A} / sqrt(3)
    # 平面波 At = sqrt(1-q^2) e^{iq Xt} を A(X) = At(X/2)/sqrt(3) に戻し、
    # A_T = A + 4 A_XX - 3|A|^2 A の定常解になることを差分で確かめる
    for q in [0.3, 0.7]:
        def A_of(X, qq=q):
            return math.sqrt(1.0 - qq**2) * np.exp(1j * qq * X / 2.0) / math.sqrt(3.0)
        X0, d = 0.37, 1e-4
        A0v = A_of(X0)
        Axx = (A_of(X0 + d) - 2.0 * A0v + A_of(X0 - d)) / d**2
        assert abs(A0v + 4.0 * Axx - 3.0 * abs(A0v)**2 * A0v) < 1e-6

    # e^{3ix} の項: L_0 u_3 + (-u_1^3 の 3x 成分) = 0 を数値で解くと u_3 の係数は -A^3/64
    wave = np.fft.fftfreq(N, d=1.0 / N)
    A = 0.5 + 0.3j
    u1 = 2.0 * (A * np.exp(1j * x)).real
    forcing = np.fft.fft(u1**3)[3] / N
    assert abs(forcing / (-(1.0 - wave[3]**2)**2) - (-A**3 / 64.0)) < 1e-12
    # 1モード値への相対補正 eps/384: cos x, cos 3x, ... の定常解をニュートン法で解く
    modes = np.arange(1, 10, 2)
    xx = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    C = np.cos(np.outer(xx, modes))
    for eps_ in [0.01, 0.04, 0.09]:
        a_star = 2.0 * math.sqrt(eps_ / 3.0)
        coef = np.zeros(len(modes))
        coef[0] = a_star
        for _ in range(20):
            u = C @ coef
            res = (eps_ - (1.0 - modes**2)**2) * coef - (2.0 / len(xx)) * (C.T @ u**3)
            jac = np.diag(eps_ - (1.0 - modes**2)**2) - (2.0 / len(xx)) * (C.T @ (3.0 * u[:, None]**2 * C))
            coef = coef - np.linalg.solve(jac, res)
        assert abs((coef[0] / a_star - 1.0) / (eps_ / 384.0) - 1.0) < 0.02
        assert abs(coef[1] / (-coef[0]**3 / 256.0) - 1.0) < 0.02
    print("[OK] Multiscale expansion coefficients (4, 3, 64) and rescaling")


def check_stripes_hexagons():
    """(8) 平面での縞と六角形の振幅方程式: 実3次元の固有値・境界と複素6次元の数値確認。"""
    def rhs_real(A, sigma, gamma, h):
        A1, A2, A3 = A
        s1 = A1**2 + h * (A2**2 + A3**2)
        s2 = A2**2 + h * (A3**2 + A1**2)
        s3 = A3**2 + h * (A1**2 + A2**2)
        return np.array([
            sigma * A1 + gamma * A2 * A3 - s1 * A1,
            sigma * A2 + gamma * A3 * A1 - s2 * A2,
            sigma * A3 + gamma * A1 * A2 - s3 * A3,
        ], dtype=float)

    def num_jac_real(A, sigma, gamma, h, eps=1e-6):
        J = np.zeros((3, 3), dtype=float)
        for j in range(3):
            e = np.zeros(3)
            e[j] = eps
            J[:, j] = (rhs_real(A + e, sigma, gamma, h) - rhs_real(A - e, sigma, gamma, h)) / (2.0 * eps)
        return J

    # 複数の (gamma, h) で縞・六角形の平衡点・固有値・安定性境界を照合
    for gamma in [0.5, 1.0, -0.8]:
        for h in [1.5, 2.0, 3.0]:
            sig0 = -(gamma**2) / (4.0 * (1.0 + 2.0 * h))
            sigs = (gamma**2) / ((h - 1.0)**2)
            sigh = (h + 2.0) * (gamma**2) / ((h - 1.0)**2)
            assert sig0 < 0.0 < sigs < sigh

            # 縞 (sqrt(sigma), 0, 0)
            for s in [0.5 * sigs, 0.98 * sigs, 1.02 * sigs, 2.0 * sigs]:
                As = np.array([math.sqrt(s), 0.0, 0.0])
                assert np.linalg.norm(rhs_real(As, s, gamma, h)) < 1e-12
                ev_num = np.sort(np.linalg.eigvals(num_jac_real(As, s, gamma, h)).real)
                ev_th = np.sort([
                    -2.0 * s,
                    (1.0 - h) * s + abs(gamma) * math.sqrt(s),
                    (1.0 - h) * s - abs(gamma) * math.sqrt(s),
                ])
                assert np.max(np.abs(ev_num - ev_th)) < 1e-7, f"Stripe ev {ev_num} vs {ev_th}"
                if s < sigs:
                    assert ev_num[-1] > 0.0
                else:
                    assert ev_num[-1] < 0.0

            # 六角形 (A_+, A_+, A_+) for gamma>0, or (A_-, A_-, A_-) for gamma<0 (the stable-possible branch)
            sgn = 1.0 if gamma > 0 else -1.0
            for s in [0.95 * sig0 + 0.05 * sigh, 0.0, 0.5 * sigs, 0.98 * sigh, 1.02 * sigh, 1.5 * sigh]:
                if s <= sig0:
                    continue
                disc = gamma**2 + 4.0 * (1.0 + 2.0 * h) * s
                A_big = (gamma + sgn * math.sqrt(disc)) / (2.0 * (1.0 + 2.0 * h))
                Ah = np.array([A_big, A_big, A_big])
                assert np.linalg.norm(rhs_real(Ah, s, gamma, h)) < 1e-12
                ev_num = np.sort(np.linalg.eigvals(num_jac_real(Ah, s, gamma, h)).real)
                mu_r = gamma * A_big - 2.0 * (1.0 + 2.0 * h) * A_big**2
                mu_t = 2.0 * A_big * ((h - 1.0) * A_big - gamma)
                ev_th = np.sort([mu_r, mu_t, mu_t])
                assert np.max(np.abs(ev_num - ev_th)) < 1e-7, f"Hex ev {ev_num} vs {ev_th}"
                if s < sigh:
                    assert ev_num[-1] < 0.0
                else:
                    assert ev_num[-1] > 0.0

            # 六角形のもう一方の枝 (A_small): sigma_0 < s < 0 では不安定 (mu_r > 0), s > 0 では不安定 (mu_t > 0)
            for s in [0.5 * sig0, 0.5 * sigs, 1.2 * sigh]:
                disc = gamma**2 + 4.0 * (1.0 + 2.0 * h) * s
                A_sm = (gamma - sgn * math.sqrt(disc)) / (2.0 * (1.0 + 2.0 * h))
                Ah = np.array([A_sm, A_sm, A_sm])
                assert np.linalg.norm(rhs_real(Ah, s, gamma, h)) < 1e-12
                ev_num = np.sort(np.linalg.eigvals(num_jac_real(Ah, s, gamma, h)).real)
                assert ev_num[-1] > 0.0

    # 例示パラメータ (gamma=1, h=2) の数値を確認
    gamma, h = 1.0, 2.0
    assert abs(-(gamma**2) / (4.0 * (1.0 + 2.0 * h)) - (-0.05)) < 1e-15
    assert abs((gamma**2) / ((h - 1.0)**2) - 1.0) < 1e-15
    assert abs((h + 2.0) * (gamma**2) / ((h - 1.0)**2) - 4.0) < 1e-15

    # gamma = 0 (u -> -u 対称性あり): 縞は全 sigma>0 で安定、六角形は常に不安定 (mu_t > 0)
    for h in [1.5, 2.0, 3.0]:
        for s in [0.05, 0.5, 2.0]:
            As = np.array([math.sqrt(s), 0.0, 0.0])
            ev_s = np.linalg.eigvals(num_jac_real(As, s, 0.0, h)).real
            assert np.all(ev_s < 0.0)
            A_hex = math.sqrt(s / (1.0 + 2.0 * h))
            Ah = np.array([A_hex, A_hex, A_hex])
            ev_h = np.linalg.eigvals(num_jac_real(Ah, s, 0.0, h)).real
            assert np.max(ev_h) > 0.0

    # 複素6次元系の数値ヤコビアン確認（位相方向の安定性チェック、証明ではなく数値確認）
    def rhs_complex6(y, sigma, gamma, h):
        A = y[:3] + 1j * y[3:]
        dA = np.array([
            sigma * A[0] + gamma * np.conj(A[1] * A[2]) - (abs(A[0])**2 + h * (abs(A[1])**2 + abs(A[2])**2)) * A[0],
            sigma * A[1] + gamma * np.conj(A[2] * A[0]) - (abs(A[1])**2 + h * (abs(A[2])**2 + abs(A[0])**2)) * A[1],
            sigma * A[2] + gamma * np.conj(A[0] * A[1]) - (abs(A[2])**2 + h * (abs(A[0])**2 + abs(A[1])**2)) * A[2],
        ], dtype=complex)
        return np.concatenate([dA.real, dA.imag])

    def num_jac_c6(y, sigma, gamma, h, eps=1e-6):
        J = np.zeros((6, 6), dtype=float)
        for j in range(6):
            e = np.zeros(6)
            e[j] = eps
            J[:, j] = (rhs_complex6(y + e, sigma, gamma, h) - rhs_complex6(y - e, sigma, gamma, h)) / (2.0 * eps)
        return J

    # (gamma=1, h=2) で 6次元ヤコビアンを検査
    gamma, h = 1.0, 2.0
    # 縞 (sigma=2.0 > 1.0): 零固有値1個 (平行移動位相) + 残り5個は実部負
    y_s = np.array([math.sqrt(2.0), 0.0, 0.0, 0.0, 0.0, 0.0])
    ev_s6 = np.sort(np.linalg.eigvals(num_jac_c6(y_s, 2.0, gamma, h)).real)
    assert abs(ev_s6[-1]) < 1e-8 and ev_s6[-2] < -0.5, f"Stripe 6D ev={ev_s6}"
    # 縞 (sigma=0.5 < 1.0): 正の固有値あり
    y_s2 = np.array([math.sqrt(0.5), 0.0, 0.0, 0.0, 0.0, 0.0])
    ev_s6_u = np.sort(np.linalg.eigvals(num_jac_c6(y_s2, 0.5, gamma, h)).real)
    assert ev_s6_u[-1] > 0.0
    # 六角形 (sigma=2.0 < 4.0): 零固有値2個 (2次元並進位相) + 位相和方向 (-3*gamma*A < 0) + 振幅3個すべて負
    A_h = (gamma + math.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * 2.0)) / (2.0 * (1.0 + 2.0 * h))
    y_h = np.array([A_h, A_h, A_h, 0.0, 0.0, 0.0])
    ev_h6 = np.sort(np.linalg.eigvals(num_jac_c6(y_h, 2.0, gamma, h)).real)
    assert abs(ev_h6[-1]) < 1e-7 and abs(ev_h6[-2]) < 1e-7 and ev_h6[-3] < -0.1, f"Hex 6D ev={ev_h6}"
    # 六角形 (sigma=5.0 > 4.0): 正の固有値あり
    A_h2 = (gamma + math.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * 5.0)) / (2.0 * (1.0 + 2.0 * h))
    y_h2 = np.array([A_h2, A_h2, A_h2, 0.0, 0.0, 0.0])
    ev_h6_u = np.sort(np.linalg.eigvals(num_jac_c6(y_h2, 5.0, gamma, h)).real)
    assert ev_h6_u[-1] > 0.0
    # 定理 (d): 6次元の固有値 = 実3次元の固有値 + 虚部の3個
    for gamma in [1.0, 0.5, -0.8]:
        for h in [1.5, 2.0, 3.0]:
            for s in [0.5, 2.0, 5.0]:
                r = math.sqrt(s)
                tr = [(1.0 - h) * s + gamma * r, (1.0 - h) * s - gamma * r]
                cases = [([r, 0.0, 0.0], [-2.0 * s] + tr + [0.0] + tr)]
                for sg in [1.0, -1.0]:
                    A = (gamma + sg * math.sqrt(gamma**2 + 4.0 * (1.0 + 2.0 * h) * s)) / (2.0 * (1.0 + 2.0 * h))
                    mr = gamma * A - 2.0 * (1.0 + 2.0 * h) * A**2
                    mt = 2.0 * A * ((h - 1.0) * A - gamma)
                    cases.append(([A, A, A], [mr, mt, mt, -3.0 * gamma * A, 0.0, 0.0]))
                for a_eq, expect in cases:
                    y = np.array(list(a_eq) + [0.0, 0.0, 0.0])
                    assert np.linalg.norm(rhs_complex6(y, s, gamma, h)) < 1e-10
                    J6 = num_jac_c6(y, s, gamma, h)
                    assert np.max(np.abs(J6[:3, 3:])) < 1e-8 and np.max(np.abs(J6[3:, :3])) < 1e-8
                    got = np.sort(np.linalg.eigvals(J6).real)
                    assert np.max(np.abs(got - np.sort(expect))) < 1e-5, (gamma, h, s, got, expect)
    print("[OK] Stripes/hexagons real 3D stability bounds and complex 6D eigenvalues")


def check_exercises_numbers():
    """演習問題・解答の具体数値を検算。"""
    # A1: SL equation A' = 2A - 8A^3, A(0) = 1/4
    sigma, g, A0 = 2.0, 8.0, 0.25
    A_star = math.sqrt(sigma / g)
    assert abs(A_star - 0.5) < 1e-15
    # A(t) = 1 / sqrt(4 + 12*exp(-4t))
    t = 0.5
    y_num = rk4_scalar(lambda tt, A: 2.0 * A - 8.0 * A**3, A0, t, 2000)
    y_ex = 1.0 / math.sqrt(4.0 + 12.0 * math.exp(-4.0 * t))
    assert abs(y_num - y_ex) < 1e-10

    # A2 の値は check_cubic_quintic で方程式から確かめる

    # 例4.2: sigma=0.5, g=2, A0=0.1 の先端の差 -6 e^{-t}
    t_e = 8.0
    y_e = rk4_scalar(lambda tt, A: 0.5 * A - 2.0 * A**3, 0.1, t_e, 4000)
    assert abs((y_e - 0.5) / math.exp(-t_e) - (-6.0)) < 0.05

    # 図4.4 の説明: eps=0.04, 流れ0 の初期値での F(0) は約 46.4
    rng = np.random.default_rng(np.random.SeedSequence(202704).spawn(3)[0])
    u_init = 0.01 * rng.standard_normal(64)
    kk = np.fft.fftfreq(64, d=1.0 / 64)
    op0 = np.fft.ifft((1.0 - kk**2) * np.fft.fft(u_init)).real
    F0 = (2.0 * np.pi / 64) * np.sum(-0.5 * 0.04 * u_init**2 + 0.5 * op0**2 + 0.25 * u_init**4)
    assert abs(F0 - 46.4) < 0.1, F0

    # A3: Eckhaus for SH, eps = 0.04 => |k-1| < 0.1 (existence), <= 0.1/sqrt(3) (stable)
    eps = 0.04
    dk_ex = 0.5 * math.sqrt(eps)
    dk_st = dk_ex / math.sqrt(3.0)
    assert abs(dk_ex - 0.1) < 1e-15
    assert abs(dk_st - 0.05773502691896258) < 1e-12
    # k = 1.04 (|k-1|=0.04 < 0.0577) => stable; k = 1.08 (0.08 in (0.0577, 0.1)) => unstable
    assert 0.04 < dk_st
    assert dk_st < 0.08 < dk_ex

    # B1: Subcritical SL A' = -A + 4A^3
    # threshold = 1/2
    assert abs(math.sqrt((-1.0) / (-4.0)) - 0.5) < 1e-15
    # A(0) = 1 => t_blow = (1/2) * log(4/3)
    t_b1 = 0.5 * math.log(4.0 / 3.0)
    y_b1 = rk4_scalar(lambda tt, A: -A + 4.0 * A**3, 1.0, 0.8 * t_b1, 4000)
    y_b1_ex = 1.0 / math.sqrt(4.0 - 3.0 * math.exp(2.0 * 0.8 * t_b1))
    assert abs(y_b1 - y_b1_ex) < 1e-9

    # B2: 1-mode truncation of modified SH: u_t = eps*u - (1+d_x^2)^2 u + alpha*u^2 - u^3
    # u = a cos x -> cos^2 x has zero projection onto cos x!
    x_q = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    assert abs((2.0 / len(x_q)) * np.sum(np.cos(x_q)**2 * np.cos(x_q))) < 1e-13
    # 2-mode truncation u = a0 + a1 cos x:
    # a0' = (eps - 1)a0 + alpha*(a0^2 + a1^2/2) - (a0^3 + 3/2 a0 a1^2)
    # a1' = eps*a1 + 2*alpha*a0*a1 - (3*a0^2*a1 + 3/4*a1^3)
    # 数値射影で係数を検算
    for a0, a1 in [(0.2, 0.5), (-0.1, 0.3)]:
        u = a0 + a1 * np.cos(x_q)
        u2 = u**2
        u3 = u**3
        p0_u2 = np.mean(u2)
        p1_u2 = 2.0 * np.mean(u2 * np.cos(x_q))
        p0_u3 = np.mean(u3)
        p1_u3 = 2.0 * np.mean(u3 * np.cos(x_q))
        assert abs(p0_u2 - (a0**2 + 0.5 * a1**2)) < 1e-12
        assert abs(p1_u2 - (2.0 * a0 * a1)) < 1e-12
        assert abs(p0_u3 - (a0**3 + 1.5 * a0 * a1**2)) < 1e-12
        assert abs(p1_u3 - (3.0 * a0**2 * a1 + 0.75 * a1**3)) < 1e-12

    # B3: Stripes/Hexagons with gamma = 2, h = 3
    gamma, h = 2.0, 3.0
    sig0 = -(gamma**2) / (4.0 * (1.0 + 2.0 * h))
    sigs = (gamma**2) / ((h - 1.0)**2)
    sigh = (h + 2.0) * (gamma**2) / ((h - 1.0)**2)
    assert abs(sig0 - (-1.0 / 7.0)) < 1e-15
    assert abs(sigs - 1.0) < 1e-15
    assert abs(sigh - 5.0) < 1e-15

    # C1: 実係数GL方程式の有限周期 L でのエックハウス条件
    for L in [10.0, 20.0]:
        q2_thr = 1.0 / 3.0 + 2.0 * math.pi**2 / (3.0 * L**2)
        ell1 = 2.0 * math.pi / L
        for q2 in [q2_thr - 0.01, q2_thr + 0.01]:
            if q2 >= 1.0:
                continue
            c = ell1**2 * (ell1**2 + 2.0 * (1.0 - 3.0 * q2))
            if q2 < q2_thr:
                assert c > 0.0
            else:
                assert c < 0.0
    # C1(2): L=10, m=1 (q=pi/5): q^2 = pi^2/25 > 1/3 だが q^2 < 1/3 + 2*pi^2/300 (pi^2 < 10)
    q_c1 = math.pi / 5.0
    assert q_c1**2 > 1.0 / 3.0
    assert q_c1**2 < 1.0 / 3.0 + 2.0 * math.pi**2 / 300.0
    # L=2*pi では q=m (整数), q^2<1 => m=0 のみ
    assert [m for m in range(-5, 6) if (2.0 * math.pi * m / (2.0 * math.pi))**2 < 1.0] == [0]

    # C2: Swift-Hohenberg with quadratic + cubic: u_t = eps*u - (1+d_x^2)^2 u + alpha*u^2 - u^3
    # Lyapunov functional: F[u] = int { -eps/2 u^2 + 1/2 ((1+d_x^2)u)^2 - alpha/3 u^3 + 1/4 u^4 } dx
    N = 128
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    k = np.fft.fftfreq(N, d=1.0 / N)
    alpha = 1.2
    eps = 0.1
    u0 = 0.4 * np.cos(x) + 0.2 * np.sin(2 * x)
    u_t = np.fft.ifft((eps - (1.0 - k**2)**2) * np.fft.fft(u0)).real + alpha * u0**2 - u0**3
    def lyap_F2(u):
        op_u = np.fft.ifft((1.0 - k**2) * np.fft.fft(u)).real
        return (2.0 * np.pi / N) * np.sum(-0.5 * eps * u**2 + 0.5 * op_u**2 - (alpha / 3.0) * u**3 + 0.25 * u**4)
    dt = 1e-6
    dF_num = (lyap_F2(u0 + dt * u_t) - lyap_F2(u0 - dt * u_t)) / (2.0 * dt)
    dF_ex = -(2.0 * np.pi / N) * np.sum(u_t**2)
    assert abs(dF_num - dF_ex) < 1e-8
    # 下に有界であること: -alpha/3 u^3 + 1/4 u^4 - eps/2 u^2 の最小値は有限
    # 多重尺度で u_2 = alpha * (|A|^2 + (1/32) ... ) の計算確認
    # u_1 = A e^{ix} + conj(A) e^{-ix} => u_1^2 = 2|A|^2 + A^2 e^{2ix} + conj(A)^2 e^{-2ix}
    # (1+d_x^2)^2 u_2 = alpha * u_1^2:
    #   k=0: (1-0)^2 = 1 => c_0 = 2*alpha*|A|^2
    #   k=2: (1-4)^2 = 9 => c_2 = alpha*A^2 / 9
    #   2*alpha*u_1*u_2 の e^{ix} 係数:
    #     from A e^{ix} * c_0 = 2*alpha*|A|^2 A
    #     from conj(A) e^{-ix} * c_2 = alpha*|A|^2 A / 9
    #     sum * 2*alpha = 2*alpha^2 * (2 + 1/9) |A|^2 A = (38/9) alpha^2 |A|^2 A
    # Combined with -3|A|^2 A => Landau coefficient g = 3 - (38/9)*alpha^2!
    # So g = 0 at alpha_c = sqrt(27/38) = 3*sqrt(3/38) ~ 0.8429!
    alpha_c = math.sqrt(27.0 / 38.0)
    assert abs(3.0 - (38.0 / 9.0) * alpha_c**2) < 1e-14
    print(f"   alpha_c = {alpha_c:.12f}")
    # Numerical verification of the cubic projection coefficient with u_2
    A_test = 0.6 + 0.4j
    u1_t = (A_test * np.exp(1j * x) + np.conj(A_test) * np.exp(-1j * x)).real
    c0_t = 2.0 * alpha * abs(A_test)**2
    c2_t = alpha * A_test**2 / 9.0
    u2_t = (c0_t + c2_t * np.exp(2j * x) + np.conj(c2_t) * np.exp(-2j * x)).real
    # Check L_0 u2_t == -alpha * u1_t^2 (Nyquist モードの (1-k^2)^2 増幅による丸め誤差を考慮)
    L0_u2 = -np.fft.ifft(((1.0 - k**2)**2) * np.fft.fft(u2_t)).real
    assert np.max(np.abs(L0_u2 + alpha * u1_t**2)) < 1e-7
    # D1 の波数判定確認: L = 32*pi, eps = 0.09
    L_d1 = 32.0 * math.pi
    Lt_d1 = 0.3 * L_d1 / 2.0
    q2_thr_d1 = 1.0 / 3.0 + 2.0 * math.pi**2 / (3.0 * Lt_d1**2)
    assert abs(q2_thr_d1 - (1.0 / 3.0 + 2.0 / 69.12)) < 1e-12
    q_k15 = (15.0 / 16.0 - 1.0) / 0.15
    q_k18 = (18.0 / 16.0 - 1.0) / 0.15
    assert q_k15**2 < 1.0 / 3.0
    assert q_k18**2 > q2_thr_d1 and abs(18.0 / 16.0 - 1.0) < 0.15
    # Check e^{ix} coeff of (2*alpha*u1_t*u2_t - u1_t^3)
    nl3 = 2.0 * alpha * u1_t * u2_t - u1_t**3
    c1_nl3 = np.sum(nl3 * np.exp(-1j * x)) / N
    g_val = 3.0 - (38.0 / 9.0) * alpha**2
    assert abs(c1_nl3 - (-g_val * abs(A_test)**2 * A_test)) < 1e-12
    print("[OK] All exercise numbers and C2 (alpha_c = sqrt(27/38)) verified")


if __name__ == "__main__":
    print(f"NumPy {np.__version__}")
    check_stuart_landau()
    check_cubic_quintic()
    check_lyapunov_and_truncation()
    check_eckhaus()
    check_multiscale_coeffs()
    check_stripes_hexagons()
    check_exercises_numbers()
    print("ALL CHECKS PASSED")
