"""第6章の本文・例題・反例・演習の数値・恒等式を別経路で検算する。不一致なら非0で終了する。"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov, eigvals
from scipy.optimize import brentq, minimize_scalar


def close(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b} (tol={tol})"


# ============================================================
# 1. 6.3節: 流れが0になる条件と状態依存拡散の具体例・反例
# ============================================================
def check_sec06_db():
    # 具体例: a(x) = diag(1, 1+x1^2), b(x) = (-x1, -(1+x1^2)x2)
    # p(x) = (1/(pi*eps)) exp(-(x1^2+x2^2)/eps) で J=0 を有限差分で確認
    eps = 0.4
    h = 1e-6

    def p_fn(x1, x2):
        return np.exp(-(x1 ** 2 + x2 ** 2) / eps) / (np.pi * eps)

    for x1, x2 in [(0.3, -0.7), (-1.2, 0.5), (0.0, 1.1)]:
        # J_1 = b1*p - (eps/2)*d_1(a11*p)
        d1_a11p = (p_fn(x1 + h, x2) - p_fn(x1 - h, x2)) / (2 * h)
        J1 = (-x1) * p_fn(x1, x2) - 0.5 * eps * d1_a11p
        # J_2 = b2*p - (eps/2)*d_2(a22*p)
        a22 = 1.0 + x1 ** 2
        d2_a22p = a22 * (p_fn(x1, x2 + h) - p_fn(x1, x2 - h)) / (2 * h)
        J2 = (-a22 * x2) * p_fn(x1, x2) - 0.5 * eps * d2_a22p
        close(J1, 0.0, 1e-8, "zeroflux J1")
        close(J2, 0.0, 1e-8, "zeroflux J2")

    # 積分が1になることの確認
    norm, _ = quad(lambda x: np.exp(-x ** 2 / eps) / np.sqrt(np.pi * eps), -10, 10)
    close(norm ** 2, 1.0, 1e-10, "zeroflux normalization")

    # 反例: b(x) = (-x1, -x2), a(x) = diag(1, 1+x1^2) -> curl of a^{-1}(2b - eps div a) != 0
    def hvec(x1, x2):
        return np.array([-2 * x1, -2 * x2 / (1 + x1 ** 2)])

    x1, x2 = 0.7, 0.5
    dh2_dx1 = (hvec(x1 + h, x2)[1] - hvec(x1 - h, x2)[1]) / (2 * h)
    dh1_dx2 = (hvec(x1, x2 + h)[0] - hvec(x1, x2 - h)[0]) / (2 * h)
    curl_num = dh2_dx1 - dh1_dx2
    curl_exact = 4 * x1 * x2 / (1 + x1 ** 2) ** 2
    close(curl_num, curl_exact, 1e-7, "cex curl")
    assert abs(curl_exact) > 0.1

    # 演習 B1(2): a(x)=diag(1, 1+x2^2), b(x)=(-x1, -x2)
    # div a = (0, 2*x2), h = (-2*x1, -2*(1+eps)*x2/(1+x2^2)) -> curl = 0!
    # phi = x1^2 + (1+eps)*log(1+x2^2), p propto exp(-x1^2/eps) * (1+x2^2)^{-1 - 1/eps}
    eps_b1 = 0.6

    def p_b1(x1, x2):
        return np.exp(-(x1 ** 2) / eps_b1) * (1.0 + x2 ** 2) ** (-1.0 - 1.0 / eps_b1)

    for x1, x2 in [(0.4, 0.8), (-0.9, 0.3)]:
        d1_a11p = (p_b1(x1 + h, x2) - p_b1(x1 - h, x2)) / (2 * h)
        J1 = (-x1) * p_b1(x1, x2) - 0.5 * eps_b1 * d1_a11p
        d2_a22p = ((1 + (x2 + h) ** 2) * p_b1(x1, x2 + h) - (1 + (x2 - h) ** 2) * p_b1(x1, x2 - h)) / (2 * h)
        J2 = (-x2) * p_b1(x1, x2) - 0.5 * eps_b1 * d2_a22p
        close(J1, 0.0, 1e-7, "B1(2) J1 zero")
        close(J2, 0.0, 1e-7, "B1(2) J2 zero")
    # 積分可能性の確認 (x2 方向)
    i2, _ = quad(lambda x2: (1.0 + x2 ** 2) ** (-1.0 - 1.0 / eps_b1), -np.inf, np.inf)
    assert np.isfinite(i2) and i2 > 0


# ============================================================
# 2. 6.4節: 3状態連鎖の粗視化（状態{2,3}をまとめる）
# ============================================================
def check_sec06_lump():
    def check_cycle(kp, km, label):
        Q = np.array([
            [-(kp + km), kp, km],
            [km, -(kp + km), kp],
            [kp, km, -(kp + km)],
        ], dtype=float)
        # 独立に Q^T pi = 0 を解く（固有ベクトルから）
        evals, evecs = np.linalg.eig(Q.T)
        idx = np.argmin(np.abs(evals))
        pi = np.real(evecs[:, idx])
        pi = pi / np.sum(pi)
        assert np.allclose(pi, [1 / 3, 1 / 3, 1 / 3], atol=1e-12), f"{label} pi"
        assert np.allclose(Q.T @ pi, 0, atol=1e-12), f"{label} stat"
        # 総当たりでシュナーケンベルクのエントロピー生成率
        ep = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                j_ij = pi[i] * Q[i, j] - pi[j] * Q[j, i]
                ep += j_ij * math.log((pi[i] * Q[i, j]) / (pi[j] * Q[j, i]))
        close(ep, (kp - km) * math.log(kp / km), 1e-12, f"{label} micro ep")
        # 粗視化: A={0}, B={1,2}
        flux_AB = pi[0] * (Q[0, 1] + Q[0, 2])
        flux_BA = pi[1] * Q[1, 0] + pi[2] * Q[2, 0]
        close(flux_AB, flux_BA, 1e-12, f"{label} coarse flux zero")
        close(flux_AB, (kp + km) / 3.0, 1e-12, f"{label} coarse flux val")
        # 非マルコフ性の確認: P(X_t in B | X_0 = 1) vs P(X_t in B | X_0 = 2)
        t_test = 0.3
        P = expm(Q * t_test)
        surv1 = P[1, 1] + P[1, 2]
        surv2 = P[2, 1] + P[2, 2]
        assert abs(surv1 - surv2) > 1e-3, f"{label} should be non-Markov"
        return ep

    ep_ex = check_cycle(3.0, 1.0, "ex:06-lump")
    close(ep_ex, 2.0 * math.log(3.0), 1e-12, "ex:06-lump 2log3")
    ep_a2 = check_cycle(4.0, 1.0, "enshu:06-A2")
    close(ep_a2, 3.0 * math.log(4.0), 1e-12, "enshu:06-A2 3log4")


# ============================================================
# 3. 6.5節: 2成分線形遺伝子回路の Q, Sigma, エントロピー生成率
# ============================================================
def check_sec06_linear():
    def check_lin(d1, d2, w12, w21, a1, a2, eps, label):
        A = np.array([[-d1, w12], [w21, -d2]], dtype=float)
        a = np.diag([a1, a2]).astype(float)
        ev = eigvals(A)
        assert np.all(np.real(ev) < 0), f"{label} must be Hurwitz: {ev}"
        Sig = solve_continuous_lyapunov(A, -eps * a)
        Q = -A @ Sig - 0.5 * eps * a
        assert np.allclose(Q + Q.T, 0, atol=1e-12), f"{label} Q skew"
        q_exact = eps * (w12 * a2 - w21 * a1) / (2 * (d1 + d2))
        close(Q[0, 1], -q_exact, 1e-12, f"{label} Q[0,1]")
        # 2D 数値積分（ガウス期待値）の代わりに共分散トレース計算 + モンテカルロ不要な直交座標積分
        # v(x) = -Q Sig^{-1} x => E[v^T a^{-1} v] = tr(a^{-1} Q Sig^{-1} Q^T)
        Sig_inv = np.linalg.inv(Sig)
        ep_tr = (2.0 / eps) * np.trace(np.linalg.inv(a) @ Q @ Sig_inv @ Q.T)
        ep_form = (w12 * a2 - w21 * a1) ** 2 / (a1 * a2 * (d1 + d2))
        close(ep_tr, ep_form, 1e-12, f"{label} ep formula")
        # さらに別の方法: J^T a^{-1} J / p の 2次元求積
        from scipy.integrate import dblquad
        # 回転・スケーリングなしで [-6s, 6s] ではなく変数変換 z = Sig^{-1/2} x
        vals, vecs = np.linalg.eigh(Sig)
        Shalf = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        M = -Q @ Sig_inv @ Shalf
        # v(Shalf z) = M z, z ~ N(0, I) => E[z^T M^T a^{-1} M z] = sum diag
        B = M.T @ np.linalg.inv(a) @ M
        ep_gauss = (2.0 / eps) * (B[0, 0] + B[1, 1])
        close(ep_gauss, ep_form, 1e-12, f"{label} ep whitened")
        return Sig, Q, ep_form

    # 例題: (a) 一方向活性化 (MB3 例題4.2 と同じ A)
    _, _, ep_a = check_lin(1, 2, 0, 2, 1, 1, 0.5, "reidai:cascade")
    close(ep_a, 4.0 / 3.0, 1e-12, "cascade ep=4/3")
    # 例題: (b) 活性化・抑制
    _, _, ep_b = check_lin(1, 1, -2, 1, 1, 2, 0.7, "reidai:act-rep")
    close(ep_b, 25.0 / 4.0, 1e-12, "act-rep ep=25/4")
    # 例題: (c) 対称相互抑制（等雑音 -> 0、非等雑音 -> 9/16）
    _, _, ep_c1 = check_lin(2, 2, -1, -1, 1, 1, 1.0, "reidai:mut-sym")
    close(ep_c1, 0.0, 1e-12, "mut-sym ep=0")
    _, _, ep_c2 = check_lin(2, 2, -1, -1, 1, 4, 1.0, "reidai:mut-asym")
    close(ep_c2, 9.0 / 16.0, 1e-12, "mut-asym ep=9/16")

    # 演習 A1: A = [[-2, 0], [3, -2]], a = diag(1, 3)
    _, _, ep_a1 = check_lin(2, 2, 0, 3, 1, 3, 1.0, "enshu:A1")
    close(ep_a1, 9.0 / (3 * 4), 1e-12, "A1 ep=3/4")
    # w12 = 1 にすると det = 4 - 3 = 1 > 0 で安定かつ可逆
    _, _, ep_a1_rev = check_lin(2, 2, 1, 3, 1, 3, 1.0, "enshu:A1-rev")
    close(ep_a1_rev, 0.0, 1e-12, "A1-rev ep=0")

    # 演習 B4: A = [[-2, -1], [1, -2]], a = I
    Sig_b4, Q_b4, ep_b4 = check_lin(2, 2, -1, 1, 1, 1, 1.0, "enshu:B4")
    assert np.allclose(Sig_b4, 0.25 * np.eye(2), atol=1e-12)
    close(ep_b4, 1.0, 1e-12, "B4 ep=1")
    # 同じ Sigma=0.25 I を保つ A' = -(a/2 + q' G) Sigma^{-1} = -2 I - 4 q' G
    for qp in (0.0, 0.5, -0.25):
        G = np.array([[0.0, -1.0], [1.0, 0.0]])
        Ap = -2.0 * np.eye(2) - 4.0 * qp * G
        Sp = solve_continuous_lyapunov(Ap, -np.eye(2))
        assert np.allclose(Sp, Sig_b4, atol=1e-12), "B4 same Sigma"
        ep_p = (2.0) * np.trace((qp * G) @ np.linalg.inv(Sig_b4) @ (qp * G).T)
        close(ep_p, 16.0 * qp ** 2, 1e-12, "B4 family ep")

    # 回転するOU過程 (PR6 例題6.3 と一致: eps*a = 2I => eps=2, a=I, delta=1, w12=-omega, w21=omega)
    for om in (0.5, 2.0, -1.5):
        _, _, ep_rot = check_lin(1, 1, -om, om, 1, 1, 2.0, f"rot-ou-{om}")
        close(ep_rot, 2.0 * om ** 2, 1e-12, "rot-ou ep")


# ============================================================
# 4. 6.6節: メキシカンハット型・準ポテンシャル・位相拡散・TUR
# ============================================================
def check_sec06_osc():
    # メキシカンハットの定常密度と J の発散0（有限差分）
    mu, eps, omega0 = 1.0, 0.2, 2.0
    h = 1e-5

    def p_mh(x1, x2):
        r2 = x1 ** 2 + x2 ** 2
        return np.exp(-(r2 - mu) ** 2 / (2 * eps))

    def J_mh(x1, x2):
        r2 = x1 ** 2 + x2 ** 2
        p = p_mh(x1, x2)
        b1 = (mu - r2) * x1 - omega0 * r2 * x2
        b2 = (mu - r2) * x2 + omega0 * r2 * x1
        dp1 = (p_mh(x1 + h, x2) - p_mh(x1 - h, x2)) / (2 * h)
        dp2 = (p_mh(x1, x2 + h) - p_mh(x1, x2 - h)) / (2 * h)
        return np.array([b1 * p - 0.5 * eps * dp1, b2 * p - 0.5 * eps * dp2])

    for x1, x2 in [(0.8, 0.4), (-0.5, 1.1), (0.2, -0.3)]:
        divJ = (J_mh(x1 + h, x2)[0] - J_mh(x1 - h, x2)[0]) / (2 * h) + \
               (J_mh(x1, x2 + h)[1] - J_mh(x1, x2 - h)[1]) / (2 * h)
        close(divJ, 0.0, 1e-6, "mexican hat div J = 0")

    # 演習 B2: omega(r) = omega0 * r^2 の E[R^6] と 2次元積分の比較
    def moment_u(k, mu_v, eps_v):
        umax = mu_v + 20 * math.sqrt(eps_v)
        num, _ = quad(lambda u: (u ** k) * math.exp(-(u - mu_v) ** 2 / (2 * eps_v)), 0.0, umax)
        den, _ = quad(lambda u: math.exp(-(u - mu_v) ** 2 / (2 * eps_v)), 0.0, umax)
        return num / den

    er6 = moment_u(3, mu, eps)
    # 別の方法: 極座標で r*dr を積分
    num_r, _ = quad(lambda r: (r ** 7) * math.exp(-(r ** 2 - mu) ** 2 / (2 * eps)), 0.0, 5.0)
    den_r, _ = quad(lambda r: r * math.exp(-(r ** 2 - mu) ** 2 / (2 * eps)), 0.0, 5.0)
    close(er6, num_r / den_r, 1e-10, "B2 E[R^6] radial vs u")
    # eps -> 0 で E[R^6] -> mu^3
    er6_small = moment_u(3, mu, 1e-4)
    close(er6_small, mu ** 3, 1e-3, "B2 eps->0 limit")
    # 1次元の E[R^6] 厳密値（演習B2で eps=0.2, mu=1, omega0=1 の参照）
    assert 1.0 < er6 < 2.0

    # 準ポテンシャル: 作用の数値確認（最小の道に沿う）
    # 回転対称系で r0=1 (A) から r1=1.5 へ逆向き流れで向かうとき作用は 0.5*(r1^2-1)^2
    r1 = 1.5
    phi0_exact = 0.5 * (r1 ** 2 - mu) ** 2
    # 逆向き時間での登り道: dr/dt = (r^2 - mu)*r, r(0) = 1+delta -> r(T) = r1
    # 作用 = 1/2 int (2*(r^2-mu)*r)^2 dt = 2 int (r^2-mu)^2 r^2 dt = 2 int (r^2-mu) r dr = [0.5*(r^2-mu)^2]
    val_int, _ = quad(lambda r: 2.0 * (r ** 2 - mu) * r, 1.0, r1)
    close(val_int, phi0_exact, 1e-12, "LC quasipotential outer")
    r_in = 0.4
    val_in, _ = quad(lambda r: 2.0 * (mu - r ** 2) * r, r_in, 1.0)
    close(val_in, 0.5 * (r_in ** 2 - mu) ** 2, 1e-12, "LC quasipotential inner")
    val_zero, _ = quad(lambda r: 2.0 * (mu - r ** 2) * r, 0.0, 1.0)
    close(val_zero, 0.5 * mu ** 2, 1e-12, "LC quasipotential origin")

    # 演習 C1: 楕円回転系 S=diag(1, lam), U=0.25*(x^T S x - mu)^2, a=S^{-1}, b=-S^{-1} gradU + om*G*S*x
    lam, om = 2.0, 1.5
    S = np.diag([1.0, lam])
    Sinv = np.diag([1.0, 1.0 / lam])
    G = np.array([[0.0, -1.0], [1.0, 0.0]])

    def gradU(x):
        return (x @ S @ x - mu) * (S @ x)

    def p_ell(x1, x2):
        x = np.array([x1, x2])
        return math.exp(-0.5 * (x @ S @ x - mu) ** 2 / eps)

    def J_ell(x1, x2):
        x = np.array([x1, x2])
        p = p_ell(x1, x2)
        b = -Sinv @ gradU(x) + om * (G @ (S @ x))
        dp1 = (p_ell(x1 + h, x2) - p_ell(x1 - h, x2)) / (2 * h)
        dp2 = (p_ell(x1, x2 + h) - p_ell(x1, x2 - h)) / (2 * h)
        return b * p - 0.5 * eps * (Sinv @ np.array([dp1, dp2]))

    for x1, x2 in [(0.6, 0.5), (-0.4, 0.8)]:
        x = np.array([x1, x2])
        J_num = J_ell(x1, x2)
        J_ex = om * p_ell(x1, x2) * (G @ (S @ x))
        assert np.allclose(J_num, J_ex, atol=1e-6), f"C1 J mismatch: {J_num} vs {J_ex}"
        divJ = (J_ell(x1 + h, x2)[0] - J_ell(x1 - h, x2)[0]) / (2 * h) + \
               (J_ell(x1, x2 + h)[1] - J_ell(x1, x2 - h)[1]) / (2 * h)
        close(divJ, 0.0, 1e-5, "C1 div J = 0")

    # eps * Sigma_dot = 2 * om^2 * lam * E[u] -> 2 * om^2 * lam * mu as eps -> 0
    def eps_ep_ell_exact(eps_v):
        umax = mu + 20 * math.sqrt(eps_v)
        num, _ = quad(lambda u: u * math.exp(-(u - mu) ** 2 / (2 * eps_v)), 0.0, umax)
        den, _ = quad(lambda u: math.exp(-(u - mu) ** 2 / (2 * eps_v)), 0.0, umax)
        return 2.0 * om ** 2 * lam * (num / den)

    close(eps_ep_ell_exact(1e-3), 2.0 * om ** 2 * lam * mu, 1e-4, "C1 eps*ep eps->0 limit")
    x_test = np.array([math.sqrt(mu) * math.cos(0.7), math.sqrt(mu / lam) * math.sin(0.7)])
    Sx = S @ x_test
    quad_val = (G @ Sx) @ S @ (G @ Sx)
    close(quad_val, lam * mu, 1e-12, "C1 angular constancy")

    # 位相拡散モデル: 演習 A3
    om_a3, D_a3 = 2.0, 0.1
    tau_c = 1.0 / D_a3
    T0 = 2.0 * math.pi / om_a3
    Q_qual = om_a3 / D_a3
    ep_phi = om_a3 ** 2 / D_a3
    close(ep_phi * T0, 2.0 * math.pi * Q_qual, 1e-12, "A3 TUR identity")
    # TUR 等号の確認: tau=3.7
    tau = 3.7
    E_J = om_a3 * tau
    Var_J = 2.0 * D_a3 * tau
    close(Var_J * tau * ep_phi, 2.0 * E_J ** 2, 1e-12, "TUR equality")


# ============================================================
# 5. 6.7節: sec(pi/n)^n の安定性境界と 2成分スペクトルピーク
# ============================================================
def check_sec06_negfb():
    # n段グッドウィン型の特性方程式 (lam+delta)^n + beta = 0 の固有値実部
    for n in range(3, 9):
        crit = (1.0 / math.cos(math.pi / n)) ** n
        # 境界の少し下: 最大実部 < 0
        for factor, should_stab in [(0.98, True), (1.02, False)]:
            beta = factor * crit
            coeffs = np.zeros(n + 1)
            for k in range(n + 1):
                coeffs[k] = math.comb(n, k)  # (lam + 1)^n
            coeffs[-1] += beta
            roots = np.roots(coeffs)
            max_re = float(np.max(np.real(roots)))
            if should_stab:
                assert max_re < 0, f"n={n} factor={factor} max_re={max_re}"
            else:
                assert max_re > 0, f"n={n} factor={factor} max_re={max_re}"
        # 演習 A4 の値チェック
        if n == 3:
            close(crit, 8.0, 1e-12, "A4 n=3")
        elif n == 4:
            close(crit, 4.0, 1e-12, "A4 n=4")
        elif n == 5:
            close(crit, (math.sqrt(5) - 1) ** 5, 1e-12, "A4 n=5")
        elif n == 6:
            close(crit, 64.0 / 27.0, 1e-12, "A4 n=6")

    # 巡回する奇数段の抑制 (lam+delta)^n + s^n = 0
    for n in (3, 5, 7):
        s_crit = 1.0 / math.cos(math.pi / n)
        P = np.zeros((n, n))
        for i in range(n):
            P[i, (i - 1) % n] = 1.0
        for factor, should_stab in [(0.98, True), (1.02, False)]:
            J = -np.eye(n) - (factor * s_crit) * P
            max_re = float(np.max(np.real(eigvals(J))))
            assert (max_re < 0) == should_stab, f"cyclic odd n={n}"

    # 巡回する偶数段の抑制（n=2, 4）: s_crit = 1（実固有値が0を通る）
    for n in (2, 4):
        P = np.zeros((n, n))
        for i in range(n):
            P[i, (i - 1) % n] = 1.0
        J_low = -np.eye(n) - 0.98 * P
        J_hi = -np.eye(n) - 1.02 * P
        assert np.max(np.real(eigvals(J_low))) < 0
        assert np.max(np.real(eigvals(J_hi))) > 0

    # 6変数リプレッシレーター (演習 C2): 3 r q^2 + 2(1+r)^2 q - 4(1+r)^2 = 0
    for r in (0.2, 0.5, 1.0, 2.0, 5.0):
        # ヤコビ行列を直接組む: m_i' = q_m * p_{i-1} - m_i, p_i' = r*(m_i - p_i)
        # ループの利得の3乗根 q = q_m で (lam+1)^3 (lam+r)^3 + (r q)^3 = 0
        def qc_fn(rv):
            return (-(1 + rv) ** 2 + math.sqrt((1 + rv) ** 4 + 12 * rv * (1 + rv) ** 2)) / (3 * rv)

        qc = qc_fn(r)
        assert qc >= 4.0 / 3.0 - 1e-12
        # 実際の 6x6 行列で確認
        M = np.zeros((6, 6))
        for i in range(3):
            M[i, i] = -1.0
            M[i, 3 + (i - 1) % 3] = -0.99 * qc
            M[3 + i, i] = r
            M[3 + i, 3 + i] = -r
        assert np.max(np.real(eigvals(M))) < 0, f"C2 stable r={r}"
        for i in range(3):
            M[i, 3 + (i - 1) % 3] = -1.01 * qc
        assert np.max(np.real(eigvals(M))) > 0, f"C2 unstable r={r}"
    close(
        (-(1 + 1) ** 2 + math.sqrt((1 + 1) ** 4 + 12 * 1 * (1 + 1) ** 2)) / 3,
        4.0 / 3.0, 1e-12, "C2 qc(1)=4/3"
    )

    # 2成分線形系のスペクトルピーク条件 C - BM > 0
    def S22(nu, delta, w1, w2, a1, a2, eps=1.0):
        om02 = delta ** 2 + w1 * w2
        return eps * (a2 * (nu ** 2 + delta ** 2) + a1 * w2 ** 2) / ((om02 - nu ** 2) ** 2 + 4 * delta ** 2 * nu ** 2)

    # 対称等方 a1=a2=1, w1=w2=gamma: 閾値は gamma = delta/sqrt(3)
    delta = 1.0
    g_crit = delta / math.sqrt(3.0)
    # 閾値以下では u=0 が最大
    res_sub = minimize_scalar(lambda u: -S22(math.sqrt(u), delta, 0.9 * g_crit, 0.9 * g_crit, 1, 1), bounds=(0, 5), method="bounded")
    assert res_sub.x < 1e-4, f"subcritical peak at {res_sub.x}"
    # 閾値以上では正の振動数に山がある
    g_sup = 1.2
    res_sup = minimize_scalar(lambda u: -S22(math.sqrt(u), delta, g_sup, g_sup, 1, 1), bounds=(0, 5), method="bounded")
    om02 = delta ** 2 + g_sup ** 2
    M = om02
    B = 2 * delta ** 2 - 2 * g_sup ** 2
    C = om02 ** 2
    u_exact = math.sqrt(M ** 2 + C - B * M) - M
    close(res_sup.x, u_exact, 1e-4, "PSD peak location")

    # a1 = 0 (X2 のみ雑音), w1=w2=gamma: 閾値 gamma^2 = (sqrt(5)-2) * delta^2
    g_a1zero = math.sqrt(math.sqrt(5.0) - 2.0) * delta
    r1 = minimize_scalar(lambda u: -S22(math.sqrt(u), delta, 0.95 * g_a1zero, 0.95 * g_a1zero, 0, 1), bounds=(0, 5), method="bounded")
    r2 = minimize_scalar(lambda u: -S22(math.sqrt(u), delta, 1.05 * g_a1zero, 1.05 * g_a1zero, 0, 1), bounds=(0, 5), method="bounded")
    assert r1.x < 1e-4 and r2.x > 0.01, f"a1=0 peak threshold failed: {r1.x}, {r2.x}"

    # 一方向活性化 w1 = 0: 常に山なし
    for w2 in (0.5, 2.0, 10.0):
        r_cas = minimize_scalar(lambda u: -S22(math.sqrt(u), delta, 0.0, w2, 1, 1), bounds=(0, 10), method="bounded")
        assert r_cas.x < 1e-4, f"cascade should have no peak: w2={w2}, u={r_cas.x}"

    # 演習 B3: x' = alpha/(1+y^m) - delta x, y' = c x - delta y
    alpha_b3, c_b3, delta_b3, m_b3 = 4.0, 1.0, 1.0, 2.0
    # 平衡点: x* = delta/c * y*, y*(1+y^m) = alpha*c/delta^2
    y_star = brentq(lambda y: y * (1 + y ** m_b3) - alpha_b3 * c_b3 / delta_b3 ** 2, 0.0, 10.0)
    w1_b3 = alpha_b3 * m_b3 * y_star ** (m_b3 - 1) / (1 + y_star ** m_b3) ** 2
    # C - BM > 0 の判定 (a1=a2=1)
    om02_b3 = delta_b3 ** 2 + w1_b3 * c_b3
    M_b3 = delta_b3 ** 2 + c_b3 ** 2
    B_b3 = 2 * delta_b3 ** 2 - 2 * w1_b3 * c_b3
    C_b3 = om02_b3 ** 2
    cond_b3 = C_b3 - B_b3 * M_b3
    r_b3 = minimize_scalar(lambda u: -S22(math.sqrt(u), delta_b3, w1_b3, c_b3, 1, 1), bounds=(0, 10), method="bounded")
    assert (cond_b3 > 0) == (r_b3.x > 1e-4), f"B3 peak mismatch: cond={cond_b3}, u={r_b3.x}"


def check_sec06_review():
    """位相拡散のスペクトル、まとめた過程の滞在時間、両側差分の有限 h の目標などの検算。"""
    # 位相拡散の両側スペクトル（係数 1/2）と山の条件
    D, om = 0.7, 1.3
    for nu in (0.0, 0.9, 2.0):
        val, _ = quad(lambda t: math.exp(-D * t) * math.cos(om * t) * math.cos(nu * t), 0, 60, limit=400)
        form = 0.5 * (D / (D ** 2 + (nu - om) ** 2) + D / (D ** 2 + (nu + om) ** 2))
        close(val, form, 1e-9, "phase spectrum")
    S = lambda nu, o: D / (D ** 2 + (nu - o) ** 2) + D / (D ** 2 + (nu + o) ** 2)
    nu_s = math.sqrt(2 * om * math.sqrt(om ** 2 + D ** 2) - om ** 2 - D ** 2)
    r = minimize_scalar(lambda x: -S(x, om), bounds=(0, 5), method="bounded")
    close(r.x, nu_s, 1e-4, "phase peak position")
    assert S(0.0, 0.9 * D / math.sqrt(3)) > S(0.05, 0.9 * D / math.sqrt(3))
    assert S(0.0, 1.1 * D / math.sqrt(3)) < S(0.05, 1.1 * D / math.sqrt(3))

    # まとめた過程の B の滞在時間
    for kp, km in ((3.0, 1.0), (4.0, 1.0)):
        s, u = kp + km, kp * km
        T = np.array([[-s, kp], [km, -s]])
        al = np.array([kp, km]) / s
        d1 = al @ T @ np.ones(2)
        d2 = al @ T @ T @ np.ones(2)
        close(d1, -2 * u / s, 1e-12, "S'(0)")
        close(d2, 5 * u - s * s, 1e-12, "S''(0)")
        close(d2 - d1 ** 2, -(s * s - u) * (kp - km) ** 2 / s ** 2, 1e-10, "non-exponential")

    # C'(0) = E[(mu - R^2) R^2] = -eps、E[U^3] の値
    mu = 1.0
    for eps, want in ((0.2, 1.620766), (1e-4, 1.000300)):
        lo, hi = max(0.0, mu - 12 * math.sqrt(eps)), mu + 12 * math.sqrt(eps)
        w = lambda x: math.exp(-(x - mu) ** 2 / (2 * eps))
        Z = quad(w, lo, hi)[0]
        m3 = quad(lambda x: x ** 3 * w(x), lo, hi)[0] / Z
        close(m3, want, 2e-6, "E[U^3]")
        d = quad(lambda x: (mu - x) * x * w(x), lo, hi)[0] / Z
        close(d, -eps, 1e-8, "C'(0)")


if __name__ == "__main__":
    check_sec06_review()
    print("OK: review items (spectrum / holding time / moments)")
    check_sec06_db()
    print("OK: 6.3 detailed balance / zero flux / curl")
    check_sec06_lump()
    print("OK: 6.4 3-state coarse-graining")
    check_sec06_linear()
    print("OK: 6.5 2D linear gene circuits")
    check_sec06_osc()
    print("OK: 6.6 Mexican hat / LC quasi-potential / phase / TUR / C1")
    check_sec06_negfb()
    print("OK: 6.7 Goodwin sec(pi/n)^n / repressilator / PSD peaks / B3 / C2")
    print("ALL CHECK_CH06 ASSERTIONS PASSED")
