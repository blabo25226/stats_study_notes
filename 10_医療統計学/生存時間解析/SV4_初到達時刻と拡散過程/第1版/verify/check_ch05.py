"""SV4 第5章「準定常分布とハザードの長時間挙動」の決定論的検算スクリプト。

本文・解答に載せる数値・恒等式・反例・記号計算を、本文の式の丸写しとは別の方法で確かめる。
不一致があれば AssertionError（非0終了）となる。
"""
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import erfc

try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


def norm_cdf(z):
    return 0.5 * erfc(-z / math.sqrt(2.0))


def norm_pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------
# 1. 区間 (0, a) 両端吸収ブラウン運動（σ=1）
# ------------------------------------------------------------
def check_bm_interval():
    a = 1.7
    nu = lambda k: (k * math.pi) ** 2 / (2.0 * a * a)
    phi = lambda k, x: math.sin(k * math.pi * x / a) / math.sqrt(a)
    m_prime = 2.0  # 速度測度密度 2/σ²

    # 正規直交性（数値積分）
    for j in range(1, 5):
        for k in range(1, 5):
            val, _ = quad(lambda x: phi(j, x) * phi(k, x) * m_prime, 0, a)
            expected = 1.0 if j == k else 0.0
            assert abs(val - expected) < 1e-12, (j, k, val)

    # 準定常分布 π_qs(y) = (π/(2a)) sin(πy/a) の正規化と生存確率
    pi_qs = lambda y: (math.pi / (2.0 * a)) * math.sin(math.pi * y / a)
    mass, _ = quad(pi_qs, 0, a)
    assert abs(mass - 1.0) < 1e-12

    # 推移密度の展開 p(t, x, y) で P_{π_qs}(X_t ∈ A | T>t) = π_qs(A) を独立に確認
    def p_bm(t, x, y, K=40):
        return sum(math.exp(-nu(k) * t) * phi(k, x) * phi(k, y) * m_prime for k in range(1, K + 1))

    t = 0.25
    A = (0.2, 0.9)
    surv_pi, _ = quad(lambda y: quad(lambda x: pi_qs(x) * p_bm(t, x, y), 0, a)[0], 0, a)
    assert abs(surv_pi - math.exp(-nu(1) * t)) < 1e-10, (surv_pi, math.exp(-nu(1) * t))

    prob_A_num, _ = quad(lambda y: quad(lambda x: pi_qs(x) * p_bm(t, x, y), 0, a)[0], A[0], A[1])
    pi_A, _ = quad(pi_qs, A[0], A[1])
    assert abs(prob_A_num / surv_pi - pi_A) < 1e-10

    # Q過程の定常密度 π_Q(y) = (2/a) sin²(πy/a)
    pi_Q = lambda y: (2.0 / a) * math.sin(math.pi * y / a) ** 2
    assert abs(quad(pi_Q, 0, a)[0] - 1.0) < 1e-12
    assert abs(quad(lambda y: pi_Q(y), 0.0, 0.5 * a)[0] - 0.5) < 1e-12
    # π_qs と π_Q は異なる（例：区間 [a/4, 3a/4] に入る確率）
    p_mid_qs, _ = quad(pi_qs, 0.25 * a, 0.75 * a)
    p_mid_Q, _ = quad(pi_Q, 0.25 * a, 0.75 * a)
    assert abs(p_mid_qs - math.sqrt(0.5)) < 1e-12  # cos(π/4) = 1/√2 ≈ 0.7071
    assert abs(p_mid_Q - (0.5 + 1.0 / math.pi)) < 1e-12  # ≈ 0.8183
    assert p_mid_Q > p_mid_qs

    # 出発点 a/2, a/4 でのハザード第2項展開の検証（鏡像法と比較）
    def lam_mirror(t, x, M=8):
        # 両端吸収 (0, a) BM の鏡像法による生存確率と密度
        S = 0.0
        for m in range(-M, M + 1):
            S += (norm_cdf((a - x - 2 * m * a) / math.sqrt(t))
                  - norm_cdf((-x - 2 * m * a) / math.sqrt(t))
                  - norm_cdf((a + x - 2 * m * a) / math.sqrt(t))
                  + norm_cdf((x - 2 * m * a) / math.sqrt(t)))
        # 固有展開の f（tが十分大きいので 60 項で厳密）
        f = sum((4.0 / (k * math.pi)) * math.sin(k * math.pi * x / a) * nu(k) * math.exp(-nu(k) * t)
                for k in range(1, 60, 2))
        return f / S

    t_big = 0.6  # a=1.7 -> 4π²t/a² ≈ 8.2
    ex_rate = 4.0 * math.pi ** 2 / (a * a)
    pred_half = nu(1) - (4.0 * math.pi ** 2 / (3.0 * a * a)) * math.exp(-ex_rate * t_big)
    pred_quarter = nu(1) + (4.0 * math.pi ** 2 / (3.0 * a * a)) * math.exp(-ex_rate * t_big)
    # 次の項は O(e^{-2*ex_rate*t_big}) ≈ 1.15e-7
    assert abs(lam_mirror(t_big, 0.5 * a) - pred_half) < 2e-7
    assert abs(lam_mirror(t_big, 0.25 * a) - pred_quarter) < 2e-7

    # a=1, σ=1 の代表値（若い時期の指数近似とのずれ：反例 (f)）
    def bm_S_f(t, x0, K=80):
        S = sum((4.0 / (k * math.pi)) * math.sin(k * math.pi * x0) * math.exp(-0.5 * (k * math.pi) ** 2 * t)
                for k in range(1, 2 * K, 2))
        f = sum((4.0 / (k * math.pi)) * math.sin(k * math.pi * x0) * 0.5 * (k * math.pi) ** 2
                * math.exp(-0.5 * (k * math.pi) ** 2 * t)
                for k in range(1, 2 * K, 2))
        return S, f

    nu1_1 = 0.5 * math.pi ** 2
    S001, f001 = bm_S_f(0.01, 0.5)
    S005, f005 = bm_S_f(0.05, 0.5)
    S010, f010 = bm_S_f(0.10, 0.5)
    S025, f025 = bm_S_f(0.25, 0.5)
    S050, f050 = bm_S_f(0.50, 0.5)
    print(f"BM(0,1) x0=0.5: nu1={nu1_1:.4f}, nu2={2*math.pi**2:.4f}, nu3={4.5*math.pi**2:.4f}")
    print(f"  t=0.01: S={S001:.4f}, lam={f001/S001:.4f}")
    print(f"  t=0.05: S={S005:.4f}, lam={f005/S005:.4f}")
    print(f"  t=0.10: S={S010:.4f}, lam={f010/S010:.4f}")
    print(f"  t=0.25: S={S025:.4f}, lam={f025/S025:.4f}")
    print(f"  t=0.50: S={S050:.4f}, lam={f050/S050:.4f}")
    assert f001 / S001 < 0.01  # 指数近似 nu1=4.9348 と全く違う

    # a=1, σ=1, x0=0.25 の代表値
    for tv in [0.01, 0.05, 0.10, 0.25, 0.50]:
        Sv, fv = bm_S_f(tv, 0.25)
        print(f"  x0=0.25, t={tv:.2f}: S={Sv:.4f}, lam={fv/Sv:.4f}")

    # a=1, σ=1 の 0反射・1吸収: ν1=π²/8, ν2=9π²/8, ν3=25π²/8
    print(f"BM_refabs(0,1): nu1={math.pi**2/8:.4f}, nu2={9*math.pi**2/8:.4f}, nu3={25*math.pi**2/8:.4f}")
    print(f"  nu2-nu1={math.pi**2:.4f}, nu3-nu1={3*math.pi**2:.4f}")
    print(f"  p_mid_qs={p_mid_qs:.4f}, p_mid_Q={p_mid_Q:.4f}")

    # 演習 A1: a=2, σ=1
    nu1_a2 = math.pi ** 2 / 8.0
    nu2_a2 = math.pi ** 2 / 2.0
    nu3_a2 = 9.0 * math.pi ** 2 / 8.0
    assert abs(nu3_a2 - nu1_a2 - math.pi ** 2) < 1e-12
    print(f"Ex A1 (a=2): nu1={nu1_a2:.4f}, nu2={nu2_a2:.4f}, nu3={nu3_a2:.4f}, nu2-nu1={nu2_a2-nu1_a2:.4f}, nu3-nu1={nu3_a2-nu1_a2:.4f}")


# ------------------------------------------------------------
# 2. 半直線ドリフトつきブラウン運動（逆ガウス分布 & 1径数 QSD 族）
# ------------------------------------------------------------
def check_halfline_bm():
    x0, mu, sigma = 1.3, 1.2, 0.8
    alpha = mu * mu / (2.0 * sigma * sigma)

    def f_ig(t):
        return (x0 / (sigma * math.sqrt(2.0 * math.pi * t ** 3))) * math.exp(
            -((x0 - mu * t) ** 2) / (2.0 * sigma * sigma * t)
        )

    # 数値積分による生存確率と漸近形の比較（誤差は -(β + 3/(2α))/t² + O(t⁻³)）
    beta = x0 * x0 / (2.0 * sigma * sigma)
    for t in [20.0, 50.0, 100.0]:
        S_num, _ = quad(f_ig, t, np.inf, limit=200)
        lam_num = f_ig(t) / S_num
        lam_asym = alpha + 1.5 / t
        bound = (beta + 1.5 / alpha + 0.5) / (t * t)
        assert abs(lam_num - lam_asym) < bound, (t, lam_num, lam_asym, bound)

    # 1径数の QSD 族の検証: θ ∈ (0, μ²/(2σ²)]
    def p_killed(t, x, y):
        s2t = 2.0 * sigma * sigma * t
        term1 = math.exp(-((y - x + mu * t) ** 2) / s2t)
        term2 = math.exp(-2.0 * mu * y / (sigma * sigma) - ((y + x - mu * t) ** 2) / s2t)
        return (term1 - term2) / (sigma * math.sqrt(2.0 * math.pi * t))

    for theta in [0.2 * alpha, 0.6 * alpha, 0.9 * alpha, alpha]:
        if theta < alpha:
            disc = math.sqrt(mu * mu - 2.0 * sigma * sigma * theta)
            rp = (mu + disc) / (sigma * sigma)
            rm = (mu - disc) / (sigma * sigma)
            psi = lambda y, rm=rm, rp=rp, disc=disc, th=theta: (th / disc) * (math.exp(-rm * y) - math.exp(-rp * y))
        else:
            gam = mu / (sigma * sigma)
            psi = lambda y, gam=gam: (gam ** 2) * y * math.exp(-gam * y)

        # 正規化
        norm_val, _ = quad(psi, 0, np.inf, limit=200)
        assert abs(norm_val - 1.0) < 1e-10, (theta, norm_val)
        # 非負性 & 境界条件
        assert psi(0.0) == 0.0
        assert all(psi(y) > 0 for y in [0.01, 0.5, 2.0, 10.0])
        # ∫_0^∞ ψ_θ(x) p(t,x,y) dx = e^{-θt} ψ_θ(y)
        t = 0.7
        for y in [0.3, 1.0, 2.5]:
            lhs, _ = quad(lambda x: psi(x) * p_killed(t, x, y), 0, np.inf, limit=200)
            rhs = math.exp(-theta * t) * psi(y)
            assert abs(lhs - rhs) < 1e-9, (theta, y, lhs, rhs)

    # 演習 A2: x0=2, μ=1, σ=1, θ=3/8
    r_m, r_p = 0.5, 1.5
    assert abs(r_m + r_p - 2.0) < 1e-12
    assert abs(r_m * r_p - 0.75) < 1e-12
    assert abs(quad(lambda y: 0.75 * (math.exp(-0.5 * y) - math.exp(-1.5 * y)), 0, np.inf)[0] - 1.0) < 1e-12
    print("Ex A2 check OK: theta*=1/2, r_-=1/2, r_+=3/2, psi(y)=(3/4)(e^{-y/2}-e^{-3y/2}), lam_asym(30)=0.55")
    # 実際の IG ハザード（x0=2, μ=1, σ=1, t=30）
    S30, _ = quad(lambda t: (2.0 / math.sqrt(2.0 * math.pi * t ** 3)) * math.exp(-((2.0 - t) ** 2) / (2.0 * t)), 30.0, np.inf, limit=200)
    f30 = (2.0 / math.sqrt(2.0 * math.pi * 30.0 ** 3)) * math.exp(-((2.0 - 30.0) ** 2) / 60.0)
    print(f"  actual IG hazard at t=30 (x0=2): {f30/S30:.5f}")


# ------------------------------------------------------------
# 3. OU 過程（0吸収）の固有値・QSD・Q過程・平均
# ------------------------------------------------------------
def check_ou():
    theta, sigma = 1.0, 1.0
    c = theta / (sigma * sigma)
    pi_qs = lambda y: 2.0 * c * y * math.exp(-c * y * y)
    pi_Q = lambda y: (4.0 * c ** 1.5 / math.sqrt(math.pi)) * (y ** 2) * math.exp(-c * y * y)
    assert abs(quad(pi_qs, 0, np.inf)[0] - 1.0) < 1e-12
    assert abs(quad(pi_Q, 0, np.inf)[0] - 1.0) < 1e-12
    mean_qs, _ = quad(lambda y: y * pi_qs(y), 0, np.inf)
    mean_Q, _ = quad(lambda y: y * pi_Q(y), 0, np.inf)
    assert abs(mean_qs - math.sqrt(math.pi) / 2.0) < 1e-12
    assert abs(mean_Q - 2.0 / math.sqrt(math.pi)) < 1e-12
    print(f"OU(1,1): mean_qs={mean_qs:.6f}, mean_Q={mean_Q:.6f}")

    # B3: θ=1, σ=2 -> ratio = 4/π
    c2 = 1.0 / 4.0
    m_qs2, _ = quad(lambda y: 2.0 * c2 * y * y * math.exp(-c2 * y * y), 0, np.inf)
    m_Q2, _ = quad(lambda y: (4.0 * c2 ** 1.5 / math.sqrt(math.pi)) * (y ** 3) * math.exp(-c2 * y * y), 0, np.inf)
    assert abs(m_qs2 - math.sqrt(math.pi)) < 1e-12
    assert abs(m_Q2 - 4.0 / math.sqrt(math.pi)) < 1e-12
    assert abs(m_Q2 / m_qs2 - 4.0 / math.pi) < 1e-12
    print(f"Ex B3 (theta=1,sigma=2): mean_qs={m_qs2:.4f}, mean_Q={m_Q2:.4f}, ratio={m_Q2/m_qs2:.4f}")


# ------------------------------------------------------------
# 4. フェラー拡散（絶滅時刻）と QSD の直接確認
# ------------------------------------------------------------
def check_feller():
    r = -0.7
    sigma = 1.2
    alpha = 2.0 * abs(r) / (sigma * sigma)
    for t in [0.5, 1.5, 3.0]:
        # E[P_X(T > t)] where X ~ Exp(alpha)
        S_exp, _ = quad(
            lambda x: alpha * math.exp(-alpha * x) * (1.0 - math.exp(-2.0 * r * x * math.exp(r * t) / (sigma * sigma * (math.exp(r * t) - 1.0)))),
            0, np.inf, limit=200
        )
        assert abs(S_exp - math.exp(-abs(r) * t)) < 1e-12, (t, S_exp)
    # ラプラス変換 E[e^{-qX_t}; T>t] = α e^{-|r|t}/(α+q)（X_0~Exp(α)）。
    # ψ_t(q) は閉じた式を使わず、ψ' = rψ - σ²ψ²/2, ψ_0 = q を数値で解く。
    def psi_ode(t, q):
        sol = solve_ivp(lambda s, y: r * y - 0.5 * sigma ** 2 * y ** 2, (0.0, t), [q],
                        method="Radau", rtol=1e-12, atol=1e-14)
        return sol.y[0, -1]

    for t in [0.5, 1.5]:
        psi_inf = psi_ode(t, 1e9)
        for q in [0.3, 1.0, 4.0]:
            psi_q = psi_ode(t, q)
            val, _ = quad(lambda x: alpha * math.exp(-alpha * x) * (math.exp(-x * psi_q) - math.exp(-x * psi_inf)),
                          0, np.inf, limit=200)
            rhs = alpha * math.exp(-abs(r) * t) / (alpha + q)
            assert abs(val - rhs) < 1e-6, (t, q, val, rhs)
    print("Feller QSD check OK (survival and Laplace transform)")


# ------------------------------------------------------------
# 4b. 演習 5.3（反射・吸収の展開係数）、5.4（π_qs の定数）、5.7（C_θ と極限）
# ------------------------------------------------------------
def check_exercises():
    # 演習5.3: 反射 BM が a に着く時刻は、(0, 2a) の両端吸収 BM を a+x から出した脱出時刻と同じ。
    # 固有展開を使わず鏡像法の生存確率から λ を数値微分で出す。
    a = 1.0

    def S_img(t, y, L=2.0 * a, M=8):
        tot = 0.0
        for m in range(-M, M + 1):
            tot += (norm_cdf((L - y - 2 * m * L) / math.sqrt(t)) - norm_cdf((-y - 2 * m * L) / math.sqrt(t))
                    - norm_cdf((L + y - 2 * m * L) / math.sqrt(t)) + norm_cdf((y - 2 * m * L) / math.sqrt(t)))
        return tot

    t, h = 0.6, 1e-4
    for x in [0.0, 0.5, 0.8]:
        lam = -(math.log(S_img(t + h, a + x)) - math.log(S_img(t - h, a + x))) / (2 * h)
        lead = (-math.pi ** 2 / (3 * a * a) * math.cos(3 * math.pi * x / (2 * a)) / math.cos(math.pi * x / (2 * a))
                * math.exp(-math.pi ** 2 * t / a ** 2))
        got = lam - math.pi ** 2 / (8 * a * a)
        assert abs(got / lead - 1.0) < 2e-2, (x, got, lead)

    # 演習5.4: π_qs の正規化定数を数値積分と比べる
    a, b, sig = 1.4, 0.9, 0.8
    I, _ = quad(lambda u: math.exp(b * u / sig ** 2) * math.sin(math.pi * u / a), 0, a)
    const = (b ** 2 / sig ** 4 + math.pi ** 2 / a ** 2) / ((math.pi / a) * (1.0 + math.exp(b * a / sig ** 2)))
    assert abs(const * I - 1.0) < 1e-12, const * I

    # 演習5.7: C_θ = θ/(σ²η)。ψ_θ を数値で正規化したものと比べる
    mu, sig = 1.0, 1.0
    gam = mu / sig ** 2
    star = mu ** 2 / (2 * sig ** 2)
    for theta in [0.375, 0.499999]:
        eta = math.sqrt(mu ** 2 - 2 * sig ** 2 * theta) / sig ** 2
        raw = lambda y: math.exp(-(gam - eta) * y) - math.exp(-(gam + eta) * y)
        Z, _ = quad(raw, 0, np.inf, limit=200)
        C = theta / (sig ** 2 * eta)
        for y in [0.3, 1.3, 4.0]:
            psi = raw(y) / Z
            assert abs(2 * C * math.exp(-gam * y) * math.sinh(eta * y) / psi - 1.0) < 1e-7, (theta, y)
            # L*ψ = -θψ を差分で
            f = lambda z: raw(z) / Z
            d = 1e-3
            res = mu * (f(y + d) - f(y - d)) / (2 * d) + 0.5 * sig ** 2 * (f(y + d) - 2 * f(y) + f(y - d)) / d ** 2
            assert abs(res + theta * f(y)) < 1e-5, (theta, y, res)
        assert raw(0.0) == 0.0
    # θ↑θ* の極限は γ² y e^{-γy}
    eta = 1e-5
    theta = (mu ** 2 - (eta * sig ** 2) ** 2) / (2 * sig ** 2)
    assert abs(theta - star) < 1e-9
    for y in [0.3, 1.3, 4.0]:
        val = 2 * theta / (sig ** 2 * eta) * math.exp(-gam * y) * math.sinh(eta * y)
        assert abs(val - gam ** 2 * y * math.exp(-gam * y)) < 1e-8, (y, val)
    print("Exercises 5.3, 5.4, 5.7 check OK")


# ------------------------------------------------------------
# 4c. 半直線 OU 過程の準定常分布の族と、1点出発のハザード展開
# ------------------------------------------------------------
def check_ou_qsd():
    theta, sigma = 0.8, 1.1
    v_inf = sigma ** 2 / (2 * theta)

    def p_killed(t, x, y):
        m = math.exp(-theta * t)
        tau = v_inf * (1 - m * m)
        return (math.exp(-(y - m * x) ** 2 / (2 * tau)) - math.exp(-(y + m * x) ** 2 / (2 * tau))) / math.sqrt(2 * math.pi * tau)

    R = lambda v, y: (y / v) * math.exp(-y * y / (2 * v))
    t = 0.6
    # (a)
    for y in [0.3, 1.0, 2.0]:
        lhs, _ = quad(lambda x: R(v_inf, x) * p_killed(t, x, y), 0, np.inf, limit=200)
        assert abs(lhs - math.exp(-theta * t) * R(v_inf, y)) < 1e-10
    # (b) u = z^{2/(1-a)} で u=0 の特異性を除く
    for a in [0.3, 0.7]:
        k = 2.0 / (1.0 - a)

        def mix(g):
            def integrand(z):
                u = z ** k
                return k * z ** (k - 1) * u ** (-(1 + a) / 2) * (v_inf + u) ** -0.5 * g(v_inf + u)
            v1, _ = quad(integrand, 0, 1, limit=200, epsabs=1e-13, epsrel=1e-12)
            v2, _ = quad(lambda u: u ** (-(1 + a) / 2) * (v_inf + u) ** -0.5 * g(v_inf + u), 1, np.inf,
                         limit=400, epsabs=1e-13, epsrel=1e-12)
            return v1 + v2

        Z = mix(lambda v: 1.0)
        for y in [0.5, 1.5]:
            # 左辺は x の積分を先に数値で行う（本文の R_v の移り方の式は使わない）
            lhs = mix(lambda v: quad(lambda x: R(v, x) * p_killed(t, x, y), 0, np.inf, limit=200,
                                     points=None)[0] if v < 1e3 else
                      quad(lambda x: R(v, x) * p_killed(t, x, y), 0, 60.0, limit=200)[0]) / Z
            rhs = math.exp(-a * theta * t) * mix(lambda v: R(v, y)) / Z
            assert abs(lhs / rhs - 1.0) < 1e-5, (a, y, lhs, rhs)

    # 1点出発: (λ-θ) e^{2θt} -> θ(1 - 2θx²/(3σ²))
    x = 1.0
    for t in [4.0, 5.0]:
        s = sigma ** 2 * math.expm1(2 * theta * t) / (2 * theta)
        z = x / math.sqrt(s)
        S = math.erf(z / math.sqrt(2.0))
        lam = (sigma ** 2 * math.exp(2 * theta * t) / (2 * s)) * 2 * z * norm_pdf(z) / S
        got = (lam - theta) * math.exp(2 * theta * t)
        assert abs(got - theta * (1 - 2 * theta * x * x / (3 * sigma ** 2))) < 1e-2, (t, got)
    print("OU QSD family and single-point expansion check OK")


# ------------------------------------------------------------
# 5. 記号計算 (SymPy): L*, L^h, 定常分布, 定数ドリフト変換, OU 第2固有関数
# ------------------------------------------------------------
def check_symbolic():
    if not HAS_SYMPY:
        print("SymPy not installed; skipping symbolic checks")
        return
    x, t, mu, sigma, theta, nu1, b = sp.symbols("x t mu sigma theta nu1 b", real=True)
    sig_p = sp.symbols("sig_p", positive=True)
    phi1 = sp.Function("phi1")(x)
    f = sp.Function("f")(x)
    bf = sp.Function("bf")(x)
    sf = sp.Function("sf")(x)

    # (a) L(phi1 * f) / phi1 + nu1 * f = L f + sigma^2 (phi1'/phi1) f' when L phi1 = -nu1 phi1
    L = lambda g: bf * sp.diff(g, x) + sp.Rational(1, 2) * sf ** 2 * sp.diff(g, x, 2)
    expr = sp.expand(L(phi1 * f) - f * L(phi1) - phi1 * L(f) - sf ** 2 * sp.diff(phi1, x) * sp.diff(f, x))
    assert expr == 0, expr

    # (b) L^*(f * m') = m' * L f where m' = 2 / (sigma^2 * s'), s' = exp(-∫2b/sigma^2)
    sp_inv = sp.Function("psi0")(x)  # 1/s', satisfies psi0' = (2 b / sigma^2) psi0
    mp = 2 * sp_inv / sf ** 2
    g = f * mp
    Lstar_g = -sp.diff(bf * g, x) + sp.Rational(1, 2) * sp.diff(sf ** 2 * g, x, 2)
    diff_id = sp.expand(Lstar_g - mp * L(f))
    # 代入: psi0' = 2*bf*psi0/sf^2, psi0'' = diff(...)
    dp = 2 * bf * sp_inv / sf ** 2
    ddp = sp.diff(dp, x).subs(sp.diff(sp_inv, x), dp)
    diff_id = sp.simplify(diff_id.subs(sp.diff(sp_inv, x, 2), ddp).subs(sp.diff(sp_inv, x), dp))
    assert diff_id == 0, diff_id

    # (c) 半直線 L^* ψ_θ = -θ ψ_θ (二重根 θ = μ²/(2σ²))
    gam = mu / sig_p ** 2
    psi_star = x * sp.exp(-gam * x)
    Lstar_bm = lambda u: mu * sp.diff(u, x) + sp.Rational(1, 2) * sig_p ** 2 * sp.diff(u, x, 2)
    res_star = sp.simplify(Lstar_bm(psi_star) + (mu ** 2 / (2 * sig_p ** 2)) * psi_star)
    assert res_star == 0, res_star

    # 一般の θ < μ²/(2σ²)
    th = sp.symbols("th", positive=True)
    disc = sp.sqrt(mu ** 2 - 2 * sig_p ** 2 * th)
    rp = (mu + disc) / sig_p ** 2
    rm = (mu - disc) / sig_p ** 2
    psi_th = sp.exp(-rm * x) - sp.exp(-rp * x)
    res_th = sp.simplify(Lstar_bm(psi_th) + th * psi_th)
    assert res_th == 0, res_th

    # (d) OU 固有関数 H_1, H_3
    L_ou = lambda g: -theta * x * sp.diff(g, x) + sp.Rational(1, 2) * sig_p ** 2 * sp.diff(g, x, 2)
    assert sp.simplify(L_ou(x) + theta * x) == 0
    h3 = x ** 3 - 3 * sig_p ** 2 * x / (2 * theta)
    assert sp.simplify(L_ou(h3) + 3 * theta * h3) == 0

    # (e) 演習 B2: 定数ドリフト dX = b dt + σ dW, φ(x) = e^{-bx/σ²} sin(kπx/a)
    a_sym, k_sym = sp.symbols("a k", positive=True)
    phi_d = sp.exp(-b * x / sig_p ** 2) * sp.sin(k_sym * sp.pi * x / a_sym)
    L_cd = lambda g: b * sp.diff(g, x) + sp.Rational(1, 2) * sig_p ** 2 * sp.diff(g, x, 2)
    nu_cd = b ** 2 / (2 * sig_p ** 2) + (k_sym * sp.pi * sig_p) ** 2 / (2 * a_sym ** 2)
    assert sp.simplify(L_cd(phi_d) + nu_cd * phi_d) == 0
    # Q過程のドリフト: b + σ² (φ1'/φ1) -> b が消える
    b_Q = sp.simplify(b + sig_p ** 2 * sp.diff(phi_d.subs(k_sym, 1), x) / phi_d.subs(k_sym, 1))
    assert sp.simplify(b_Q - (sp.pi * sig_p ** 2 / a_sym) * sp.cot(sp.pi * x / a_sym)) == 0

    # (f) 半直線 μ<0 の h変換ドリフト: |μ| + σ² h'/h = |μ| coth(|μ|x/σ²)
    mu_p = sp.symbols("mu_p", positive=True)
    h_neg = 1 - sp.exp(-2 * mu_p * x / sig_p ** 2)
    drift_neg = sp.simplify((mu_p + sig_p ** 2 * sp.diff(h_neg, x) / h_neg - mu_p * sp.coth(mu_p * x / sig_p ** 2)).rewrite(sp.exp))
    assert drift_neg == 0, drift_neg

    print("Symbolic checks OK (all identities == 0)")


if __name__ == "__main__":
    check_bm_interval()
    check_halfline_bm()
    check_ou()
    check_feller()
    check_exercises()
    check_ou_qsd()
    check_symbolic()
    print("ALL CHECKS PASSED")
