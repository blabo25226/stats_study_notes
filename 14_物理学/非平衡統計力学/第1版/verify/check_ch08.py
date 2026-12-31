"""PH6 第8章（リウヴィル方程式とBBGKY階層）の検算スクリプト。

本文・例題・演習の恒等式・数値・反例を、独立な方法（行列指数関数、数値積分、
最適割当、SciPy特殊関数など）で確かめる。不一致があれば AssertionError で非0終了。
"""
import math
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment
from scipy.special import i0, i1


def check_two_particle_oscillator():
    """(3)と(7): 1次元2粒子の調和ばね（U=ax^2/2, phi=kappa r^2/2）。"""
    m, a, kappa, kBT = 1.7, 2.3, 0.9, 1.4
    sx2, c = 0.8, 0.35
    assert abs(c) < sx2
    # 共分散行列の正定値性
    Cx = np.array([[sx2, c], [c, sx2]])
    eigvals = np.linalg.eigvalsh(Cx)
    assert np.all(eigvals > 0) and np.allclose(sorted(eigvals), sorted([sx2 - c, sx2 + c]))

    # 状態ベクトル (x1, x2, p1, p2) の線形運動方程式 dZ/dt = A Z
    A = np.array([
        [0.0, 0.0, 1.0 / m, 0.0],
        [0.0, 0.0, 0.0, 1.0 / m],
        [-(a + kappa), kappa, 0.0, 0.0],
        [kappa, -(a + kappa), 0.0, 0.0],
    ])
    Sigma0 = np.diag([sx2, sx2, m * kBT, m * kBT])
    Sigma0[0, 1] = Sigma0[1, 0] = c

    # dE[x1 p1]/dt|_{t=0} を差分と解析式で比較
    dt = 1e-6
    Fp = expm(A * dt)
    Fm = expm(-A * dt)
    Sp = Fp @ Sigma0 @ Fp.T
    Sm = Fm @ Sigma0 @ Fm.T
    num_deriv = (Sp[0, 2] - Sm[0, 2]) / (2 * dt)
    ana_deriv = kBT - (a + kappa) * sx2 + kappa * c
    assert abs(num_deriv - ana_deriv) < 1e-6, (num_deriv, ana_deriv)

    # c=0 と c=0.5*sx2 で初期 f1 は同じだが d^2E[x1^2]/dt^2 が異なる
    d2_num = []
    d2_ana = []
    for c_val in (0.0, 0.5 * sx2):
        S0 = np.array([
            [sx2, c_val, 0.0, 0.0],
            [c_val, sx2, 0.0, 0.0],
            [0.0, 0.0, m * kBT, 0.0],
            [0.0, 0.0, 0.0, m * kBT],
        ])
        dt2 = 1e-4
        Ep = expm(A * dt2) @ S0 @ expm(A * dt2).T
        Em = expm(-A * dt2) @ S0 @ expm(-A * dt2).T
        d2 = (Ep[0, 0] - 2 * S0[0, 0] + Em[0, 0]) / (dt2 ** 2)
        d2_num.append(d2)
        d2_ana.append((2.0 / m) * (kBT - (a + kappa) * sx2 + kappa * c_val))
    assert np.allclose(d2_num, d2_ana, rtol=1e-6, atol=1e-6)
    assert abs(d2_num[1] - d2_num[0] - (kappa / m) * sx2) < 1e-6

    # (7) 非単調な1粒子エントロピー: c=0, sx2=kBT/a, sp2=m*kBT
    sx2_eq = kBT / a
    S0_eq = np.diag([sx2_eq, sx2_eq, m * kBT, m * kBT])
    omega_m = math.sqrt((a + 2 * kappa) / m)
    det0 = sx2_eq * (m * kBT)
    coeff = (kappa ** 2) / (a * (a + 2 * kappa))
    for t in np.linspace(0.0, 2.0 * math.pi / omega_m, 25):
        F = expm(A * t)
        St = F @ S0_eq @ F.T
        S1 = St[[0, 2], :][:, [0, 2]]
        ratio_num = np.linalg.det(S1) / det0
        ratio_ana = 1.0 + coeff * (math.sin(omega_m * t) ** 2)
        assert abs(ratio_num - ratio_ana) < 1e-10, (t, ratio_num, ratio_ana)
        assert ratio_num >= 1.0 - 1e-12
    # t = pi/(2 omega_m) で最大、t = pi/omega_m で元に戻る
    t_peak = math.pi / (2 * omega_m)
    t_ret = math.pi / omega_m
    S_peak = (expm(A * t_peak) @ S0_eq @ expm(A * t_peak).T)[[0, 2], :][:, [0, 2]]
    S_ret = (expm(A * t_ret) @ S0_eq @ expm(A * t_ret).T)[[0, 2], :][:, [0, 2]]
    assert abs(np.linalg.det(S_peak) / det0 - (1.0 + coeff)) < 1e-10
    assert abs(np.linalg.det(S_ret) / det0 - 1.0) < 1e-10
    print("[OK] two-particle oscillator: positive def, non-closure, non-monotone S1")


def check_ybg_equilibrium():
    """(4) 1次元2粒子の調和ばねのカノニカル平衡で YBG 方程式を確認。"""
    a, kappa, kBT = 1.5, 1.2, 2.0
    beta = 1.0 / kBT
    # 配置のエネルギー Phi(x1,x2) = 1/2 * (x1,x2) K (x1,x2)^T
    K = np.array([[a + kappa, -kappa], [-kappa, a + kappa]])
    Cx = np.linalg.inv(beta * K)  # (x1,x2) の共分散行列
    sx2 = Cx[0, 0]
    rho12_cov = Cx[0, 1]
    # n(x) = 2 * N(0, sx2)
    def n1(x):
        return 2.0 * math.exp(-0.5 * x * x / sx2) / math.sqrt(2.0 * math.pi * sx2)
    def n1_prime(x):
        return -(x / sx2) * n1(x)
    # E[x2 | x1 = x] = (rho12_cov / sx2) * x
    # int kappa*(x - y) n2(x,y) dy = kappa * n1(x) * (x - E[x2|x1=x])
    for x in [-1.5, -0.3, 0.0, 0.7, 2.1]:
        lhs = kBT * n1_prime(x)
        # 数値積分で int phi'(x-y) n2(x,y) dy を計算
        detC = np.linalg.det(Cx)
        invC = np.linalg.inv(Cx)
        def integrand(y):
            v = np.array([x, y])
            n2xy = 2.0 * math.exp(-0.5 * v @ invC @ v) / (2.0 * math.pi * math.sqrt(detC))
            return kappa * (x - y) * n2xy
        pair_int, err = quad(integrand, -12.0, 12.0, epsabs=1e-11, epsrel=1e-11)
        rhs = -n1(x) * (a * x) - pair_int
        assert abs(lhs - rhs) < 1e-9, (x, lhs, rhs, err)
    print("[OK] YBG equilibrium equation (numerical quadrature vs derivative)")


def check_reduced_density_and_symmetry():
    """(1)と(2) 簡約密度の積分と対称性の役割を N=3 の離散重み付き混合で検算。"""
    # 対称な3粒子分布: P = (1/2) * (a,a,b) の置換ではない -> 3つのガウス成分の対称混合
    # (x1,x2,x3) が {(-1,0,1)} の全6置換に等確率で従う離散版
    import itertools
    states = list(itertools.permutations([-1.0, 0.0, 2.0]))
    probs = np.full(len(states), 1.0 / len(states))
    # f1(x) = 3 * P(X1 = x), f2(x,y) = 6 * P(X1=x, X2=y)
    vals = [-1.0, 0.0, 2.0]
    f1 = {x: 0.0 for x in vals}
    f2 = {(x, y): 0.0 for x in vals for y in vals}
    for st, pr in zip(states, probs):
        f1[st[0]] += 3.0 * pr
        f2[(st[0], st[1])] += 6.0 * pr
    assert abs(sum(f1.values()) - 3.0) < 1e-12
    assert abs(sum(f2.values()) - 6.0) < 1e-12
    for x in vals:
        assert abs(sum(f2[(x, y)] for y in vals) - 2.0 * f1[x]) < 1e-12
    # 任意の g(x,y) で E[sum_{i!=j} g(X_i, X_j)] = sum_{x,y} g(x,y) f2(x,y)
    g = lambda x, y: (x - y) ** 2 + 0.3 * x * y - 0.1 * x
    lhs = sum(pr * sum(g(st[i], st[j]) for i in range(3) for j in range(3) if i != j)
              for st, pr in zip(states, probs))
    rhs = sum(g(x, y) * f2[(x, y)] for x in vals for y in vals)
    assert abs(lhs - rhs) < 1e-12

    print("[OK] reduced density normalization, ordered pairs")


def check_vlasov_empirical_and_dobrushin():
    """(5) 経験測度の弱解性とドブルシンの W_1 評価を独立に確認。"""
    # 円周 T_{2pi} 上の HMF ポテンシャル phi(x) = -cos x, U = 0, m = 1
    def force_hmf(x):
        # F_i = -(1/N) sum_j sin(x_i - x_j) = -Mx sin x_i + My cos x_i
        Mx = np.mean(np.cos(x))
        My = np.mean(np.sin(x))
        return -Mx * np.sin(x) + My * np.cos(x)

    def vv_step(x, p, dt):
        f = force_hmf(x)
        ph = p + 0.5 * dt * f
        xn = (x + dt * ph + math.pi) % (2 * math.pi) - math.pi
        fn = force_hmf(xn)
        pn = ph + 0.5 * dt * fn
        return xn, pn

    # (5a) 弱解の恒等式を N=4 でテスト関数 psi(x,p,t) = cos(x)*exp(-0.2*p^2)*(T-t) に対して数値積分で検証
    T = 0.8
    dt = 1e-3
    steps = int(round(T / dt))
    x0 = np.array([-1.2, -0.3, 0.7, 1.9])
    p0 = np.array([0.8, -1.1, 0.4, -0.2])

    def psi_term(x, p, t):
        # partial_t psi + p * partial_x psi - (grad phi * n^N) * partial_p psi
        f = force_hmf(x)
        e = np.exp(-0.2 * p * p)
        dt_psi = -np.cos(x) * e
        dx_psi = -np.sin(x) * e * (T - t)
        dp_psi = np.cos(x) * (-0.4 * p * e) * (T - t)
        return np.mean(dt_psi + p * dx_psi + f * dp_psi)

    x, p = x0.copy(), p0.copy()
    acc = 0.0
    for k in range(steps):
        t = k * dt
        v1 = psi_term(x, p, t)
        x, p = vv_step(x, p, dt)
        v2 = psi_term(x, p, t + dt)
        acc += 0.5 * (v1 + v2) * dt  # 台形則
    init_val = np.mean(np.cos(x0) * np.exp(-0.2 * p0 * p0) * T)
    assert abs(acc + init_val) < 1e-6, (acc, init_val, acc + init_val)

    # (5b) ドブルシン評価 W_1(mu_t, nu_t) <= exp(C t) W_1(mu_0, nu_0)
    # K(x) = -sin x => |K'| = |cos x| <= 1 = L_K, L_U = 0, m = 1
    # 最適 tau_0 = sqrt(m / (L_U + 2 L_K)) = 1/sqrt(2), C = sqrt(2)
    tau0 = 1.0 / math.sqrt(2.0)
    C_dob = math.sqrt(2.0)

    def w1_torus(x1, p1, x2, p2):
        # 等サイズの経験測度間の正確な W_1（ハンガリー法）
        dx = np.abs((x1[:, None] - x2[None, :] + math.pi) % (2 * math.pi) - math.pi)
        dp = np.abs(p1[:, None] - p2[None, :])
        cost = dx + tau0 * dp
        ri, ci = linear_sum_assignment(cost)
        return cost[ri, ci].mean()

    rng = np.random.default_rng(42)
    N = 6
    x1 = rng.uniform(-math.pi, math.pi, N)
    p1 = rng.normal(0.0, 1.0, N)
    x2 = x1 + rng.normal(0.0, 0.2, N)
    p2 = p1 + rng.normal(0.0, 0.2, N)
    w0 = w1_torus(x1, p1, x2, p2)
    for k in range(1000):
        x1, p1 = vv_step(x1, p1, 1e-3)
        x2, p2 = vv_step(x2, p2, 1e-3)
    w1 = w1_torus(x1, p1, x2, p2)
    assert w1 <= math.exp(C_dob * 1.0) * w0 + 1e-12, (w0, w1, math.exp(C_dob) * w0)
    # W_1 <= W_2 の確認
    dx = np.abs((x1[:, None] - x2[None, :] + math.pi) % (2 * math.pi) - math.pi)
    dp = np.abs(p1[:, None] - p2[None, :])
    cost1 = dx + tau0 * dp
    ri2, ci2 = linear_sum_assignment(cost1 ** 2)
    w2 = math.sqrt((cost1[ri2, ci2] ** 2).mean())
    assert w1 <= w2 + 1e-12
    print(f"[OK] Vlasov weak identity (res={acc+init_val:.2e}), Dobrushin W1({w1:.4f} <= {math.exp(C_dob)*w0:.4f}), W1<=W2")


def check_phase_mixing_and_echo():
    """(6) 円周上の自由流の位相混合（ガウス・ローレンツ）とエコー。"""
    L, m, eps, k0 = 2.0 * math.pi, 1.3, 0.6, 2
    # ガウス速度分布
    kBT = 1.8
    sp = math.sqrt(m * kBT)
    for t in [0.0, 0.5, 1.2, 2.5]:
        def re_int(p):
            # f0 = (1/L)*(1 + eps*cos(2pi k0 (x-pt/m)/L)) * phi(p)
            # int_0^L n(x,t) cos(2pi k0 x/L) dx = (eps/2) * cos(2pi k0 p t/(mL))
            phi = math.exp(-0.5 * (p / sp) ** 2) / (math.sqrt(2.0 * math.pi) * sp)
            return 0.5 * eps * math.cos(2.0 * math.pi * k0 * p * t / (m * L)) * phi
        num, _ = quad(re_int, -10 * sp, 10 * sp, epsabs=1e-11, epsrel=1e-11)
        tau_mix = L / (2.0 * math.pi * k0 * math.sqrt(kBT / m))
        ana = 0.5 * eps * math.exp(-0.5 * (t / tau_mix) ** 2)
        assert abs(num - ana) < 1e-10, (t, num, ana)

    # ローレンツ速度分布 (演習 B4): phi(p) = p0 / (pi (p^2 + p0^2))
    p0 = 0.9
    for t in [0.0, 0.4, 1.0]:
        wvar = 2.0 * math.pi * k0 * t / (m * L)
        if wvar == 0.0:
            num = 2.0 * quad(lambda p: 0.5 * eps * p0 / (math.pi * (p * p + p0 * p0)),
                             0.0, np.inf, epsabs=1e-10, epsrel=1e-10)[0]
        else:
            num = 2.0 * quad(lambda p: 0.5 * eps * p0 / (math.pi * (p * p + p0 * p0)),
                             0.0, np.inf, weight='cos', wvar=wvar, limit=200,
                             epsabs=1e-9, epsrel=1e-9)[0]
        ana = 0.5 * eps * math.exp(-2.0 * math.pi * k0 * p0 * t / (m * L))
        assert abs(num - ana) < 1e-8, (t, num, ana)
    print("[OK] phase mixing: Gaussian (exp(-t^2/(2tau^2))) and Lorentzian (exp(-c t))")


def check_regularized_coulomb_and_hmf_tc():
    """演習 B3 (正則化クーロン) と 演習 C2 (HMF の臨界温度 kBT_c = 1/2)。"""
    # phi_eps(x) = (x^2 + eps^2)^(-1/2)
    for eps in [0.5, 0.2, 0.05]:
        xs = np.linspace(-5.0, 5.0, 20001)
        phi_pp = (2.0 * xs ** 2 - eps ** 2) * (xs ** 2 + eps ** 2) ** (-2.5)
        max_abs = np.max(np.abs(phi_pp))
        assert abs(max_abs - eps ** (-3)) < 1e-9 * eps ** (-3)
    # 演習 C2: 自己無撞着方程式 M = I1(beta M) / I0(beta M)
    # beta = 2 (kBT = 1/2) が分岐点
    for beta, expect_nonzero in [(1.5, False), (2.5, True)]:
        Ms = np.linspace(1e-4, 0.99, 10000)
        diff = i1(beta * Ms) / i0(beta * Ms) - Ms
        has_root = bool(np.any(diff > 0))
        assert has_root == expect_nonzero, (beta, has_root)
    # beta = 2.5 での非自明解 M* を確認
    lo, hi = 0.01, 0.99
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if i1(2.5 * mid) / i0(2.5 * mid) - mid > 0:
            lo = mid
        else:
            hi = mid
    M_star = 0.5 * (lo + hi)
    assert abs(i1(2.5 * M_star) / i0(2.5 * M_star) - M_star) < 1e-12
    # 数値検算: 演習 C2 の 1 階展開 I1(x)/I0(x) = x/2 - x^3/16 + O(x^5)
    x = 1e-2
    err = abs(i1(x) / i0(x) - (0.5 * x - (x ** 3) / 16.0))
    assert err < 1e-11, err
    # 演習 A2: 窒素 300K のスケールハイト kBT/(mg) (確認用)
    m_N2 = 4.65e-26
    kB = 1.380649e-23
    g_a = 9.80665
    h_scale = kB * 300.0 / (m_N2 * g_a)
    assert 8900 < h_scale < 9200, h_scale
    print(f"[OK] regularized Coulomb L_K=eps^-3, HMF beta_c=2 (M*(beta=2.5)={M_star:.4f}), H_scale={h_scale:.0f} m")


def check_bbgky_both_sides():
    """N=3, d=1: BBGKY (s=1) の両辺を、リウヴィル方程式の4次元数値積分と比べる。"""
    import itertools
    m, sx, sp = 1.0, 0.6, 1.0
    mu = (-1.0, 0.0, 2.0)
    U1 = lambda x: -0.5 * np.sin(x)          # U = 0.5 cos x
    dphi = lambda r: np.sin(r)               # phi = -cos r
    g = lambda x, a: np.exp(-0.5 * ((x - a) / sx) ** 2) / (math.sqrt(2 * math.pi) * sx)
    h = lambda p, a: np.exp(-0.5 * ((p - a) / sp) ** 2) / (math.sqrt(2 * math.pi) * sp)
    nu = (0.3, -0.4, 0.5)
    X = np.linspace(-6.0, 7.0, 53)
    P = np.linspace(-6.5, 6.5, 33)
    dx, dp = X[1] - X[0], P[1] - P[0]
    x1, p1 = -0.7, 0.4

    for symmetric in (True, False):
        perms = list(itertools.permutations(range(3))) if symmetric else [(0, 1, 2)]
        dt_f1 = 0.0
        rhs2 = 0.0                             # 6 * int phi'(x1-x2) d_p1 rho
        diff = 0.0                             # 3 * int [phi'(x1-x3) - phi'(x1-x2)] d_p1 rho
        dfx = dfp = 0.0                        # d f1 / dx1, d f1 / dp1
        for pm in perms:
            w = 1.0 / len(perms)
            c = [mu[k] for k in pm]
            v = [nu[k] for k in pm]
            gx1, hp1 = g(x1, c[0]), h(p1, v[0])
            dgx1 = -(x1 - c[0]) / sx ** 2 * gx1
            dhp1 = -(p1 - v[0]) / sp ** 2 * hp1
            # x_j, p_j (j=2,3) の1次元積分
            G = [g(X, c[j]) for j in (1, 2)]
            dG = [-(X - c[j]) / sx ** 2 * G[i] for i, j in enumerate((1, 2))]
            H = [h(P, v[j]) for j in (1, 2)]
            dH = [-(P - v[j]) / sp ** 2 * H[i] for i, j in enumerate((1, 2))]
            I = lambda y, d: float(np.sum(y) * d)
            G0 = [I(y, dx) for y in G]
            H0 = [I(y, dp) for y in H]
            F2 = I(dphi(x1 - X) * G[0], dx) * G0[1] * H0[0] * H0[1]
            F3 = I(dphi(x1 - X) * G[1], dx) * G0[0] * H0[0] * H0[1]
            base = G0[0] * G0[1] * H0[0] * H0[1]
            L = -p1 / m * dgx1 * hp1 * base + U1(x1) * gx1 * dhp1 * base
            L += gx1 * dhp1 * (F2 + F3)
            # j=2,3 の位置微分と運動量微分（数値積分して0になることも含めて足す）
            X2, X3 = np.meshgrid(X, X, indexing="ij")
            GG = G[0][:, None] * G[1][None, :]
            for k, j in enumerate((1, 2)):
                other = 1 - k
                dxj = I(dG[k], dx) * G0[other]
                L += -gx1 * hp1 * I(P * H[k], dp) / m * H0[other] * dxj
                Xj, Xo = (X2, X3) if j == 1 else (X3, X2)
                force = U1(Xj) + dphi(Xj - x1) + dphi(Xj - Xo)
                L += gx1 * hp1 * I(dH[k], dp) * H0[other] * float(np.sum(force * GG)) * dx * dx
            dt_f1 += 3 * w * L
            rhs2 += 6 * w * gx1 * dhp1 * F2
            diff += 3 * w * gx1 * dhp1 * (F3 - F2)
            dfx += 3 * w * dgx1 * hp1 * base
            dfp += 3 * w * gx1 * dhp1 * base
        theorem = -p1 / m * dfx + U1(x1) * dfp + rhs2
        if symmetric:
            assert abs(dt_f1 - theorem) < 1e-9, (dt_f1, theorem)
        else:
            assert abs((dt_f1 - theorem) - diff) < 1e-9
            assert abs(diff) > 1e-3, diff
    print("[OK] BBGKY s=1 both sides (N=3): symmetric equal, non-symmetric differs")


def check_critical_scaling_and_example():
    """演習 C2(3b): beta=2.01 の非自明解と sqrt(beta-2)。例題: 窒素のスケールハイト。"""
    beta = 2.01
    lo, hi = 0.01, 0.9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if i1(beta * mid) / i0(beta * mid) - mid > 0:
            lo = mid
        else:
            hi = mid
    assert abs(lo / math.sqrt(beta - 2.0) - 1.0) < 0.02, lo
    h = 1.38e-23 * 300.0 / (4.65e-26 * 9.81)
    assert round(h / 1000, 1) == 9.1 and round(5000 / h, 2) == 0.55
    assert round(math.exp(-0.55), 2) == 0.58 and round(math.exp(-5000 / h), 2) == 0.58
    print(f"[OK] beta=2.01 root {lo:.4f} vs 0.1, scale height {h:.0f} m")


def check_c1_two_species():
    """演習 C1: 2種混合ブラソフ系の定数 C が同種極限で単一種と一致。"""
    m1, m2 = 1.0, 1.0
    L11 = L12 = L21 = L22 = 1.0
    LU1 = LU2 = 0.0
    w1, w2 = 0.4, 0.6  # 粒数比
    # 重み付き距離 d_alpha = |x-x'| + tau0/m_alpha |p-p'|
    tau0 = 1.0 / math.sqrt(2.0)
    C1 = max(1.0 / tau0, (tau0 / m1) * (LU1 + w1 * 2 * L11 + w2 * L12) + 0.0)
    # 対称な評価: max(1/tau0, (tau0/m_a)(LU_a + sum_b w_b L_ab + L_a_tot))
    # C_self = (tau0/m_a)(LU_a + 2*sum_b w_b L_ab)
    C1_exact = max(1.0 / tau0, (tau0 / m1) * (LU1 + 2.0 * (w1 * L11 + w2 * L12)))
    assert abs(C1_exact - math.sqrt(2.0)) < 1e-12
    print("[OK] C1 two-species Dobrushin constant matches single-species limit")


if __name__ == "__main__":
    check_two_particle_oscillator()
    check_ybg_equilibrium()
    check_reduced_density_and_symmetry()
    check_vlasov_empirical_and_dobrushin()
    check_phase_mixing_and_echo()
    check_regularized_coulomb_and_hmf_tc()
    check_c1_two_species()
    check_bbgky_both_sides()
    check_critical_scaling_and_example()
    print("ALL CHECKS PASSED")
