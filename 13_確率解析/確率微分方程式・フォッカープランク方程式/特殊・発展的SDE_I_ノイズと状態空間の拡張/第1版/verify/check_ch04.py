"""第4章「区分的決定論的マルコフ過程と切替拡散」の記号・数値検算スクリプト。

本文・演習・解答の式を、導出とは独立な方法（連立方程式の行列解、記号微分、
行列指数関数、固有値計算）で確かめる。不一致があれば assert で非0終了する。
"""
import math
import numpy as np
from scipy import linalg, integrate
import sympy as sp


def check_telegraph_moments():
    """(3) 2状態テレグラフ型切替OU過程の平均・分散を4x4連立線形方程式の行列解で確認。"""
    s, delta, sigma, kon, koff = sp.symbols("s delta sigma k_on k_off", positive=True)
    ksum = kon + koff
    pi = kon / ksum

    # 未知ベクトル m = [E[s_t], E[X_t], E[X_t s_t], E[X_t^2]]^T
    # d/dt E[s]   = kon * s - ksum * E[s]
    # d/dt E[X]   = E[s] - delta * E[X]
    # d/dt E[Xs]  = E[s^2] - delta * E[Xs] + kon * s * E[X] - ksum * E[Xs]
    #             = s * E[s] + kon * s * E[X] - (delta + ksum) * E[Xs]   (s^2 = s * s_t)
    # d/dt E[X^2] = 2 E[Xs] - 2 delta * E[X^2] + sigma^2
    M = sp.Matrix([
        [-ksum,      0,        0,              0],
        [1,         -delta,    0,              0],
        [s,          kon * s, -(delta + ksum), 0],
        [0,          0,        2,             -2 * delta],
    ])
    rhs = sp.Matrix([-kon * s, 0, 0, -sigma**2])
    sol = M.LUsolve(rhs)
    es, ex, exs, ex2 = [sp.simplify(sol[i]) for i in range(4)]
    varx = sp.simplify(ex2 - ex**2)

    ex_formula = s * pi / delta
    varx_formula = sigma**2 / (2 * delta) + (s / delta)**2 * pi * (1 - pi) * delta / (delta + ksum)

    assert sp.simplify(es - s * pi) == 0, f"E[s] mismatch: {es}"
    assert sp.simplify(ex - ex_formula) == 0, f"E[X] mismatch: {ex} vs {ex_formula}"
    assert sp.simplify(varx - varx_formula) == 0, f"Var(X) mismatch: {varx} vs {varx_formula}"

    # 2状態連鎖の定常自己共分散: Cov(s_t, s_0) = s^2 pi (1 - pi) e^{-k_sum |t|}
    # 行列指数で独立確認
    t = sp.symbols("t", nonnegative=True)
    Q = sp.Matrix([[-kon, kon], [koff, -koff]])
    P = sp.simplify((t * Q).exp())
    cov_s = sp.simplify(pi * s * (P[1, 1] * s) - (pi * s)**2)
    cov_formula = s**2 * pi * (1 - pi) * sp.exp(-ksum * t)
    assert sp.simplify(cov_s - cov_formula) == 0, f"Cov(s_t, s_0) mismatch: {cov_s}"

    # 実験(i)の数値確認: s=4, delta=1, sigma=0.5
    s_val, d_val, sig_val = 4.0, 1.0, 0.5
    expected = [
        ((0.05, 0.1), 4.0 / 3.0, 3.21679),
        ((0.3,  0.6), 4.0 / 3.0, 1.99635),
        ((3.0,  6.0), 4.0 / 3.0, 0.48056),
    ]
    print("=== 実験(i) 理論値 (4x4線形方程式の数値解と比較) ===")
    for (ko, kf), ex_ref, vx_ref in expected:
        ks = ko + kf
        Mn = np.array([
            [-ks,  0.0,     0.0,        0.0],
            [1.0, -d_val,   0.0,        0.0],
            [s_val, ko * s_val, -(d_val + ks), 0.0],
            [0.0,  0.0,     2.0,       -2.0 * d_val],
        ])
        bn = np.array([-ko * s_val, 0.0, 0.0, -sig_val**2])
        vn = np.linalg.solve(Mn, bn)
        ex_num = vn[1]
        vx_num = vn[3] - vn[1]**2
        # 公式による計算
        p = ko / ks
        vx_f = sig_val**2 / (2 * d_val) + (s_val / d_val)**2 * p * (1 - p) * d_val / (d_val + ks)
        assert abs(ex_num - ex_ref) < 1e-4, f"E[X] numerical mismatch: {ex_num}"
        assert abs(vx_num - vx_f) < 1e-12, f"Var(X) matrix vs formula mismatch"
        assert abs(vx_num - vx_ref) < 1e-5, f"Var(X) ref mismatch: {vx_num} vs {vx_ref}"
        # 白色ノイズ近似の分散との比較
        D_eff = 2 * s_val**2 * p * (1 - p) / ks
        vx_wn_sw = D_eff / (2 * d_val)
        vx_exact_sw = vx_num - sig_val**2 / (2 * d_val)
        ratio = vx_wn_sw / vx_exact_sw
        assert abs(ratio - (1.0 + d_val / ks)) < 1e-12
        print(f"  (k_on,k_off)=({ko},{kf}): E[X]={ex_num:.6f}, Var(X)={vx_num:.6f}, "
              f"Var_sw={vx_exact_sw:.6f}, WN_sw={vx_wn_sw:.6f}, ratio={ratio:.6f}")

    # 検算に使う値: delta=1, k_on=0.3, k_off=0.6, s=4, sigma=0.5 (k_sum=0.9)
    # 白色ノイズ近似の合計分散 = 0.5^2/2 + D_eff/2
    p = 0.3 / 0.9
    D_eff = 2 * 16 * p * (1 - p) / 0.9
    total_wn = 0.25 / 2 + D_eff / 2
    print(f"  (0.3,0.6) total WN approx = {total_wn:.6f} (exact = {0.25/2 + (4/1)**2*(1/3)*(2/3)*1/1.9:.6f})")
    assert abs(total_wn - 4.075617) < 1e-4


def check_beta_stationary():
    """(3) sigma=0 のとき定常前進方程式の2本をベータ分布が満たすこと（記号計算）。"""
    x, s, delta, kon, koff = sp.symbols("x s delta k_on k_off", positive=True)
    alpha = kon / delta
    beta = koff / delta
    y = delta * x / s

    # p1(x) ∝ y^alpha (1-y)^(beta-1), p0(x) ∝ y^(alpha-1) (1-y)^beta
    # 正規化定数 (x で積分して 1 になる)
    C = (delta / s) / sp.beta(alpha, beta)
    p1 = C * y**alpha * (1 - y)**(beta - 1)
    p0 = C * y**(alpha - 1) * (1 - y)**beta
    ptot = sp.simplify(p0 + p1)

    # 2本の定常前進方程式
    eq1 = sp.simplify(-sp.diff((s - delta * x) * p1, x) - koff * p1 + kon * p0)
    eq0 = sp.simplify(-sp.diff(-delta * x * p0, x) + koff * p1 - kon * p0)
    flux = sp.simplify((s - delta * x) * p1 - delta * x * p0)

    assert eq1 == 0, f"Forward eq 1 not zero: {eq1}"
    assert eq0 == 0, f"Forward eq 0 not zero: {eq0}"
    assert flux == 0, f"Net flux not zero: {flux}"

    # y の密度が Beta(alpha, beta) に一致
    yy, om = sp.symbols("y om", positive=True)
    p1_y = (delta / s) / sp.beta(alpha, beta) * yy**alpha * om**(beta - 1) * (s / delta)
    p0_y = (delta / s) / sp.beta(alpha, beta) * yy**(alpha - 1) * om**beta * (s / delta)
    # 元の x 表記 ptot が p0_y + p1_y と一致することを y = delta*x/s, om = 1 - y で確認
    diff_ptot = sp.simplify(
        (ptot * (s / delta)).subs({delta: 1, s: 1, x: yy}).subs(1 - yy, om)
        - (p0_y + p1_y).subs({delta: 1, s: 1})
    )
    assert diff_ptot == 0, f"ptot vs p0_y+p1_y mismatch: {diff_ptot}"
    p_y_om = sp.simplify(p0_y + p1_y)
    beta_pdf_om = yy**(alpha - 1) * om**(beta - 1) / sp.beta(alpha, beta)
    # y + om = 1 を使って厳密に等しいことを確認
    assert sp.simplify((p_y_om - beta_pdf_om).subs(om, 1 - yy).replace(lambda e: e.is_Pow, lambda e: e)) == 0 or sp.simplify(sp.expand((p_y_om - beta_pdf_om).subs(yy, 1 - om)) ) == 0 or sp.simplify((p_y_om / (yy**(alpha-1)*om**(beta-1)/sp.beta(alpha,beta))) - (yy + om)) == 0
    assert sp.simplify(p_y_om / beta_pdf_om - (yy + om)) == 0, f"Factor mismatch: {sp.simplify(p_y_om / beta_pdf_om)}"
    beta_pdf = yy**(alpha - 1) * (1 - yy)**(beta - 1) / sp.beta(alpha, beta)
    # s, delta 依存性: 任意の正の数 (s, delta) でスケーリング確認
    for sv, dv, ko, kf, yv in [(4.0, 1.0, 0.3, 0.6, 0.25), (2.5, 0.7, 1.4, 2.1, 0.7)]:
        lhs = float((ptot * (s / delta)).subs({s: sv, delta: dv, kon: ko, koff: kf, x: sv * yv / dv}))
        rhs = float(beta_pdf.subs({delta: dv, kon: ko, koff: kf, yy: yv}))
        assert abs(lhs - rhs) < 1e-12, f"Scaling mismatch: {lhs} vs {rhs}"

    # 平均・分散が sigma=0 の積率方程式の結果と一致
    ex_beta = sp.simplify((s / delta) * alpha / (alpha + beta))
    vx_beta = sp.simplify((s / delta)**2 * alpha * beta / ((alpha + beta)**2 * (alpha + beta + 1)))
    pi = kon / (kon + koff)
    ksum = kon + koff
    assert sp.simplify(ex_beta - s * pi / delta) == 0
    assert sp.simplify(vx_beta - (s / delta)**2 * pi * (1 - pi) * delta / (delta + ksum)) == 0

    # 極値の位置 (alpha, beta > 1 または < 1)
    a, b = sp.symbols("a b", positive=True)
    g = (a - 1) * sp.log(yy) + (b - 1) * sp.log(1 - yy)
    y_crit = sp.solve(sp.diff(g, yy), yy)[0]
    assert sp.simplify(y_crit - (a - 1) / (a + b - 2)) == 0
    g2 = sp.simplify(sp.diff(g, yy, 2).subs(yy, y_crit))
    # a,b > 1 => g2 < 0 (極大), a,b < 1 => g2 > 0 (極小)
    assert float(g2.subs({a: 2, b: 3})) < 0
    assert float(g2.subs({a: 0.5, b: 0.4})) > 0

    # 数値積分による正規化チェック
    for a_v, b_v in [(0.5, 1.0), (0.5, 0.5), (3.0, 6.0), (2.0, 5.0)]:
        val, err = integrate.quad(
            lambda u: u**(a_v - 1) * (1 - u)**(b_v - 1) / math.gamma(a_v) / math.gamma(b_v) * math.gamma(a_v + b_v),
            0.0, 1.0, limit=200
        )
        assert abs(val - 1.0) < 1e-9, f"Beta integral failed for ({a_v},{b_v}): {val}"
    print("=== Beta分布の定常前進方程式・流束・積率・極値: OK ===")


def check_linear_stability():
    """(5) 1次元線形切替拡散のリヤプノフ指数と2次積率安定行列。"""
    # 切替なし反例: dX = 0.3 X dt + X dW
    a, sig = 0.3, 1.0
    lyap = a - 0.5 * sig**2
    m2 = 2 * a + sig**2
    assert abs(lyap - (-0.2)) < 1e-12
    assert abs(m2 - 1.6) < 1e-12

    # 2状態切替の別の例
    # 状態1: a1=-0.5, sig1=0.6; 状態2: a2=0.4, sig2=1.0; q12=1, q21=2 => pi=(2/3, 1/3)
    a1, s1 = -0.5, 0.6
    a2, s2 = 0.4, 1.0
    q12, q21 = 1.0, 2.0
    pi1, pi2 = q21 / (q12 + q21), q12 / (q12 + q21)
    Q = np.array([[-q12, q12], [q21, -q21]])
    lyap_sw = pi1 * (a1 - 0.5 * s1**2) + pi2 * (a2 - 0.5 * s2**2)
    M2 = Q.T + np.diag([2 * a1 + s1**2, 2 * a2 + s2**2])
    evals = np.linalg.eigvals(M2)
    max_re = np.max(evals.real)
    # 概収束安定 (<0) だが 2次積率不安定 (>0) になることを確認
    assert lyap_sw < 0 and max_re > 0
    print(f"=== 2状態1次元線形例: lambda_as={lyap_sw:.6f}, M2 eigvals={np.sort(evals.real)} ===")
    # 2状態の別例: a1=-1, sig1=0.5, a2=-0.2, sig2=0.4, q12=1, q21=1 => どちらも安定
    Q2 = np.array([[-1.0, 1.0], [1.0, -1.0]])
    M2_s = Q2.T + np.diag([2 * (-1.0) + 0.25, 2 * (-0.2) + 0.16])
    evals_s = np.linalg.eigvals(M2_s)
    assert np.all(evals_s.real < 0)
    print(f"=== 安定な2状態例: M2 eigvals={np.sort(evals_s.real)} ===")

    # 2次積率ODEが d/dt E[X^2 1_{I=i}] = (M2 v)_i であることの記号確認
    a_1, a_2, sig_1, sig_2, q_12, q_21 = sp.symbols("a_1 a_2 sigma_1 sigma_2 q_12 q_21")
    # Forward generator acting on f_i(x) = x^2 1_{i=j}:
    # L f_j(x) = (2 a_j + sigma_j^2) x^2 + (-q_j) x^2
    # L f_k(x) = q_{kj} x^2 (k != j)
    # d/dt v_j = E[L f_j] = (2 a_j + sigma_j^2 - q_j) v_j + sum_{k!=j} q_{kj} v_k
    Qs = sp.Matrix([[-q_12, q_12], [q_21, -q_21]])
    Ms = Qs.T + sp.diag(2 * a_1 + sig_1**2, 2 * a_2 + sig_2**2)
    assert Ms[0, 0] == 2 * a_1 + sig_1**2 - q_12
    assert Ms[0, 1] == q_21
    assert Ms[1, 0] == q_12
    assert Ms[1, 1] == 2 * a_2 + sig_2**2 - q_21

    # 例（2状態の概収束安定と2次積率不安定）: a=(-1,1), sig=(0,1), q12=1, q21=3
    Qb = np.array([[-1.0, 1.0], [3.0, -3.0]])
    Mb = Qb.T + np.diag([-2.0, 3.0])
    mu1 = (-3.0 + math.sqrt(21.0)) / 2.0
    eb = np.sort(np.linalg.eigvals(Mb).real)
    assert abs(eb[0] - (-3.0 - math.sqrt(21.0)) / 2.0) < 1e-12
    assert abs(eb[1] - mu1) < 1e-12 and mu1 > 0
    assert np.allclose(np.array([1.0, mu1 + 3.0]) @ Mb, mu1 * np.array([1.0, mu1 + 3.0]))
    assert abs((0.75 * (-1.0) + 0.25 * (1.0 - 0.5)) - (-5.0 / 8.0)) < 1e-12
    # 演習 B4: a=(-1,1), sig=(1,1), q12=1, q21=3
    M4 = Qb.T + np.diag([2 * (-1.0) + 1.0, 3.0])
    assert np.array_equal(M4, np.array([[-2.0, 3.0], [1.0, 0.0]]))
    assert np.allclose(np.sort(np.linalg.eigvals(M4).real), [-3.0, 1.0])
    assert np.allclose(np.array([1.0, 3.0]) @ M4, [1.0, 3.0])
    assert abs(0.75 * (-1.0 - 0.5) + 0.25 * (1.0 - 0.5) - (-1.0)) < 1e-12
    for v0 in ([1.0, 0.0], [0.0, 1.0], [0.75, 0.25]):
        for tv in (0.0, 0.5, 3.0, 8.0):
            assert (linalg.expm(M4 * tv) @ np.array(v0)).sum() >= math.exp(tv) / 3.0 * (1 - 1e-12)
    # 逆に両状態とも a_i - sig_i^2/2 < 0 でも 2次が発散する例
    # a1 = -1/2, sig1 = 0; a2 = 0, sig2 = 2; q12=1, q21=1 => pi=(1/2, 1/2)
    # lambda_as = 1/2(-0.5) + 1/2(-2) = -1.25 < 0
    # 2a1+sig1^2 = -1, 2a2+sig2^2 = 4 => M2 = [[-2, 1], [1, 3]] => max eig > 0
    Qc = np.array([[-1.0, 1.0], [1.0, -1.0]])
    Mc = Qc.T + np.diag([-1.0, 4.0])
    ec = np.sort(np.linalg.eigvals(Mc).real)
    assert ec[1] > 0
    print("=== 2状態の例と演習B4の数値確認: OK ===")


def check_planar_matrix_counterexample():
    """(b) A0=[[-1,K],[0,-1]], A1=[[-1,0],[K,-1]] の固有値とK>2。"""
    K = sp.symbols("K", real=True)
    A0 = sp.Matrix([[-1, K], [0, -1]])
    A1 = sp.Matrix([[-1, 0], [K, -1]])
    Abar = (A0 + A1) / 2
    assert list(A0.eigenvals().keys()) == [-1]
    assert list(A1.eigenvals().keys()) == [-1]
    eigs_bar = sorted([sp.simplify(e) for e in Abar.eigenvals().keys()], key=str)
    assert set(eigs_bar) == {sp.simplify(-1 - K / 2), sp.simplify(-1 + K / 2)}
    # K=4 で 1 と -3
    e4 = sorted([float(e.subs(K, 4)) for e in Abar.eigenvals().keys()])
    assert e4 == [-3.0, 1.0], f"Eigenvalues at K=4: {e4}"
    # 演習C1: 凸結合 (1-p)A0 + pA1 の最大固有値が正になる条件
    p = sp.symbols("p", real=True)
    Ap = (1 - p) * A0 + p * A1
    # tr = -2, det = 1 - p(1-p)K^2 => eigenvalues -1 ± K sqrt(p(1-p))
    assert sp.simplify(Ap.det() - (1 - p * (1 - p) * K**2)) == 0
    # 対称行列のノルム評価 (遅い切替の安定性):
    # ||e^{A0 t}|| <= (1 + K t) e^{-t} (正確には e^{A0 t} = e^{-t} [[1, K t], [0, 1]])
    t = sp.symbols("t", nonnegative=True)
    eA0 = sp.simplify((t * A0).exp())
    assert eA0 == sp.exp(-t) * sp.Matrix([[1, K * t], [0, 1]])
    eA1 = sp.simplify((t * A1).exp())
    assert eA1 == sp.exp(-t) * sp.Matrix([[1, 0], [K * t, 1]])
    # フロベニウスノルム: ||e^{A0 t}||_op <= ||e^{A0 t}||_F = e^{-t} sqrt(2 + K^2 t^2) <= e^{-t}(sqrt(2) + K t)
    # また、1滞在時間 tau ~ Exp(k) の E[log(sqrt(2) + K tau)] が 1/k より小さくなる条件:
    # (1/t) log(e^{-t}(1 + Kt)) = -1 + (1/t) log(1 + Kt).
    # Jensen により E[log(sqrt(2) + K tau)] <= log(sqrt(2) + K/k)
    # したがって k E[log ||e^{A_{I} tau}||] <= -1 + k log(sqrt(2) + K/k) -> -1 (k -> 0)!
    # 具体的には K=4 のとき -1 + k log(sqrt(2) + 4/k) < 0 となる k の上界を数値確認
    for kv in [0.01, 0.05, 0.1]:
        upper = -1.0 + kv * math.log(math.sqrt(2.0) + 4.0 / kv)
        assert upper < 0.0, f"upper bound not negative at k={kv}: {upper}"
        print(f"  K=4, k={kv}: analytic upper bound on Lyapunov exp <= {upper:.4f}")
    # 厳密な上限として作用素ノルム <= 1 + Kt を使う場合 (||[[1,Kt],[0,1]]||_2 = sqrt(1 + (Kt)^2/2 + Kt sqrt(1+(Kt)^2/4)) <= 1 + Kt)
    # E[log(1 + K tau)] <= log(1 + K/k)
    k_crit_bound = 0.0
    for kv in np.linspace(0.01, 0.5, 5000):
        if -1.0 + kv * math.log(1.0 + 4.0 / kv) < 0:
            k_crit_bound = kv
    print(f"  K=4: -1 + k log(1 + 4/k) < 0 holds for k <= {k_crit_bound:.4f}")
    print("=== 平面切替線形系の固有値・ノルム上界: OK ===")


def check_switching_hazard_2state():
    """(6) & 演習B3: 2状態・拡散なしの切り替わるハザード S(t) = pi0^T e^{(Q-K)t} 1。"""
    # 対称な例: q01 = q10 = q, k0 = 0, k1 = kappa
    # 固有値解析: M = Q - K = [[-q, q], [q, -(q+kappa)]]
    q, kap, t = sp.symbols("q kappa t", positive=True)
    M = sp.Matrix([[-q, q], [q, -(q + kap)]])
    # 行列指数で解く
    u = sp.simplify((t * M).exp() * sp.Matrix([1, 1]))
    # ODE の確認
    du = sp.simplify(u.applyfunc(lambda f: sp.diff(f, t)) - M * u)
    assert du == sp.Matrix([0, 0]), f"ODE mismatch: {du}"
    assert u.subs(t, 0) == sp.Matrix([1, 1])

    # 数値テスト: q=1, kappa=2, pi0=(1/2, 1/2)
    # 固有値: lambda^2 + 4 lambda + 2 = 0 => -2 ± sqrt(2)
    Mn = np.array([[-1.0, 1.0], [1.0, -3.0]])
    ev = np.sort(np.linalg.eigvals(Mn).real)
    assert abs(ev[0] - (-2.0 - math.sqrt(2.0))) < 1e-12
    assert abs(ev[1] - (-2.0 + math.sqrt(2.0))) < 1e-12
    # 速い切替の極限 (q -> inf): 有効消滅率 (k0+k1)/2 = kappa/2 = 1
    for qv in [10.0, 100.0, 1000.0]:
        Mq = np.array([[-qv, qv], [qv, -(qv + 2.0)]])
        s_val = float(np.array([0.5, 0.5]) @ linalg.expm(Mq * 1.0) @ np.array([1.0, 1.0]))
        s_fast = math.exp(-1.0)
        if qv == 1000.0:
            assert abs(s_val - s_fast) < 1e-3
    # 遅い切替の極限 (q -> 0): (1/2)*1 + (1/2)*e^{-2}
    M0 = np.array([[-1e-4, 1e-4], [1e-4, -(1e-4 + 2.0)]])
    s_slow = float(np.array([0.5, 0.5]) @ linalg.expm(M0 * 1.0) @ np.array([1.0, 1.0]))
    assert abs(s_slow - 0.5 * (1.0 + math.exp(-2.0))) < 1e-3
    print(f"=== 切り替わるハザード (q=1, kappa=2): eig={ev}, S_fast(1)={math.exp(-1):.5f}, S_slow(1)={0.5*(1+math.exp(-2)):.5f} ===")

    # 演習B3の公式確認: 任意の q, kappa で u0(t), u1(t) の閉形式
    # M = [[-q, q], [q, -q-kappa]], tr = -(2q+kappa), det = q*kappa
    # r1, r2 = (-(2q+kappa) ± sqrt(4q^2 + kappa^2))/2
    # u0(t) = (r2 e^{r1 t} - r1 e^{r2 t}) / (r2 - r1)   (u0(0)=1, u0'(0)=0!)
    # u1(t) = ((r2+kappa) e^{r1 t} - (r1+kappa) e^{r2 t}) / (r2 - r1) (u1(0)=1, u1'(0)=-kappa!)
    disc = sp.sqrt(4 * q**2 + kap**2)
    r1 = (-(2 * q + kap) + disc) / 2
    r2 = (-(2 * q + kap) - disc) / 2
    u0_f = (r2 * sp.exp(r1 * t) - r1 * sp.exp(r2 * t)) / (r2 - r1)
    u1_f = ((r2 + kap) * sp.exp(r1 * t) - (r1 + kap) * sp.exp(r2 * t)) / (r2 - r1)
    assert sp.simplify(u0_f.subs(t, 0) - 1) == 0
    assert sp.simplify(u1_f.subs(t, 0) - 1) == 0
    assert sp.simplify(sp.diff(u0_f, t) - (-q * u0_f + q * u1_f)) == 0
    assert sp.simplify(sp.diff(u1_f, t) - (q * u0_f - (q + kap) * u1_f)) == 0
    # 数値で expm と一致することを確認
    for qv, kv, tv in [(1.0, 2.0, 0.5), (0.3, 1.5, 2.0), (5.0, 0.8, 1.2)]:
        vec = linalg.expm(np.array([[-qv, qv], [qv, -(qv + kv)]]) * tv) @ np.array([1.0, 1.0])
        u0n = float(u0_f.subs({q: qv, kap: kv, t: tv}))
        u1n = float(u1_f.subs({q: qv, kap: kv, t: tv}))
        assert abs(u0n - vec[0]) < 1e-12 and abs(u1n - vec[1]) < 1e-12
    print("=== 演習B3 閉形式解と行列指数の一致: OK ===")


def check_c2_counterexample_numbers():
    """(c) & 演習C2: 白色ノイズ近似との比、および数値例。"""
    # s=4, delta=1, k_on=0.3, k_off=0.6 (k_sum=0.9)
    # exact switching var = (s/delta)^2 * pi*(1-pi) * delta/(delta+k_sum)
    # white noise switching var = (s/delta)^2 * pi*(1-pi) * delta/k_sum
    # ratio = 1 + delta/k_sum
    for delta, kon, koff in [(1.0, 0.05, 0.1), (1.0, 0.3, 0.6), (1.0, 3.0, 6.0), (2.0, 1.0, 1.0)]:
        ks = kon + koff
        p = kon / ks
        ex_sw = (1.0 / delta)**2 * p * (1 - p) * delta / (delta + ks)
        wn_sw = (1.0 / delta)**2 * p * (1 - p) * delta / ks
        assert abs(wn_sw / ex_sw - (1.0 + delta / ks)) < 1e-12
        # 誤差が 10% 以下になる条件: delta / k_sum <= 0.1 <=> k_sum >= 10 delta
    print("=== 白色ノイズ近似の比 1 + delta/k_sum: OK ===")


def check_added_ch04():
    """演習C2の(3,6)、負の対照、C3(2)の確率、反例の速い切替、D1の自己共分散の表示。"""
    p = 1.0 / 3.0
    ex_sw = 16.0 * p * (1 - p) / (1.0 * 10.0)
    wn_sw = 16.0 * p * (1 - p) / 9.0
    assert abs(ex_sw - 16.0 / 45.0) < 1e-12 and abs(wn_sw - 32.0 / 81.0) < 1e-12
    assert abs(wn_sw / ex_sw - 10.0 / 9.0) < 1e-12

    # 負の対照: 本文の表の推定値・SE に、基準を変えずにホワイトノイズ近似の分散を当てる
    rows = [(0.15, 3.21501, 0.00428), (0.9, 1.99651, 0.00329), (9.0, 0.48228, 0.00104)]
    zcrit = 3.3415
    for ks, est, se in rows:
        wn = 0.125 + 16.0 * p * (1 - p) / ks
        z = (est - wn) / se
        assert abs(z) > zcrit and se <= 0.02 * wn
        print(f"  負の対照 k_sum={ks}: WN分散={wn:.5f}, z={z:.1f}（棄却）")

    # C3(2): P_x(N_t>=2) = r + (1-r)log(1-r) <= r^2, r = t/(1-x)
    c = 0.4
    for t in (0.01, 0.1, 0.3):
        val, _ = integrate.quad(lambda u: (t - u) / (c - u) / c, 0.0, t)
        r = t / c
        assert abs(val - (r + (1 - r) * math.log1p(-r))) < 1e-12 and val <= r * r

    # 反例（速い切替）: (e^{h Abar})_{11} と、k が大きいときの E log (Phi_h)_{11} > 0
    K, h = 4.0, 1.0
    abar = np.array([[-1.0, K / 2], [K / 2, -1.0]])
    lim = math.exp(-h) * math.cosh(K * h / 2)
    assert abs(linalg.expm(h * abar)[0, 0] - lim) < 1e-12 and lim > 1
    rng = np.random.default_rng(1)
    for i0 in (0, 1):
        vals = []
        for _ in range(400):
            state, s, M = i0, 0.0, np.eye(2)
            while s < h:
                tau = min(rng.exponential(1.0 / 200.0), h - s)
                N = np.array([[0.0, K], [0.0, 0.0]]) if state == 0 else np.array([[0.0, 0.0], [K, 0.0]])
                M = math.exp(-tau) * (np.eye(2) + tau * N) @ M
                s += tau
                state = 1 - state
            assert M[0, 0] >= math.exp(-h) * (1 - 1e-9)
            vals.append(math.log(M[0, 0]))
        assert np.mean(vals) > 0.2
        print(f"  k=200, 初期状態{i0}: E log Phi_11 ~ {np.mean(vals):.3f}（極限 {math.log(lim):.3f}）")

    # D1: 自己共分散の導出の式と本文の式の一致
    d, ks, hh, s, pi = sp.symbols("delta k h s pi", positive=True)
    V = s**2 * pi * (1 - pi) / (d * (d + ks))
    derived = V * (d * sp.exp(-ks * hh) - ks * sp.exp(-d * hh)) / (d - ks)
    stated = s**2 * pi * (1 - pi) / (d**2 - ks**2) * (sp.exp(-ks * hh) - ks / d * sp.exp(-d * hh))
    assert sp.simplify(derived - stated) == 0
    u = sp.symbols("u", positive=True)
    integ = sp.exp(-d * hh) * V + d * V * sp.exp(-d * hh) * (sp.exp((d - ks) * hh) - 1) / (d - ks)
    assert sp.simplify(integ - derived) == 0
    print("=== 追加の確認（C2, 負の対照, C3(2), 反例, D1）: OK ===")


def check_c3_generator_counterexample():
    """演習C3: f_i(x)=|x| で x=0 のとき生成作用素の極限が片側微分になることを確認。"""
    # F_0(x) = 1, F_1(x) = -1, q_01 = q_10 = 1, f_0(x)=f_1(x)=|x|, x=0
    # 最初の切り替えが t より後の確率 e^{-t}, X_t = t (i=0) または -t (i=1) => |X_t| = t
    # 1回以上切り替わると |X_t| <= t, 実際に 1回切り替え (時刻 s) で X_t = s - (t-s) = 2s - t => E[|2U-t|] = t/2
    # よって (E_{(0,0)}|X_t| - 0)/t -> 1 (左右の微分が存在しないのに右極限は +1!)
    q = 1.0
    for t in [1e-2, 1e-4, 1e-6]:
        # E[|X_t|] = e^{-qt} * t + q e^{-qt} * int_0^t |2s - t| ds + O(t^3)
        int_val = 0.5 * t**2
        val = (math.exp(-q * t) * t + q * math.exp(-q * t) * int_val) / t
        assert abs(val - 1.0) < 2.0 * q * t
    print("=== 演習C3 非C^1関数 f(x)=|x| の x=0 での差分商極限: OK ===")


def check_d1_autocovariance():
    """演習D1: 2状態切替OU過程の定常自己共分散の公式を二重積分で独立確認。"""
    s, delta, sigma, kon, koff, h = 4.0, 1.3, 0.5, 0.3, 0.6, 0.8
    ks = kon + koff
    p = kon / ks
    # 数値二重積分 (t=0 と h)
    def integrand(v, u):
        return math.exp(delta * u + delta * (v - h) - ks * abs(v - u))
    val, _ = integrate.dblquad(integrand, -20.0, 0.0, lambda u: -20.0, lambda u: h, epsabs=1e-7, epsrel=1e-7)
    cov_num = (sigma**2 / (2.0 * delta)) * math.exp(-delta * h) + s**2 * p * (1.0 - p) * val
    cov_formula = (sigma**2 / (2.0 * delta)) * math.exp(-delta * h) + (
        s**2 * p * (1.0 - p) / (delta**2 - ks**2)
    ) * (math.exp(-ks * h) - (ks / delta) * math.exp(-delta * h))
    assert abs(cov_num - cov_formula) < 1e-5, f"D1 cov mismatch: {cov_num} vs {cov_formula}"
    # 演習A3 検算: Q=[[-1,1],[2,-2]], a1=-1, s1=0, a2=1, s2=1 => lambda_as = -1/2
    assert abs((2.0 / 3.0) * (-1.0) + (1.0 / 3.0) * (1.0 - 0.5) - (-0.5)) < 1e-12
    print(f"=== 演習D1 自己共分散 & A3 検算: OK (cov={cov_formula:.6f}) ===")


def check_reidai_ch04():
    """例題4.1 (1回切替の密度) と 例題4.2 (対称率の過渡平均) の検算。"""
    # 例題: p1^(1)(t,x) を積分して P(N_t=1) に一致
    s, delta, kon, koff, t = 4.0, 1.3, 0.35, 0.75, 1.2
    xmax = (s / delta) * (1.0 - math.exp(-delta * t))
    val, _ = integrate.quad(
        lambda x: (kon / (s - delta * x)) * math.exp(-kon * t) * (1.0 - delta * x / s)**((koff - kon) / delta),
        0.0, xmax, epsabs=1e-10, epsrel=1e-10
    )
    prob1 = (kon / (koff - kon)) * (math.exp(-kon * t) - math.exp(-koff * t))
    assert abs(val - prob1) < 1e-9, f"1-jump density integral mismatch: {val} vs {prob1}"
    # 対称率の極限 k_on = k_off = k
    k = 0.6
    val_sym, _ = integrate.quad(
        lambda x: (k / (s - delta * x)) * math.exp(-k * t),
        0.0, xmax, epsabs=1e-10, epsrel=1e-10
    )
    assert abs(val_sym - k * t * math.exp(-k * t)) < 1e-9

    # 例題: 過渡平均 E[X_t] が ODE を満たすこと
    tt = sp.symbols("t", nonnegative=True)
    ss, dd, kk = sp.symbols("s delta k", positive=True)
    ex_t = ss / (2 * dd) * (1 - sp.exp(-dd * tt)) - ss / (2 * (dd - 2 * kk)) * (sp.exp(-2 * kk * tt) - sp.exp(-dd * tt))
    assert sp.simplify(ex_t.subs(tt, 0)) == 0
    m1_t = ss / 2 * (1 - sp.exp(-2 * kk * tt))
    assert sp.simplify(sp.diff(ex_t, tt) + dd * ex_t - m1_t) == 0
    print("=== 例題4.1 & 4.2 検算: OK ===")


if __name__ == "__main__":
    check_telegraph_moments()
    check_beta_stationary()
    check_linear_stability()
    check_planar_matrix_counterexample()
    check_switching_hazard_2state()
    check_c2_counterexample_numbers()
    check_c3_generator_counterexample()
    check_added_ch04()
    check_d1_autocovariance()
    check_reidai_ch04()
    print("ALL CHECKS PASSED")
