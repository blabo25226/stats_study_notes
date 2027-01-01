"""第18章の本文・反例・演習解答の検算スクリプト。
不一致なら AssertionError で非0終了する。
"""
import math
import numpy as np
from scipy import integrate


def check_hille_counterexample():
    """f(t)(x) = t sin(x/t^2) の積分 F(x) = ∫_0^1 t sin(x/t^2) dt = (x/2) ∫_x^∞ sin(u)/u^2 du"""
    for x in [0.5, 0.1, 0.02, 0.005]:
        # 方法1: t で直接積分（高振動に備え変数変換ではなく分割求積）
        val1, _ = integrate.quad(lambda t: t * math.sin(x / (t * t)), 0.0, 1.0, limit=500, epsabs=1e-10)
        # 方法2: u = x/t^2 の変換で得られた式
        # ∫_x^∞ sin(u)/u^2 du を [x, 1] + Σ 振動区間 or sine integral
        val2_part1, _ = integrate.quad(lambda u: math.sin(u) / (u * u), x, 20.0, limit=500, epsabs=1e-10)
        val2_tail, _ = integrate.quad(lambda u: 1.0 / (u * u), 20.0, 2000.0, weight="sin", wvar=1.0, limit=500, epsabs=1e-10)
        val2 = 0.5 * x * (val2_part1 + val2_tail)
        assert abs(val1 - val2) < 1e-4, f"Hille cex mismatch at x={x}: {val1} vs {val2}"
        # 下界: (x/2) * (sin(1)*log(1/x) - 1) <= F(x)
        lb = 0.5 * x * (math.sin(1.0) * math.log(1.0 / x) - 1.0)
        assert val1 >= lb - 1e-9, f"Hille cex lower bound failed at x={x}: {val1} < {lb}"
    # F(x)/x が x -> 0+ で大きくなることを確認
    ratios = []
    for x in [0.1, 0.01, 0.001]:
        val, _ = integrate.quad(lambda u: math.sin(u) / (u * u), x, 10.0, limit=500)
        ratios.append(0.5 * val)
    assert ratios[2] > ratios[1] > ratios[0]
    print("OK: Hille counterexample F(x)/x grows like (1/2)log(1/x)")


def check_step_and_diff_quotient():
    """導入と反例(c) の厳密式を数値積分で確かめる。"""
    # L^p での f(t) - f(s) = 1_{(s,t]}
    for s, t in [(0.1, 0.3), (0.25, 0.75)]:
        for p in [1, 2, 3]:
            val, _ = integrate.quad(lambda x: 1.0 if s < x <= t else 0.0, 0.0, 1.0, points=[s, t])
            assert abs(val ** (1.0 / p) - (t - s) ** (1.0 / p)) < 1e-12
    # 差分商の差 ||D_h(t) - D_{h/2}(t)||_{L^p}
    for t, h in [(0.2, 0.1), (0.3, 0.4), (0.0, 0.05)]:
        g = lambda x: (1.0 / h if t < x <= t + h else 0.0) - (2.0 / h if t < x <= t + h / 2 else 0.0)
        l1, _ = integrate.quad(lambda x: abs(g(x)), 0.0, 1.0, points=[t, t + h / 2, t + h])
        l2_sq, _ = integrate.quad(lambda x: g(x) ** 2, 0.0, 1.0, points=[t, t + h / 2, t + h])
        assert abs(l1 - 1.0) < 1e-12, f"L1 gap {l1}"
        assert abs(math.sqrt(l2_sq) - 1.0 / math.sqrt(h)) < 1e-10, f"L2 gap {math.sqrt(l2_sq)}"
    print("OK: Step function norms and difference quotient gaps")


def check_ex_A1():
    """A1: X=l^2, f(t)=(t^k/k)_{k>=1}, I = ∫_0^1 f(t) dt = (1/(k(k+1)))_{k>=1}"""
    K = 50000
    k = np.arange(1, K + 1, dtype=float)
    I_vec = 1.0 / (k * (k + 1.0))
    # ||I||^2 = Σ 1/(k(k+1))^2 = π^2/3 - 3
    num_sq = float(np.sum(I_vec ** 2))
    # 剰余の上界: Σ_{k>K} 1/k^4 < 1/(3K^3)
    exact_sq = math.pi ** 2 / 3.0 - 3.0
    assert abs(num_sq - exact_sq) < 1e-12, f"A1 norm^2 mismatch: {num_sq} vs {exact_sq}"
    # 別の方法: 部分分数展開 1/(k(k+1))^2 = 1/k^2 + 1/(k+1)^2 - 2/(k(k+1))
    alt_sq = (math.pi ** 2 / 6.0) + (math.pi ** 2 / 6.0 - 1.0) - 2.0 * 1.0
    assert abs(alt_sq - exact_sq) < 1e-12
    # ∫_0^1 ||f(t)||_{l^2} dt の計算（有限性の確認: <= ∫_0^1 (t/√(1-t^2))... いや t*√(π^2/6)）
    val, _ = integrate.quad(lambda t: math.sqrt(sum((t ** (2 * j)) / (j * j) for j in range(1, 200))), 0.0, 1.0)
    assert math.sqrt(exact_sq) <= val <= math.pi / math.sqrt(6.0) / 2.0 + 1e-10
    print(f"OK: A1 ||I||^2 = {exact_sq:.8f}, ∫||f|| = {val:.6f}")


def check_ex_A2():
    """A2: X=C([0,1]), f(t)(x)=t cos(πx)"""
    # ∫_0^1 f(t) dt = (1/2) cos(πx), ||∫f||_∞ = 1/2 = ∫ ||f(t)||_∞ dt
    int_norm = integrate.quad(lambda t: t, 0.0, 1.0)[0]
    norm_int = max(abs(0.5 * math.cos(math.pi * x)) for x in np.linspace(0, 1, 1001))
    assert abs(int_norm - 0.5) < 1e-12
    assert abs(norm_int - 0.5) < 1e-12
    phi_int = integrate.quad(lambda x: 0.5 * math.cos(math.pi * x), 0.0, 1.0)[0]
    int_phi = integrate.quad(lambda t: integrate.quad(lambda x: t * math.cos(math.pi * x), 0.0, 1.0)[0], 0.0, 1.0)[0]
    assert abs(phi_int) < 1e-12 and abs(int_phi) < 1e-12
    print("OK: A2 norms and functional exchange")


def check_ex_A3():
    """A3: u(t) = min(t, 1/2) e_1 の W^{1,2} ノルムと、v の微分ノルム発散"""
    u_l2_sq, _ = integrate.quad(lambda t: min(t, 0.5) ** 2, 0.0, 1.0, points=[0.5])
    du_l2_sq, _ = integrate.quad(lambda t: 1.0 if t < 0.5 else 0.0, 0.0, 1.0, points=[0.5])
    assert abs(u_l2_sq - (1.0 / 24.0 + 1.0 / 8.0)) < 1e-12  # 1/6
    assert abs(du_l2_sq - 0.5) < 1e-12
    # v(t) = (sin(kt)/k) の ||v(t)||^2 <= π^2/6 だが、∫_0^1 cos^2(kt) dt -> 1/2 なので和は発散
    for k in [10, 50, 200]:
        c_int, _ = integrate.quad(lambda t: math.cos(k * t) ** 2, 0.0, 1.0)
        assert abs(c_int - (0.5 + math.sin(2 * k) / (4 * k))) < 1e-10
    print("OK: A3 ||u||^2=1/6, ||u'||^2=1/2, v' diverges")


def check_ex_B1():
    """B1: X=L^2(0,1), f(t)=1_{[0,t]}, ∫_0^1 f(t) dt = 1-x"""
    for x in [0.0, 0.25, 0.5, 0.9]:
        val, _ = integrate.quad(lambda t: 1.0 if x <= t else 0.0, 0.0, 1.0, points=[x])
        assert abs(val - (1.0 - x)) < 1e-12
    norm_sq, _ = integrate.quad(lambda x: (1.0 - x) ** 2, 0.0, 1.0)
    assert abs(norm_sq - 1.0 / 3.0) < 1e-12
    # ∫_0^1 ||f(t)||_2 dt = ∫_0^1 sqrt(t) dt = 2/3
    int_norm, _ = integrate.quad(lambda t: math.sqrt(t), 0.0, 1.0)
    assert abs(int_norm - 2.0 / 3.0) < 1e-12
    assert math.sqrt(norm_sq) < int_norm
    print("OK: B1 ∫f = 1-x, ||∫f|| = 1/√3 < 2/3 = ∫||f||")


def check_ex_B2():
    """B2: Hille の定理の計算例"""
    # (1) f(t)(x) = t sin x on (0,1)
    assert abs(integrate.quad(lambda t: t, 0.0, 1.0)[0] - 0.5) < 1e-12
    # (2) f(t)(x) = t^{-1/2} e^{-t} e^{-x} on (0, ∞)
    I_t, _ = integrate.quad(lambda t: t ** (-0.5) * math.exp(-t), 0.0, np.inf)
    assert abs(I_t - math.sqrt(math.pi)) < 1e-10
    norm_ex = math.sqrt((1.0 - math.exp(-2.0)) / 2.0)
    norm_f = I_t * norm_ex
    # A(e^{-x}) = -e^{-x} なので ||Af|| = ||f||
    assert abs(norm_f - math.sqrt(math.pi * (1.0 - math.exp(-2.0)) / 2.0)) < 1e-10
    print("OK: B2 Hille examples verified")


def check_ex_B3():
    """B3: u(t) = t^2 e_1 (p=3, T=2) でポアンカレ型評価の検算"""
    T, p = 2.0, 3.0
    u_inf = T ** 2
    du_lp = integrate.quad(lambda t: (2 * t) ** p, 0.0, T)[0] ** (1.0 / p)
    u_lp = integrate.quad(lambda t: (t ** 2) ** p, 0.0, T)[0] ** (1.0 / p)
    assert u_inf <= (T ** (1.0 - 1.0 / p)) * du_lp + 1e-12
    assert u_lp <= T * du_lp + 1e-12
    print("OK: B3 Bochner Poincare inequality verified")


def check_ex_B4():
    """B4: H=l^2, Ω={1,2,3,4}, G=σ({1,2},{3,4}), ξ(ω)=(ω/k)e_k"""
    # E[ω^2] = (1+4+9+16)/4 = 30/4 = 15/2
    # E[ω | G] = 1.5 on {1,2}, 3.5 on {3,4}
    # E[E[ω|G]^2] = (2 * 2.25 + 2 * 12.25)/4 = 29/4
    # E[(ω - E[ω|G])^2] = 0.25
    S = math.pi ** 2 / 6.0
    e_xi_sq = (15.0 / 2.0) * S
    e_ce_sq = (29.0 / 4.0) * S
    e_err_sq = (1.0 / 4.0) * S
    assert abs(e_xi_sq - (e_ce_sq + e_err_sq)) < 1e-12
    # 直接計算（ω=1,2,3,4 の有限和）
    omega = np.array([1.0, 2.0, 3.0, 4.0])
    cond = np.array([1.5, 1.5, 3.5, 3.5])
    assert abs(np.mean(omega ** 2) - 7.5) < 1e-12
    assert abs(np.mean(cond ** 2) - 7.25) < 1e-12
    assert abs(np.mean((omega - cond) ** 2) - 0.25) < 1e-12
    print("OK: B4 Pythagoras identity verified")


def check_ex_C2():
    """C2: ラデマッハー関数 r_n(t) = sgn(sin(2^n π t))"""
    # 異なる2進非有理点（例: 1/3 と 1/5）での距離が 2 であることを確かめる
    def r(n, t):
        s = math.sin((2 ** n) * math.pi * t)
        return 1.0 if s >= 0 else -1.0

    # 1/3 = 0.010101..._2, 1/5 = 0.00110011..._2 -> n=2 で既に違う
    diffs = [abs(r(n, 1.0 / 3.0) - r(n, 1.0 / 5.0)) for n in range(1, 20)]
    assert max(diffs) == 2.0
    # 直交性 / 積分チェック: ∫_0^1 r_n(t) dt = 0
    for n in [1, 2, 3, 4]:
        pts = [k / (2 ** n) for k in range(1, 2 ** n)]
        val, _ = integrate.quad(lambda t: r(n, t), 0.0, 1.0, points=pts)
        assert abs(val) < 1e-12
    print("OK: C2 Rademacher functions verified")


def check_c00_counterexample():
    """c_00 の反例: ∫ 2^{-k} φ_k = 2^{-2k-1}、切り下げ近似の誤差は各点で 2^{-n} 以下"""
    def phi(k, t):
        lo, hi = 2.0 ** (-k), 2.0 ** (-k + 1)
        if not lo < t < hi:
            return 0.0
        return 1.0 - abs(2.0 * t - lo - hi) / (hi - lo)

    for k in range(1, 8):
        lo, hi = 2.0 ** (-k), 2.0 ** (-k + 1)
        val, _ = integrate.quad(lambda t: 2.0 ** (-k) * phi(k, t), lo, hi,
                                points=[(lo + hi) / 2], epsabs=1e-14)
        assert abs(val - 2.0 ** (-2 * k - 1)) < 1e-12, f"c00 coefficient k={k}: {val}"
    ts = (np.arange(4000) + 0.5) / 4000
    for n in [2, 4, 6]:
        worst = 0.0
        for t in ts:
            sq = 0.0
            for k in range(1, 40):
                y = phi(k, t)
                q = math.floor(y * 2 ** n) / 2 ** n if k <= n else 0.0
                sq += (2.0 ** (-k) * (y - q)) ** 2
            worst = max(worst, math.sqrt(sq))
        assert worst <= 2.0 ** (-n), f"c00 approximation error n={n}: {worst}"
    print("OK: c00 counterexample coefficients and uniform error")


def main():
    check_c00_counterexample()
    check_hille_counterexample()
    check_step_and_diff_quotient()
    check_ex_A1()
    check_ex_A2()
    check_ex_A3()
    check_ex_B1()
    check_ex_B2()
    check_ex_B3()
    check_ex_B4()
    check_ex_C2()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
