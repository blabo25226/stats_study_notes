"""PR8 第1章 検算スクリプト（sympy / numpy）

確かめる項目:
1. 補題 1.5（立方体 (0, a)^d の固有値数え上げ N(lambda) の上下評価）を小さい a, lambda, d で格子点から直接検証
2. 定理 1.7（c k^{2/d} <= lambda_k <= C k^{2/d} の明示的定数）と直方体の固有値の並び
3. 例 1.11（(0, pi) での定数関数 1 の正弦係数と H^s ノルム）
4. 定理 1.12（平滑化定数 C_alpha = (alpha/e)^alpha の最適性）
5. 定理 1.13（1D ヒルベルト・シュミットノルム sum exp(-2 k^2 t) の積分による上下評価）
6. 反例 1.14（単位正方形 (0,1)^2 に斜めに置いた長方形 L=1.2, w=0.2 の4頂点座標・収容条件・固有値）
7. 例題・演習 A1〜A3, B1〜B4, C1〜C2 の数値・恒等式
"""

import math
import sympy as sp
import numpy as np


def unit_ball_volume(d: int) -> float:
    return math.pi ** (d / 2.0) / math.gamma(d / 2.0 + 1.0)


def count_lattice_positive(d: int, R: float) -> int:
    """#{n in N^d : |n|^2 <= R^2} を直接数える。"""
    rmax = int(math.floor(R))
    if rmax < 1:
        return 0
    if d == 1:
        return rmax
    if d == 2:
        cnt = 0
        for m in range(1, rmax + 1):
            rem = R * R - m * m
            if rem >= 1:
                cnt += int(math.floor(math.sqrt(rem) + 1e-12))
        return cnt
    if d == 3:
        cnt = 0
        for l in range(1, rmax + 1):
            for m in range(1, rmax + 1):
                rem = R * R - l * l - m * m
                if rem >= 1:
                    cnt += int(math.floor(math.sqrt(rem) + 1e-12))
        return cnt
    raise ValueError(d)


def check_counting_bounds():
    # 補題 1.5: (omega_d / 2^d) * (R - sqrt(d))^d <= N(R) <= (omega_d / 2^d) * R^d
    cases = [
        (1, 0.7, 50.0),
        (1, 1.0, 100.0),
        (2, 1.0, 30.0),
        (2, math.pi, 100.0),
        (2, 2.0, 20.0),
        (3, 1.0, 20.0),
        (3, math.pi, 50.0),
    ]
    for d, a, lam in cases:
        R = a * math.sqrt(lam) / math.pi
        N_exact = count_lattice_positive(d, R)
        omega = unit_ball_volume(d)
        upper = omega * (R ** d) / (2 ** d)
        assert N_exact <= upper + 1e-12, f"upper failed: d={d}, a={a}, lam={lam}: {N_exact} > {upper}"
        if R > math.sqrt(d):
            lower = omega * ((R - math.sqrt(d)) ** d) / (2 ** d)
            assert lower - 1e-12 <= N_exact, f"lower failed: d={d}, a={a}, lam={lam}: {lower} > {N_exact}"
    # 境界例: R = sqrt(2) のとき 2D で N = 1 ((1,1) のみ)、upper = pi/2 = 1.5708
    assert count_lattice_positive(2, math.sqrt(2.0)) == 1
    assert 1 <= math.pi * 2 / 4
    print("OK 1. counting bounds (Lemma 1.5)")


def check_weyl_sandwich_constants():
    # 定理 1.7 の明示的定数:
    # (0, a)^d において
    #   N(lambda) <= A R^d (A = omega_d / 2^d) => k <= A (a sqrt(lambda_k) / pi)^d
    #   => lambda_k >= (pi^2 / a^2) (k / A)^{2/d}
    # 下界の逆: N(lambda) >= A (R - sqrt(d))^d (R > sqrt(d)).
    #   k >= A (R - sqrt(d))^d を満たす最小の R をとれば、k >= N(lambda) ではなく
    #   lambda = lambda_k のとき N(lambda_k) >= k かつ任意の epsilon > 0 で N(lambda_k - epsilon) < k。
    #   したがって A (a sqrt(lambda_k - epsilon)/pi - sqrt(d))^d <= N(lambda_k - epsilon) < k
    #   => a sqrt(lambda_k) / pi <= (k/A)^{1/d} + sqrt(d)
    #   => lambda_k <= (pi^2 / a^2) ((k/A)^{1/d} + sqrt(d))^2
    for d in (1, 2, 3):
        a = 1.0
        A = unit_ball_volume(d) / (2 ** d)
        # 直接固有値を生成して上位 200 個で不等式を確かめる
        Rmax = int(math.ceil((250 / A) ** (1.0 / d) + math.sqrt(d) + 2))
        if d == 1:
            eigs = [(math.pi * n / a) ** 2 for n in range(1, Rmax + 1)]
        elif d == 2:
            eigs = [math.pi ** 2 * (m * m + n * n) / (a * a)
                    for m in range(1, Rmax + 1) for n in range(1, Rmax + 1)]
        else:
            eigs = [math.pi ** 2 * (l * l + m * m + n * n) / (a * a)
                    for l in range(1, Rmax + 1) for m in range(1, Rmax + 1) for n in range(1, Rmax + 1)
                    if l * l + m * m + n * n <= Rmax * Rmax]
        eigs.sort()
        for k in range(1, min(201, len(eigs) + 1)):
            lk = eigs[k - 1]
            lb = (math.pi ** 2 / a ** 2) * (k / A) ** (2.0 / d)
            ub = (math.pi ** 2 / a ** 2) * ((k / A) ** (1.0 / d) + math.sqrt(d)) ** 2
            tol = 1e-12 * max(1.0, lk)
            assert lb - tol <= lk <= ub + tol, f"d={d}, k={k}: {lb} <= {lk} <= {ub}"
    print("OK 2. explicit eigenvalue bounds (Theorem 1.6)")


def check_constant_function_Hs():
    x = sp.Symbol("x", real=True)
    k = sp.Symbol("k", integer=True, positive=True)
    ek = sp.sqrt(2 / sp.pi) * sp.sin(k * x)
    ip_1 = sp.simplify(sp.integrate(1 * ek, (x, 0, sp.pi)))
    # 奇数で 2*sqrt(2)/(k*sqrt(pi)), 偶数で 0
    for kv in range(1, 10):
        val = sp.simplify(ip_1.subs(k, kv))
        expected = 2 * sp.sqrt(2) / (kv * sp.sqrt(sp.pi)) if kv % 2 == 1 else 0
        assert sp.simplify(val - expected) == 0, f"k={kv}: {val} != {expected}"
    # 演習 A2: f(x) = x*(pi - x) の係数
    f = x * (sp.pi - x)
    ip_f = sp.simplify(sp.integrate(f * ek, (x, 0, sp.pi)))
    for kv in range(1, 10):
        val = sp.simplify(ip_f.subs(k, kv))
        expected = 4 * sp.sqrt(2) / (kv ** 3 * sp.sqrt(sp.pi)) if kv % 2 == 1 else 0
        assert sp.simplify(val - expected) == 0, f"f, k={kv}: {val} != {expected}"
    # パーセバル等式の数値確認: sum <f, e_k>^2 = int_0^pi f(x)^2 dx = pi^5 / 30
    lhs = float(sp.integrate(f ** 2, (x, 0, sp.pi)))
    assert abs(lhs - math.pi ** 5 / 30.0) < 1e-12
    rhs = sum((4 * math.sqrt(2) / (kv ** 3 * math.sqrt(math.pi))) ** 2 for kv in range(1, 200, 2))
    assert abs(lhs - rhs) < 1e-8
    # 収束境界の確認: f の H^s は sum k^{2s - 6} -> s < 5/2
    assert abs(sum(1.0 / kv ** 6 for kv in range(1, 1000, 2)) - math.pi ** 6 / 960.0) < 1e-10
    print("OK 3. constant function & x(pi-x) Fourier sine coefficients (Example 1.10, Ex A2)")


def check_smoothing_constant():
    x = sp.Symbol("x", positive=True)
    for alpha in (sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2), sp.Integer(2)):
        g = x ** alpha * sp.exp(-x)
        dg = sp.simplify(sp.diff(g, x))
        crit = sp.solve(dg, x)
        assert crit == [alpha], f"crit={crit} for alpha={alpha}"
        max_val = sp.simplify(g.subs(x, alpha))
        expected = (alpha / sp.E) ** alpha
        assert sp.simplify(max_val - expected) == 0
        # 2階微分の符号 < 0
        d2 = sp.simplify(sp.diff(g, x, 2).subs(x, alpha))
        assert d2.evalf() < 0
    # 数値確認: alpha = 1/2 -> C_{1/2} = 1/sqrt(2e)
    c_half = float(sp.sqrt(1 / (2 * sp.E)))
    assert abs(c_half - 1.0 / math.sqrt(2.0 * math.e)) < 1e-15
    # 演習 A3: e^{t Delta} の 1 次モードでの最適性 t = 1/(2 k^2)
    for k in (1, 2, 3):
        t_opt = 1.0 / (2.0 * k * k)
        ratio = k * math.exp(-k * k * t_opt) * math.sqrt(t_opt)
        assert abs(ratio - c_half) < 1e-15
    print("OK 4. smoothing constant C_alpha (Theorem 1.11, Ex A3)")


def check_hs_norm_1d():
    # 定理 1.13 (1D): int_1^inf exp(-2 x^2 t) dx <= sum_{k=1}^inf exp(-2 k^2 t) <= int_0^inf exp(-2 x^2 t) dx
    # int_0^inf exp(-2 x^2 t) dx = sqrt(pi / (8 t))
    # また int_0^1 exp(-2 x^2 t) dx <= 1 なので sum >= sqrt(pi/(8t)) - 1
    for t in (1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 2.0):
        N = max(50, int(math.ceil(8.0 / math.sqrt(t))))
        s = sum(math.exp(-2.0 * k * k * t) for k in range(1, N + 1))
        upper = math.sqrt(math.pi / (8.0 * t))
        lower = max(0.0, upper - 1.0)
        assert lower - 1e-12 <= s <= upper + 1e-12, f"t={t}: {lower} <= {s} <= {upper}"
    # 演習 B3: 誤差は |sqrt(t)*sum - sqrt(pi/8)| <= sqrt(t) (t=1e-5 で sqrt(t)≈0.00316)
    t_small = 1e-5
    N = int(math.ceil(8.0 / math.sqrt(t_small)))
    val = math.sqrt(t_small) * sum(math.exp(-2.0 * k * k * t_small) for k in range(1, N + 1))
    assert abs(val - math.sqrt(math.pi / 8.0)) <= math.sqrt(t_small) + 1e-12
    # d=1 での時間積分 int_0^T ||S(s)||_HS^2 ds = sum (1 - exp(-2 k^2 T)) / (2 k^2)
    # 独立検算: 第 1..50 項の和を s in [0, T] 上の数値積分 (台形則) と比較
    T = 1.0
    s_grid = np.linspace(0.0, T, 20001)
    k50 = np.arange(1, 51, dtype=np.float64)
    integrand = np.exp(-2.0 * (k50[:, None] ** 2) * s_grid[None, :]).sum(axis=0)
    num_int = float(np.trapz(integrand, s_grid))
    exact_sum50 = float(((1.0 - np.exp(-2.0 * k50 ** 2 * T)) / (2.0 * k50 ** 2)).sum())
    assert abs(num_int - exact_sum50) < 1e-4, f"{num_int} vs {exact_sum50}"
    # 全和の上界 pi^2 / 12
    rhs_full = sum((1.0 - math.exp(-2.0 * k * k * T)) / (2.0 * k * k) for k in range(1, 5000))
    assert rhs_full < math.pi ** 2 / 12.0
    # 併せて例題 1.1 (t = 0.05) の値を検証
    val_005 = sum(math.exp(-0.1 * k * k) for k in range(1, 100))
    ub_005 = math.sqrt(math.pi / (8.0 * 0.05))
    assert ub_005 - 1.0 < val_005 < ub_005
    assert abs(val_005 - 2.3025) < 1e-4
    # 上下の評価の中点 sqrt(2.5 pi) - 1/2 との一致（小数第4位まで）と、外向きの丸め
    mid = ub_005 - 0.5
    assert round(val_005, 4) == round(mid, 4) == 2.3025
    assert 1.80 <= ub_005 - 1.0 and ub_005 <= 2.81
    print("OK 5. HS norm bounds and 1D limit (Theorem 1.12, Ex B3)")


def check_identity_not_smoothing():
    # 定理の注意（t = 0 では平滑化しない）の例を (0, pi)^d, d = 1, 2, 3 で確かめる:
    # lambda_{k_j}^{2 alpha} >= j^2 となる狭義増加列をとり c_{k_j} = lambda_{k_j}^{-s/2} / j
    for d in (1, 2, 3):
        r = {1: 6000, 2: 90, 3: 30}[d]
        n = np.arange(1, r + 1, dtype=np.float64) ** 2
        lam = n
        for _ in range(d - 1):
            lam = np.add.outer(lam, n).ravel()
        lam = np.sort(lam[lam <= r * r])  # 下から漏れなく並ぶ
        for alpha in (0.5, 1.0):
            for s in (-1.0, 0.0, 2.0):
                k, j, lo, hi = 0, 0, 0.0, 0.0
                while True:
                    j += 1
                    while k < len(lam) and lam[k] ** (2 * alpha) < j * j:
                        k += 1
                    if k >= len(lam):
                        break
                    c2 = lam[k] ** (-s) / j ** 2
                    lo += lam[k] ** s * c2
                    hi += lam[k] ** (s + 2 * alpha) * c2
                    k += 1
                J = j - 1
                assert J >= 20, (d, alpha, J)
                assert lo < math.pi ** 2 / 6 + 1e-9, (d, alpha, s, lo)
                assert hi >= J - 1e-9, (d, alpha, s, hi, J)
    print("OK 8. non-smoothing example at t=0 (d=1,2,3)")


def check_neumann_exercise_b1():
    # 演習 B1: L = 1.25, w = 0.1
    L, w = 1.25, 0.1
    assert abs((math.sqrt(2.0) - L) - 0.1642) < 1e-4
    assert w < math.sqrt(2.0) - L
    h = (L + w) / (2.0 * math.sqrt(2.0))
    assert 0.0 < 0.5 - h and 0.5 + h < 1.0
    mu1 = min((math.pi / L) ** 2, (math.pi / w) ** 2)
    assert abs(mu1 - 16.0 * math.pi ** 2 / 25.0) < 1e-12
    assert mu1 < math.pi ** 2
    print("OK 9. exercise B1 (L=1.25, w=0.1)")


def check_neumann_counterexample():
    # 反例 1.13 & 演習 B1: (0,1)^2 の中に中心 (1/2, 1/2)、長さ L=1.2、幅 w の長方形を対角線方向に置く
    L = 1.2
    w_max = math.sqrt(2.0) - L
    assert abs(w_max - (math.sqrt(2.0) - 1.2)) < 1e-15
    assert 0.214 < w_max < 0.215

    # w = 0.2 を選ぶ
    w = 0.2
    cx, cy = 0.5, 0.5
    u1 = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    u2 = (-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    corners = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            px = cx + s1 * (L / 2.0) * u1[0] + s2 * (w / 2.0) * u2[0]
            py = cy + s1 * (L / 2.0) * u1[1] + s2 * (w / 2.0) * u2[1]
            corners.append((px, py))
            assert 0.0 < px < 1.0 and 0.0 < py < 1.0, f"corner outside: {(px, py)}"
    # 対角の距離が L と w に一致
    # (-1,-1) と (1,-1) の差が L*u1
    dL = math.hypot(corners[2][0] - corners[0][0], corners[2][1] - corners[0][1])
    dw = math.hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
    assert abs(dL - L) < 1e-15 and abs(dw - w) < 1e-15
    # 最小の正のノイマン固有値
    mu1_sq = math.pi ** 2
    mu1_rect = min((math.pi / L) ** 2, (math.pi / w) ** 2)
    assert abs(mu1_rect - math.pi ** 2 / 1.44) < 1e-14
    assert mu1_rect < mu1_sq
    print(f"OK 6. Neumann counterexample (w_max={w_max:.6f}, w={w}, corners in (0,1)^2, mu1_R={mu1_rect:.4f} < pi^2={mu1_sq:.4f})")


def check_exercises():
    # 演習 A1: (0, pi) x (0, 2pi) のディリクレ固有値 n_1^2 + n_2^2 / 4
    eigs_a1 = sorted([(n1 * n1 + n2 * n2 / 4.0, n1, n2) for n1 in range(1, 6) for n2 in range(1, 10)])
    top5 = [sp.Rational(int(4 * v), 4) for v, _, _ in eigs_a1[:5]]
    assert top5 == [sp.Rational(5, 4), sp.Integer(2), sp.Rational(13, 4), sp.Rational(17, 4), sp.Integer(5)], top5
    # (0,pi)^2 subset (0,pi) x (0,2pi) => lambda_1(rect) = 5/4 < 2 = lambda_1(square)
    assert eigs_a1[0][0] == 1.25 < 2.0

    # 演習 B2: 正方形 (0, pi)^2 で sum (m^2 + n^2)^{-s} の評価
    # m^2 + n^2 >= (m+n)^2/2, および m^2 + n^2 <= 2 max(m,n)^2 による直接評価
    # 数値チェック: s=1.01 で有限 (1〜100 の和と 100 以降の積分比較), s=1 で発散傾向
    m = np.arange(1, 501, dtype=np.float64)
    lam2 = m[:, None] ** 2 + m[None, :] ** 2
    s_15 = float((lam2 ** (-1.5)).sum())
    # 上界: sum (m+n)^(-2s) * 2^s = 2^s sum_{r>=2} (r-1) r^{-2s} <= 2^s sum_{r>=2} r^{1-2s}
    ub_15 = (2.0 ** 1.5) * sum(r ** (1 - 3.0) for r in range(2, 5000))
    assert s_15 < ub_15

    # 演習 B4: 2次元単位円板 B_1: (-1/sqrt(2), 1/sqrt(2))^2 subset B_1 subset (-1, 1)^2
    # 内接正方形の辺長 sqrt(2): lambda_1 = pi^2 * (1/2 + 1/2) = pi^2
    # 外接正方形の辺長 2: lambda_1 = pi^2 * (1/4 + 1/4) = pi^2 / 2
    lam1_outer = math.pi ** 2 / 2.0
    lam1_inner = math.pi ** 2
    # 既知のベッセル零点 j_{0,1}^2 = 2.4048255577^2 = 5.78318596... が間に入っているか確認
    j01_sq = 2.404825557695773 ** 2
    assert lam1_outer < j01_sq < lam1_inner, f"{lam1_outer} < {j01_sq} < {lam1_inner}"

    # 演習 C1: x_0 = pi/2 での sin^2(k*pi/2), および一般の x_0 in (0, pi) での部分和の有界性
    for x0 in (0.3, math.pi / 3, math.pi / 2, 2.5):
        s_cos = 0.0
        max_abs = 0.0
        bound = 1.0 / abs(math.sin(x0))
        for k in range(1, 500):
            s_cos += math.cos(2 * k * x0)
            max_abs = max(max_abs, abs(s_cos))
        assert max_abs <= bound + 1e-10, f"x0={x0}: {max_abs} > {bound}"
        # 恒等式 sin^2(k x0) = (1 - cos(2k x0))/2
        for k in range(1, 10):
            assert abs(math.sin(k * x0) ** 2 - 0.5 * (1.0 - math.cos(2 * k * x0))) < 1e-14

    # 演習 C2(4): (0, pi) で lambda_2 = 4 => ||e^{t Delta} u - <u, e_1> e^{-t} e_1||_2 <= e^{-4t} ||u||_2
    # 実際 k >= 2 で e^{-k^2 t} <= e^{-4t}、k=2 で等号
    for t in (0.1, 0.5, 1.0):
        vals = [math.exp(-k * k * t) for k in range(2, 50)]
        assert abs(max(vals) - math.exp(-4.0 * t)) < 1e-15

    # 2次元 (0, pi)^2 の最初の固有値の並び（図1・例1.6用）
    eigs_2d = sorted([(m * m + n * n, m, n) for m in range(1, 6) for n in range(1, 6)])
    assert [v for v, _, _ in eigs_2d[:8]] == [2, 5, 5, 8, 10, 10, 13, 13]
    eigs_3d = sorted([(l * l + m * m + n * n, l, m, n)
                      for l in range(1, 5) for m in range(1, 5) for n in range(1, 5)])
    assert [v for v, _, _, _ in eigs_3d[:8]] == [3, 6, 6, 6, 9, 9, 9, 11]

    print("OK 7. exercises A1-C2 and Table 1.2 eigenvalue lists")


if __name__ == "__main__":
    check_counting_bounds()
    check_weyl_sandwich_constants()
    check_constant_function_Hs()
    check_smoothing_constant()
    check_hs_norm_1d()
    check_neumann_counterexample()
    check_exercises()
    check_identity_not_smoothing()
    check_neumann_exercise_b1()
    print("\nALL CHECKS PASSED")
