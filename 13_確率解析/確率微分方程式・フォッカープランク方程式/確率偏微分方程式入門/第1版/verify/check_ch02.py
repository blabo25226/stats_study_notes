"""第2章（ガウス測度の二分法と時空ホワイトノイズ）の検算スクリプト。

sympy と numpy を使い、本文と解答の恒等式・積分・無限積・次元の表・
ブラウンシート・格子ノイズ・演習の数値を assert で確かめる。
不一致があれば非0で終了する。
"""
import math
import numpy as np
import sympy as sp


def check_laplace_gaussian() -> None:
    """E[e^{-t X^2}] = (1 + 2 t v)^{-1/2} (X ~ N(0, v), v >= 0, t >= 0)。"""
    x = sp.Symbol("x", real=True)
    v = sp.Symbol("v", positive=True)
    t = sp.Symbol("t", nonnegative=True)

    density = sp.exp(-x**2 / (2 * v)) / sp.sqrt(2 * sp.pi * v)
    norm_check = sp.simplify(sp.integrate(density, (x, -sp.oo, sp.oo)))
    assert norm_check == 1, f"Gaussian norm != 1: {norm_check}"

    mgf_sq = sp.simplify(sp.integrate(sp.exp(-t * x**2) * density, (x, -sp.oo, sp.oo)))
    expected = (1 + 2 * t * v) ** (-sp.Rational(1, 2))
    assert sp.simplify(mgf_sq - expected) == 0, f"MGF mismatch: {mgf_sq} vs {expected}"

    # 数値検算（中点則、t=1, v=0.5, 2.0, 5.0）
    xs = np.linspace(-30.0, 30.0, 120001)
    dx = xs[1] - xs[0]
    for vv in (0.5, 2.0, 5.0):
        pdf = np.exp(-xs**2 / (2 * vv)) / np.sqrt(2 * np.pi * vv)
        val = np.sum(np.exp(-xs**2) * pdf) * dx
        ref = 1.0 / np.sqrt(1.0 + 2.0 * vv)
        assert abs(val - ref) < 1e-8, f"Numerical Laplace failed for v={vv}: {val} vs {ref}"


def check_hellinger_gaussian() -> None:
    """1次元ガウス測度 N(0,q), N(0,r) とシフト N(0,q), N(a,q) のヘリンガー積分。"""
    x = sp.Symbol("x", real=True)
    q, r = sp.symbols("q r", positive=True)
    a = sp.Symbol("a", real=True)

    fq = sp.exp(-x**2 / (2 * q)) / sp.sqrt(2 * sp.pi * q)
    fr = sp.exp(-x**2 / (2 * r)) / sp.sqrt(2 * sp.pi * r)
    hell = sp.simplify(sp.integrate(sp.sqrt(fq * fr), (x, -sp.oo, sp.oo)))
    expected = (4 * q * r / (q + r) ** 2) ** sp.Rational(1, 4)
    assert sp.simplify(hell - expected) == 0, f"Hellinger mismatch: {hell} vs {expected}"

    # 恒等式 1 - 4t/(1+t)^2 = (t-1)^2/(1+t)^2
    t = sp.Symbol("t", positive=True)
    assert sp.simplify(1 - 4 * t / (1 + t) ** 2 - (t - 1) ** 2 / (1 + t) ** 2) == 0

    # 数値検算（台形則）
    xs = np.linspace(-40.0, 40.0, 160001)
    dx = xs[1] - xs[0]
    for qq, rr in ((0.2, 0.2), (1.0, 2.0), (0.3, 4.7), (10.0, 0.5)):
        f1 = np.exp(-xs**2 / (2 * qq)) / np.sqrt(2 * np.pi * qq)
        f2 = np.exp(-xs**2 / (2 * rr)) / np.sqrt(2 * np.pi * rr)
        val = np.sum(np.sqrt(f1 * f2)) * dx
        ref = (4 * qq * rr / (qq + rr) ** 2) ** 0.25
        assert abs(val - ref) < 1e-8, f"Numerical Hellinger failed: ({qq},{rr}) {val} vs {ref}"

    # シフト（キャメロン・マーティン用、演習 B3）
    fa = sp.exp(-(x - a) ** 2 / (2 * q)) / sp.sqrt(2 * sp.pi * q)
    hell_shift = sp.simplify(sp.integrate(sp.sqrt(fq * fa), (x, -sp.oo, sp.oo)))
    expected_shift = sp.exp(-a**2 / (8 * q))
    assert sp.simplify(hell_shift - expected_shift) == 0, f"Shift Hellinger mismatch: {hell_shift}"

    # 数値検算（シフト）
    for qq, aa in ((1.0, 0.5), (0.25, 1.0), (2.0, -3.0)):
        f1 = np.exp(-xs**2 / (2 * qq)) / np.sqrt(2 * np.pi * qq)
        f2 = np.exp(-(xs - aa) ** 2 / (2 * qq)) / np.sqrt(2 * np.pi * qq)
        val = np.sum(np.sqrt(f1 * f2)) * dx
        ref = math.exp(-(aa**2) / (8 * qq))
        assert abs(val - ref) < 1e-8, f"Numerical shift Hellinger failed: {val} vs {ref}"


def check_elementary_inequalities() -> None:
    """証明で使う対数の不等式をグリッドで確かめる。"""
    # log(1+u) >= u/2 for 0 <= u <= 1
    u = np.linspace(0.0, 1.0, 10001)
    assert np.all(np.log1p(u) >= u / 2.0 - 1e-15)
    # log(1-u) <= -u for 0 <= u < 1
    w = np.linspace(0.0, 1.0 - 1e-6, 10001)
    assert np.all(np.log1p(-w) <= -w + 1e-15)
    # log(1-u) >= -2u for 0 <= u <= 1/2
    w2 = np.linspace(0.0, 0.5, 10001)
    assert np.all(np.log1p(-w2) >= -2.0 * w2 - 1e-15)
    # (t-1)^2/(1+t)^2 >= 1/9 when t <= 1/2 or t >= 2
    t_lo = np.linspace(1e-6, 0.5, 10001)
    t_hi = np.logspace(np.log10(2.0), 6.0, 10001)
    for ts in (t_lo, t_hi):
        assert np.all((ts - 1.0) ** 2 / (1.0 + ts) ** 2 >= 1.0 / 9.0 - 1e-15)


def check_infinite_products() -> None:
    """r_k/q_k = 1+1/k (収束), 1+1/sqrt(k) (0へ), 定数 c=2 (0へ), r_k=(k+1)^{-2} vs q_k=k^{-2} (収束)。"""
    k = np.arange(1, 200001, dtype=np.float64)

    def log_hell_sum(t: np.ndarray) -> float:
        return float(0.25 * np.sum(np.log(4.0 * t / (1.0 + t) ** 2)))

    # 1 + 1/k: 収束（(1/4) sum log(1 - (1/k)^2/(2+1/k)^2) は約 -0.0604）
    t1 = 1.0 + 1.0 / k
    s1_10k = log_hell_sum(t1[:10000])
    s1_200k = log_hell_sum(t1)
    assert -0.15 < s1_200k < -0.03, f"1+1/k log sum unexpected: {s1_200k}"
    assert abs(s1_200k - s1_10k) < 1e-4, f"1+1/k not converging: {s1_10k} vs {s1_200k}"
    # Σ (t1-1)^2 = π^2/6
    assert abs(np.sum((t1 - 1.0) ** 2) - np.pi**2 / 6.0) < 1e-4
    # 具体的数値: prod_{k=1}^{200000} (4 t_k / (1+t_k)^2)^{1/4} ≈ 0.9414
    prod1 = math.exp(s1_200k)
    assert 0.90 < prod1 < 0.98, f"1+1/k product unexpected: {prod1}"

    # 1 + 1/sqrt(k): 発散（負に際限なく下がるが、対数発散のため減少は遅い）
    t2 = 1.0 + 1.0 / np.sqrt(k)
    s2_1k = log_hell_sum(t2[:1000])
    s2_10k = log_hell_sum(t2[:10000])
    s2_200k = log_hell_sum(t2)
    assert s2_200k < s2_10k < s2_1k < -0.3
    assert math.exp(s2_200k) < 0.55, f"1+1/sqrt(k) product not decaying enough: {math.exp(s2_200k)}"

    # 定数 c = 2: 1要素あたり (8/9)^{1/4}
    rho_c2 = (4.0 * 2.0 / 9.0) ** 0.25
    assert abs(rho_c2 - (8.0 / 9.0) ** 0.25) < 1e-15
    assert rho_c2**200 < 1e-2

    # 演習 A3: r_k = (k+1)^{-2}, q_k = k^{-2} -> t_k = k^2/(k+1)^2, t_k - 1 = -(2k+1)/(k+1)^2 ~ -2/k
    t3 = k**2 / (k + 1.0) ** 2
    s3 = np.sum((t3 - 1.0) ** 2)
    assert s3 < 6.0 and abs(s3 - float(np.sum((t3[:50000] - 1.0) ** 2))) < 1e-3
    prod3 = math.exp(log_hell_sum(t3))
    assert 0.7 < prod3 < 0.9

    # 反例 (d): r_k/q_k = 1 + 1/sqrt(k) について有限Nの積の値（本文表・検算用）
    for N in (10, 100, 1000, 10000):
        p_conv = math.exp(log_hell_sum(t1[:N]))
        p_div = math.exp(log_hell_sum(t2[:N]))
        p_c2 = rho_c2**N
        assert 0.0 < p_conv <= 1.0
        assert 0.0 <= p_div <= 1.0
        assert 0.0 <= p_c2 <= 1.0


def check_hellinger_table() -> None:
    """本文の表（ヘリンガー積分の有限積）の掲載値16個を表示桁で照合する。"""
    rows = (
        (lambda k: 1.0 + 1.0 / k, ("0.9468", "0.9420", "0.9415", "0.9414")),
        (lambda k: k**2 / (k + 1.0) ** 2, ("0.8094", "0.7932", "0.7914", "0.7912")),
        (lambda k: 1.0 + 1.0 / np.sqrt(k), ("0.8977", "0.7970", "0.6959", "0.6043")),
        (lambda k: np.full_like(k, 2.0), ("0.7449", "0.0526", "0.0000", "0.0000")),
    )
    for ratio, printed in rows:
        for N, value in zip((10, 100, 1000, 10000), printed):
            t = ratio(np.arange(1, N + 1, dtype=np.float64))
            got = math.exp(float(0.25 * np.sum(np.log(4.0 * t / (1.0 + t) ** 2))))
            assert f"{got:.4f}" == value, f"table mismatch: N={N}: {got} vs {value}"


def check_dimension_table() -> None:
    """次元の表：空間 -(d/2)^-, 時空 -((d+2)/2)^-, 解 (1-d/2)^-。"""
    for d, sp_reg, st_reg, sol_reg in (
        (1, sp.Rational(-1, 2), sp.Rational(-3, 2), sp.Rational(1, 2)),
        (2, sp.Integer(-1), sp.Integer(-2), sp.Integer(0)),
        (3, sp.Rational(-3, 2), sp.Rational(-5, 2), sp.Rational(-1, 2)),
    ):
        assert sp_reg == -sp.Rational(d, 2)
        assert st_reg == -sp.Rational(d + 2, 2)
        assert sol_reg == st_reg + 2 == 1 - sp.Rational(d, 2)


def check_brownian_sheet_and_lattice() -> None:
    """ブラウンシートの矩形増分の共分散と、格子ノイズの分散。"""
    # 矩形 R1=(s1,t1]x(u1,v1], R2=(s2,t2]x(u2,v2] の共分散は重なり面積
    def rect_cov(r1, r2):
        s1, t1, u1, v1 = r1
        s2, t2, u2, v2 = r2
        def bs_cov(a, b, x, y):
            return min(a, b) * min(x, y)
        # B(R1) = B(t1,v1)-B(s1,v1)-B(t1,u1)+B(s1,u1)
        terms1 = [(t1, v1, 1), (s1, v1, -1), (t1, u1, -1), (s1, u1, 1)]
        terms2 = [(t2, v2, 1), (s2, v2, -1), (t2, u2, -1), (s2, u2, 1)]
        return sum(c1 * c2 * bs_cov(a, b, x, y) for a, x, c1 in terms1 for b, y, c2 in terms2)

    def overlap_area(r1, r2):
        s1, t1, u1, v1 = r1
        s2, t2, u2, v2 = r2
        dt = max(0.0, min(t1, t2) - max(s1, s2))
        dx = max(0.0, min(v1, v2) - max(u1, u2))
        return dt * dx

    rects = [
        (0.2, 1.5, 0.3, 2.1),
        (0.7, 2.0, 1.0, 2.8),
        (1.5, 3.0, 0.3, 2.1),  # 境界だけ共有（交わり面積0）
        (2.0, 4.0, 0.1, 0.5),  # 完全に素
    ]
    for r1 in rects:
        for r2 in rects:
            assert abs(rect_cov(r1, r2) - overlap_area(r1, r2)) < 1e-12

    # 格子ノイズの分散: Var(W(1_cell)/dx^d) = dx^d / dx^{2d} = dx^{-d}
    for d in (1, 2, 3):
        dx_val = 0.05
        dt_val = 0.01
        cell_vol = dx_val**d
        var_space = cell_vol / (cell_vol**2)
        assert abs(var_space - dx_val ** (-d)) < 1e-10
        st_vol = dt_val * cell_vol
        var_st = st_vol / (st_vol**2)
        assert abs(var_st - (dt_val * dx_val**d) ** (-1)) < 1e-10
        # 格子上の和の分散 = (長さ l)^d * t （c = (dt dx^d)^{-1/2} で各増分 * dt * dx^d）
        m_space = 20
        m_time = 100
        l_len = m_space * dx_val
        t_len = m_time * dt_val
        c_st = 1.0 / math.sqrt(dt_val * dx_val**d)
        sum_var = (m_time * m_space**d) * (c_st * dt_val * dx_val**d) ** 2
        assert abs(sum_var - t_len * l_len**d) < 1e-12


def check_exercises() -> None:
    """演習 C1, C2 の数値を確かめる。"""
    # C1: r_k/q_k - 1 = rho / (lambda_k - rho)
    lam, rho = sp.symbols("lam rho", positive=True)
    qk = 1 / (2 * lam)
    rk = 1 / (2 * (lam - rho))
    assert sp.simplify(rk / qk - 1 - rho / (lam - rho)) == 0
    # d=1,2,3 で sum lambda_k^{-2} < oo <=> 2 > d/2 <=> d <= 3
    for d in (1, 2, 3, 4, 5):
        conv = (2 > d / 2)
        assert conv == (d <= 3)

    # C2: N(0,Q) vs N(0,2Q) の最適しきい値 c_* = 2 log 2
    x = sp.Symbol("x", real=True)
    q = sp.Symbol("q", positive=True)
    f1 = sp.exp(-x**2 / (2 * q)) / sp.sqrt(2 * sp.pi * q)
    f2 = sp.exp(-x**2 / (4 * q)) / sp.sqrt(4 * sp.pi * q)
    llr = sp.simplify(sp.log(f2 / f1))
    expected_llr = sp.Rational(1, 4) * x**2 / q - sp.Rational(1, 2) * sp.log(2)
    assert sp.simplify(llr - expected_llr) == 0
    c_star = float(sp.solve(sp.Rational(1, 4) * x - sp.Rational(1, 2) * sp.log(2), x)[0])
    assert abs(c_star - 2.0 * math.log(2.0)) < 1e-15
    assert abs(c_star - 1.38629436) < 1e-6

    # C2 (3): チェビシェフの不等式による誤り確率の上界
    # under Q: E[T_N]=1, Var(T_N)=2/N; under 2Q: E[T_N]=2, Var(T_N)=8/N
    for c in (1.5, c_star):
        for N in (10, 100, 10000):
            b1 = 2.0 / (N * (c - 1.0) ** 2)
            b2 = 8.0 / (N * (2.0 - c) ** 2)
            assert b1 > 0 and b2 > 0
            if N == 10000:
                assert b1 < 0.01 and b2 < 0.01

    # N=1 の厳密誤り確率（しきい値 1.5、自由度1カイ二乗分布）
    # P(Z^2 >= 1.5) = 2 * P(Z >= sqrt(1.5)), P(2 Z^2 <= 1.5) = P(|Z| <= sqrt(0.75))
    z1 = math.sqrt(1.5)
    z2 = math.sqrt(0.75)
    err1 = math.erfc(z1 / math.sqrt(2.0))
    err2 = math.erf(z2 / math.sqrt(2.0))
    assert abs(err1 - 0.22067136) < 1e-6
    assert abs(err2 - 0.61352164) < 1e-5
    assert abs(0.5 * (err1 + err2) - 0.41709650) < 1e-5

    # 付表値 log 2 = 0.6931 から本文・解答の表示値を再現する
    l2 = 0.6931
    assert f"{2.0 * l2:.4f}" == "1.3862"
    assert f"{2.0 * l2 - 1.0:.4f}" == "0.3862"
    assert f"{1.0 - l2:.4f}" == "0.3069"
    assert f"{2.0 / round(2.0 * l2 - 1.0, 4) ** 2:.2f}" == "13.41"
    assert f"{2.0 / round(1.0 - l2, 4) ** 2:.2f}" == "21.23"

    # N=10, 100 での正規近似の目安値確認（本文表との照合用）
    # (1.5-1)/sqrt(2/N), (2-1.5)/sqrt(8/N)
    for N, sd1, sd2 in ((10, math.sqrt(0.2), math.sqrt(0.8)), (100, math.sqrt(0.02), math.sqrt(0.08))):
        assert abs(sd1 - math.sqrt(2.0 / N)) < 1e-15
        assert abs(sd2 - 2.0 * math.sqrt(2.0 / N)) < 1e-15


if __name__ == "__main__":
    check_laplace_gaussian()
    check_hellinger_gaussian()
    check_elementary_inequalities()
    check_infinite_products()
    check_hellinger_table()
    check_dimension_table()
    check_brownian_sheet_and_lattice()
    check_exercises()
    print("ALL CHECKS PASSED: check_ch02.py")
