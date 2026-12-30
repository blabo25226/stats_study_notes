"""第2章（分類と適切性）の検算スクリプト。

本文と演習の解答にある恒等式・判別式の変換則・標準形・各例の解の代入・
べき級数の係数・固有値の符号・ライト・フィッシャー方程式の計算を assert で確かめる。
乱数は使わない（シルベスターの慣性法則の確認だけ固定シードでランダム可逆行列を使う）。
"""

from __future__ import annotations

import math
import numpy as np
import sympy as sp


def test_discriminant_transform() -> None:
    x, y = sp.symbols("x y", real=True)
    a, b, c = sp.symbols("a b c", real=True)
    d, e, f = sp.symbols("d e f", real=True)
    # Use independent symbols for first derivatives of xi, eta and second derivatives of v
    px, py, qx, qy = sp.symbols("xi_x xi_y eta_x eta_y", real=True)
    pxx, pxy, pyy, qxx, qxy, qyy = sp.symbols("xi_xx xi_xy xi_yy eta_xx eta_xy eta_yy", real=True)
    v_xi, v_eta, v_xx, v_xy, v_yy = sp.symbols("v_xi v_eta v_xx v_xy v_yy", real=True)

    uxx = px**2 * v_xx + 2 * px * qx * v_xy + qx**2 * v_yy + pxx * v_xi + qxx * v_eta
    uxy = px * py * v_xx + (px * qy + py * qx) * v_xy + qx * qy * v_yy + pxy * v_xi + qxy * v_eta
    uyy = py**2 * v_xx + 2 * py * qy * v_xy + qy**2 * v_yy + pyy * v_xi + qyy * v_eta
    ux = px * v_xi + qx * v_eta
    uy = py * v_xi + qy * v_eta

    L = sp.expand(a * uxx + 2 * b * uxy + c * uyy + d * ux + e * uy + f * v_xi * 0)
    a_t = sp.simplify(L.coeff(v_xx))
    b_t = sp.simplify(L.coeff(v_xy) / 2)
    c_t = sp.simplify(L.coeff(v_yy))

    J = px * qy - py * qx
    assert sp.simplify(b_t**2 - a_t * c_t - J**2 * (b**2 - a * c)) == 0

    # Matrix congruence check: M_tilde = (D Phi) M (D Phi)^T
    M = sp.Matrix([[a, b], [b, c]])
    DPhi = sp.Matrix([[px, py], [qx, qy]])
    M_t = DPhi * M * DPhi.T
    assert sp.simplify(M_t[0, 0] - a_t) == 0
    assert sp.simplify(M_t[0, 1] - b_t) == 0
    assert sp.simplify(M_t[1, 1] - c_t) == 0
    assert sp.simplify(-sp.det(M_t) - J**2 * (b**2 - a * c)) == 0

    # Also verify against direct sympy differentiation with a concrete C^2 map
    xi_f = x**2 + y
    eta_f = x - y**3
    v_f = sp.Function("v")(xi_f, eta_f)
    expr_num = sp.expand(a * sp.diff(v_f, x, 2) + 2 * b * sp.diff(v_f, x, y) + c * sp.diff(v_f, y, 2))
    # Verify exact match for a specific function v(s, t) = s^2 + 3 s t + 5 t^2
    s_sym, t_sym = sp.symbols("s t", real=True)
    v_poly = s_sym**2 + 3 * s_sym * t_sym + 5 * t_sym**2
    u_poly = v_poly.subs({s_sym: xi_f, t_sym: eta_f})
    lhs = sp.expand(a * sp.diff(u_poly, x, 2) + 2 * b * sp.diff(u_poly, x, y) + c * sp.diff(u_poly, y, 2))
    rhs = sp.expand(
        (a_t * 2 + 2 * b_t * 3 + c_t * 10
         + (a * pxx + 2 * b * pxy + c * pyy) * (2 * s_sym + 3 * t_sym)
         + (a * qxx + 2 * b * qxy + c * qyy) * (3 * s_sym + 10 * t_sym))
        .subs({
            px: sp.diff(xi_f, x), py: sp.diff(xi_f, y),
            qx: sp.diff(eta_f, x), qy: sp.diff(eta_f, y),
            pxx: sp.diff(xi_f, x, 2), pxy: sp.diff(xi_f, x, y), pyy: sp.diff(xi_f, y, 2),
            qxx: sp.diff(eta_f, x, 2), qxy: sp.diff(eta_f, x, y), qyy: sp.diff(eta_f, y, 2),
            s_sym: xi_f, t_sym: eta_f,
        })
    )
    assert sp.simplify(lhs - rhs) == 0


def test_constant_canonical_forms() -> None:
    x, y = sp.symbols("x y", real=True)
    # Example in text: u_xx + 4 u_xy + 5 u_yy + 2 u_x + 4 u_y = 0 (elliptic)
    # D = 2^2 - 1*5 = -1 < 0
    # Complete square: (d_x + 2 d_y)^2 + d_y^2
    # Set xi = x, eta = y - 2x -> u_x = v_xi - 2 v_eta, u_y = v_eta
    # u_xx + 4 u_xy + 5 u_yy = v_xi_xi + v_eta_eta
    xi, eta = sp.symbols("xi eta", real=True)
    v = sp.Function("v")(xi, eta)
    sub = {xi: x, eta: y - 2 * x}
    u = v.subs(sub)
    expr = sp.expand(
        sp.diff(u, x, 2) + 4 * sp.diff(u, x, y) + 5 * sp.diff(u, y, 2)
        + 2 * sp.diff(u, x) + 4 * sp.diff(u, y)
    ).subs({x: xi, y: eta + 2 * xi})
    expected = sp.diff(v, xi, 2) + sp.diff(v, eta, 2) + 2 * sp.diff(v, xi)
    assert sp.simplify(expr - expected) == 0

    # Hyperbolic example in text: u_xx + 2 u_xy - 3 u_yy = 0
    # D = 1^2 - 1*(-3) = 4 > 0
    # (d_x + d_y)^2 - 4 d_y^2 -> xi = x, eta = (y - x)/2 gives v_xi_xi - v_eta_eta
    # alpha = xi + eta = (x+y)/2, beta = xi - eta = (3x-y)/2 -> 4 v_alpha_beta
    u2 = v.subs({xi: x, eta: (y - x) / 2})
    expr2 = sp.expand(
        sp.diff(u2, x, 2) + 2 * sp.diff(u2, x, y) - 3 * sp.diff(u2, y, 2)
    ).subs({x: xi, y: 2 * eta + xi})
    assert sp.simplify(expr2 - (sp.diff(v, xi, 2) - sp.diff(v, eta, 2))) == 0

    # Also test canonical form using generic plane wave v(xi, eta) = exp(p*xi + q*eta)
    p_s, q_s = sp.symbols("p q", real=True)
    v_w = sp.exp(p_s * xi + q_s * eta)
    # (alpha, beta) = (3x - y, x + y): u_xx + 2 u_xy - 3 u_yy = 16 v_{alpha beta}
    u2b = v_w.subs({xi: 3 * x - y, eta: x + y})
    expr2b = sp.expand(
        sp.diff(u2b, x, 2) + 2 * sp.diff(u2b, x, y) - 3 * sp.diff(u2b, y, 2)
    )
    assert sp.simplify(expr2b - (16 * sp.diff(v_w, xi, eta).subs({xi: 3 * x - y, eta: x + y}))) == 0

    # Exact transform in ch02.tex ex:02-canon(2): alpha=(x+y)/2, beta=(3x-y)/2 -> 4 w_{alpha beta}
    u2c = v_w.subs({xi: (x + y) / 2, eta: (3 * x - y) / 2})
    expr2c = sp.expand(
        sp.diff(u2c, x, 2) + 2 * sp.diff(u2c, x, y) - 3 * sp.diff(u2c, y, 2)
    )
    assert sp.simplify(expr2c - (4 * sp.diff(v_w, xi, eta).subs({xi: (x + y) / 2, eta: (3 * x - y) / 2}))) == 0

    # Parabolic example (general algebraic check for a!=0, b^2=ac):
    a, b = sp.symbols("a b", nonzero=True, real=True)
    u3 = v_w.subs({xi: x, eta: y - (b / a) * x})
    c_par = b**2 / a
    expr3 = sp.expand(
        a * sp.diff(u3, x, 2) + 2 * b * sp.diff(u3, x, y) + c_par * sp.diff(u3, y, 2)
    )
    assert sp.simplify(expr3 - a * sp.diff(v_w, xi, 2).subs({xi: x, eta: y - (b / a) * x})) == 0


def test_tricomi() -> None:
    x = sp.Symbol("x", real=True)
    y = sp.Symbol("y", negative=True)
    # Characteristics: x +/- (2/3)(-y)^(3/2) = const
    for sign in (-1, 1):
        phi = x + sign * sp.Rational(2, 3) * (-y) ** sp.Rational(3, 2)
        val = sp.simplify(y * sp.diff(phi, x) ** 2 + sp.diff(phi, y) ** 2)
        assert val == 0


def test_n_var_inertia() -> None:
    # Check random invertible congruences preserve signature (n+, n-, n0)
    rng = np.random.default_rng(20261231)
    test_mats = [
        np.diag([1.0, 2.0, 3.0]),                 # elliptic (3,0,0)
        np.diag([1.0, 1.0, -1.0]),                # hyperbolic (2,1,0)
        np.diag([1.0, 1.0, 0.0]),                 # parabolic/degenerate (2,0,1)
        np.diag([1.0, 1.0, -1.0, -1.0]),          # ultrahyperbolic (2,2,0)
        np.diag([1.0, 2.0, 0.0, 0.0]),            # degenerate (2,0,2)
    ]

    def sig(M: np.ndarray) -> tuple[int, int, int]:
        ev = np.linalg.eigvalsh(M)
        return (int(np.sum(ev > 1e-9)), int(np.sum(ev < -1e-9)), int(np.sum(np.abs(ev) <= 1e-9)))

    for A in test_mats:
        s0 = sig(A)
        n = A.shape[0]
        for _ in range(5):
            P = rng.normal(size=(n, n))
            assert abs(np.linalg.det(P)) > 1e-3
            B = P @ A @ P.T
            assert sig(B) == s0


def test_metric_dependence_diff() -> None:
    x = sp.Symbol("x", real=True)
    n = sp.Symbol("n", positive=True, integer=True)
    g = sp.sin(n**2 * x) / n
    dg = sp.diff(g, x)
    assert sp.simplify(dg - n * sp.cos(n**2 * x)) == 0
    # At x = 0: g(0) = 0, dg(0) = n
    assert g.subs(x, 0) == 0
    assert dg.subs(x, 0) == n


def test_backward_heat_and_hadamard() -> None:
    x, t, y = sp.symbols("x t y", real=True)
    n = sp.Symbol("n", positive=True, integer=True)

    # Backward heat: u_t = -u_xx
    u_bh = sp.exp(n**2 * t) * sp.sin(n * x) / n
    assert sp.simplify(sp.diff(u_bh, t) + sp.diff(u_bh, x, 2)) == 0
    assert u_bh.subs(x, 0) == 0
    assert u_bh.subs(x, sp.pi) == 0
    assert sp.simplify(u_bh.subs(t, 0) - sp.sin(n * x) / n) == 0

    # Closed form of g(x) = sum_{k=1}^infty e^{-k} sin(kx)
    r = sp.Symbol("r", positive=True)
    z = r * sp.exp(sp.I * x)
    g_closed = sp.simplify(sp.im(z / (1 - z)).rewrite(sp.cos))
    g_expected = r * sp.sin(x) / (1 - 2 * r * sp.cos(x) + r**2)
    assert sp.simplify(g_closed - g_expected) == 0

    # Numerically check Fourier sine coefficients b_k = (2/pi) int_0^pi g(x) sin(kx) dx = e^{-k}
    xs = np.linspace(0.0, np.pi, 4000, endpoint=False)
    dx = np.pi / 4000.0
    g_num = np.exp(-1.0) * np.sin(xs) / (1.0 - 2.0 * np.exp(-1.0) * np.cos(xs) + np.exp(-2.0))
    for k in range(1, 7):
        # Trapezoidal rule on [0, pi] (endpoint values are 0)
        bk = (2.0 / np.pi) * np.sum(g_num * np.sin(k * xs)) * dx
        assert abs(bk - math.exp(-k)) < 1e-12, f"k={k}: {bk} vs {math.exp(-k)}"

    # Check values of amplification for Figure 2 / text
    assert math.exp(10**2 * 0.1) / 10 > 2000.0  # e^10 / 10 ~ 2202.6
    assert math.sinh(10 * 0.5) / 100 > 0.74     # sinh(5)/100 ~ 0.742
    assert math.sinh(20 * 0.5) / 400 > 27.5     # sinh(10)/400 ~ 27.53

    # Hadamard example: u_xx + u_yy = 0
    u_had = sp.sinh(n * y) * sp.sin(n * x) / n**2
    assert sp.simplify(sp.diff(u_had, x, 2) + sp.diff(u_had, y, 2)) == 0
    assert u_had.subs(y, 0) == 0
    assert sp.simplify(sp.diff(u_had, y).subs(y, 0) - sp.sin(n * x) / n) == 0
    assert u_had.subs(x, 0) == 0
    assert u_had.subs(x, sp.pi) == 0


def test_kovalevskaya_series() -> None:
    x, t = sp.symbols("x t", real=True)
    c0 = 1 / (1 + x**2)
    for n in range(10):
        cn = sp.diff(c0, x, 2 * n) / sp.factorial(n)
        val0 = sp.simplify(cn.subs(x, 0))
        expected = (-1) ** n * sp.factorial(2 * n) / sp.factorial(n)
        assert val0 == expected, f"n={n}: {val0} vs {expected}"
        if n >= 1:
            prev0 = (-1) ** (n - 1) * sp.factorial(2 * n - 2) / sp.factorial(n - 1)
            assert sp.simplify(abs(val0 / prev0) - 2 * (2 * n - 1)) == 0

    # Exercise B3(2): u(x,0) = 1/(1-x)
    c0_b = 1 / (1 - x)
    for n in range(8):
        cn = sp.diff(c0_b, x, 2 * n) / sp.factorial(n)
        assert sp.simplify(cn.subs(x, 0) - sp.factorial(2 * n) / sp.factorial(n)) == 0

    # Exercise B3(3): u(x,0) = cos(x)
    c0_c = sp.cos(x)
    for n in range(8):
        cn_x = sp.diff(c0_c, x, 2 * n) / sp.factorial(n)
        assert sp.simplify(cn_x - (-1) ** n * sp.cos(x) / sp.factorial(n)) == 0
    u_cos = sp.exp(-t) * sp.cos(x)
    assert sp.simplify(sp.diff(u_cos, t) - sp.diff(u_cos, x, 2)) == 0


def test_exercises() -> None:
    x, y, z, t, xi, eta = sp.symbols("x y z t xi eta", real=True)
    v = sp.Function("v")(xi, eta)

    # A1:
    # (1) 2 u_xx + 6 u_xy + 5 u_yy = 0 -> b=3, a=2, c=5 -> D = 9 - 10 = -1 < 0 (elliptic)
    assert 3**2 - 2 * 5 == -1
    # (2) u_xx + 4 u_xy + 4 u_yy + u_x = 0 -> b=2, a=1, c=4 -> D = 0 (parabolic)
    assert 2**2 - 1 * 4 == 0
    # (3) x u_xx + 2 u_xy - y u_yy = 0 -> D = 1 + xy
    assert sp.simplify(1**2 - x * (-y) - (1 + x * y)) == 0

    # A2: u_xx + 4 u_xy + 4 u_yy + u_x - u_y = 0
    # Set xi = x, eta = y - 2x -> J = 1
    u_a2 = v.subs({xi: x, eta: y - 2 * x})
    res_a2 = sp.expand(
        sp.diff(u_a2, x, 2) + 4 * sp.diff(u_a2, x, y) + 4 * sp.diff(u_a2, y, 2)
        + sp.diff(u_a2, x) - sp.diff(u_a2, y)
    ).subs({x: xi, y: eta + 2 * xi})
    assert sp.simplify(res_a2 - (sp.diff(v, xi, 2) + sp.diff(v, xi) - 3 * sp.diff(v, eta))) == 0

    # A3: 3-var and 4-var eigenvalue signatures
    A3_1 = sp.Matrix([[1, 1, 0], [1, 1, 0], [0, 0, 2]])
    # eigenvalues: 0, 2, 2 -> signature (2,0,1)
    assert sorted(A3_1.eigenvals().items()) == [(0, 1), (2, 2)]
    A3_2 = sp.Matrix([[1, 0, 0], [0, 2, 0], [0, 0, -1]])
    assert sorted(A3_2.eigenvals().items()) == [(-1, 1), (1, 1), (2, 1)]
    A3_3 = sp.Matrix.diag(1, 1, -1, -1)
    assert sorted(A3_3.eigenvals().items()) == [(-1, 2), (1, 2)]

    # B1: u_xx - e^(2x) u_yy = 0
    # Characteristic coords: xi = y - e^x, eta = y + e^x
    # Test with generic plane wave v_w = exp(p*xi + q*eta) so sympy collapses all derivatives cleanly
    p_s, q_s = sp.symbols("p q", real=True)
    v_w = sp.exp(p_s * xi + q_s * eta)
    u_b1 = v_w.subs({xi: y - sp.exp(x), eta: y + sp.exp(x)})
    res_b1 = sp.expand(sp.diff(u_b1, x, 2) - sp.exp(2 * x) * sp.diff(u_b1, y, 2))
    expected_b1 = (
        -((eta - xi) ** 2) * sp.diff(v_w, xi, eta)
        + sp.Rational(1, 2) * (eta - xi) * (sp.diff(v_w, eta) - sp.diff(v_w, xi))
    ).subs({xi: y - sp.exp(x), eta: y + sp.exp(x)})
    assert sp.simplify(res_b1 - expected_b1) == 0
    # Check Jacobian J = xi_x eta_y - xi_y eta_x = (-e^x)(1) - (1)(e^x) = -2 e^x
    J_b1 = sp.diff(y - sp.exp(x), x) * sp.diff(y + sp.exp(x), y) - sp.diff(y - sp.exp(x), y) * sp.diff(y + sp.exp(x), x)
    assert sp.simplify(J_b1 - (-2 * sp.exp(x))) == 0
    assert sp.simplify((J_b1**2) * sp.exp(2 * x) - 4 * sp.exp(4 * x)) == 0
    canon_b1 = sp.simplify(
        (res_b1 / (-4 * sp.exp(2 * x)))
        - (sp.diff(v_w, xi, eta) - (sp.diff(v_w, eta) - sp.diff(v_w, xi)) / (2 * (eta - xi))).subs(
            {xi: y - sp.exp(x), eta: y + sp.exp(x)}
        )
    )
    assert canon_b1 == 0

    # B2: g(x) = sum_{k=1}^infty k^{-2} sin(kx) is in L^2 and C[0,pi]
    # Check log of b_k^2 * e^{2 k^2 T} = 2 k^2 T - 4 log k -> inf
    for T in (0.01, 0.1, 1.0):
        log_vals = [2 * k * k * T - 4 * math.log(k) for k in (10, 20, 40)]
        assert log_vals[-1] > log_vals[-2] > log_vals[-3]

    # C1: Helmholtz-type Cauchy problem u_xx + u_yy + k^2 u = 0
    k = sp.Symbol("k", positive=True)
    n_hi = sp.Symbol("n_hi", positive=True)
    # High mode n > k:
    omega_hi = sp.sqrt(n_hi**2 - k**2)
    u_hi = sp.sinh(omega_hi * y) * sp.sin(n_hi * x) / (n_hi * omega_hi)
    assert sp.simplify(sp.diff(u_hi, x, 2) + sp.diff(u_hi, y, 2) + k**2 * u_hi) == 0
    assert u_hi.subs(y, 0) == 0
    assert sp.simplify(sp.diff(u_hi, y).subs(y, 0) - sp.sin(n_hi * x) / n_hi) == 0
    # Low mode n < k:
    n_lo = sp.Symbol("n_lo", positive=True)
    omega_lo = sp.sqrt(k**2 - n_lo**2)
    u_lo = sp.sin(omega_lo * y) * sp.sin(n_lo * x) / (n_lo * omega_lo)
    assert sp.simplify(sp.diff(u_lo, x, 2) + sp.diff(u_lo, y, 2) + k**2 * u_lo) == 0
    assert u_lo.subs(y, 0) == 0
    assert sp.simplify(sp.diff(u_lo, y).subs(y, 0) - sp.sin(n_lo * x) / n_lo) == 0
    # Resonant mode n == k:
    u_eq = y * sp.sin(k * x) / k
    assert sp.simplify(sp.diff(u_eq, x, 2) + sp.diff(u_eq, y, 2) + k**2 * u_eq) == 0
    assert u_eq.subs(y, 0) == 0
    assert sp.simplify(sp.diff(u_eq, y).subs(y, 0) - sp.sin(k * x) / k) == 0

    # C2: log-convexity inequality for a finite set of Fourier modes
    rng = np.random.default_rng(42)
    for _ in range(10):
        ck = rng.normal(size=20)
        T = 1.0
        for t_val in (0.1, 0.3, 0.5, 0.8):
            ks = np.arange(1, 21)
            E0 = float(np.sum(ck**2))
            Et = float(np.sum(ck**2 * np.exp(-2 * ks**2 * t_val)))
            ET = float(np.sum(ck**2 * np.exp(-2 * ks**2 * T)))
            assert Et <= (E0 ** (1 - t_val / T)) * (ET ** (t_val / T)) + 1e-12

    # D1: Wright-Fisher Fokker-Planck equation
    alpha1, alpha2 = sp.symbols("alpha1 alpha2", nonnegative=True)
    p = sp.Function("p")(x, t)
    a_wf = x * (1 - x)
    b_wf = alpha1 - (alpha1 + alpha2) * x
    L_star = sp.expand(sp.Rational(1, 2) * sp.diff(a_wf * p, x, 2) - sp.diff(b_wf * p, x))
    # Coefficient of p_xx, p_x, p
    assert sp.simplify(L_star.coeff(sp.Derivative(p, x, 2)) - sp.Rational(1, 2) * x * (1 - x)) == 0
    coeff_px = sp.simplify(L_star.coeff(sp.Derivative(p, x)))
    expected_px = (1 - alpha1) + (alpha1 + alpha2 - 2) * x
    assert sp.simplify(coeff_px - expected_px) == 0
    # At x = 0: coeff of p_x is 1 - alpha1
    assert coeff_px.subs(x, 0) == 1 - alpha1
    # At x = 1: coeff of p_x is alpha2 - 1
    assert coeff_px.subs(x, 1) == alpha2 - 1
    # Ratio 2b/a = 2*alpha1/x - 2*alpha2/(1-x)
    assert sp.simplify(2 * b_wf / a_wf - (2 * alpha1 / x - 2 * alpha2 / (1 - x))) == 0
    # Pure neutral Wright-Fisher (alpha1=alpha2=0) survival density p = e^{-t}
    p_wf = sp.exp(-t)
    L_star_0 = sp.Rational(1, 2) * sp.diff(a_wf * p_wf, x, 2)
    assert sp.simplify(sp.diff(p_wf, t) - L_star_0) == 0
    # Lamperti transformation: y = arcsin(2x - 1), so x = (1 + sin y)/2, dx/dy = cos(y)/2 = sqrt(x(1-x))
    yy = sp.Symbol("yy", real=True)
    x_lamp = (1 + sp.sin(yy)) / 2
    assert sp.simplify(sp.diff(x_lamp, yy) ** 2 - x_lamp * (1 - x_lamp)) == 0
    # Check Jacobian of (x,t) -> (y,t)
    # In (y,t), (1/2) a(x) p_xx becomes (1/2) p_yy + lower order!
    f = sp.Function("f")(yy)
    g = f.subs(yy, sp.asin(2 * x - 1))
    g_xx = sp.simplify(sp.Rational(1, 2) * x * (1 - x) * sp.diff(g, x, 2))
    g_xx_in_y = sp.simplify(g_xx.subs(x, x_lamp).subs(sp.sqrt(1 - sp.sin(yy) ** 2), sp.cos(yy)))
    # Expected: (1/2) f''(y) + (1/2) tan(y) f'(y)
    # Actually let's check for cos(y) > 0 (y in (-pi/2, pi/2))
    test_val = sp.simplify(
        (g_xx.subs(x, x_lamp) - (sp.Rational(1, 2) * sp.diff(f, yy, 2) + sp.Rational(1, 2) * sp.tan(yy) * sp.diff(f, yy)))
        .subs(yy, sp.Rational(1, 3))
    )
    assert sp.simplify(test_val) == 0

    # D1(1): full first-order coefficient of v(y) = p(x), including B p_x
    B_wf = (1 - alpha1) + (alpha1 + alpha2 - 2) * x
    trial = sp.exp(yy) + yy**3  # 具体的な v(y)
    gt = trial.subs(yy, sp.asin(2 * x - 1))
    first = sp.Rational(1, 2) * a_wf * sp.diff(gt, x, 2) + B_wf * sp.diff(gt, x)
    coef = (alpha2 - alpha1 + (alpha1 + alpha2 - sp.Rational(3, 2)) * sp.sin(yy)) / sp.cos(yy)
    target = sp.diff(trial, yy, 2) / 2 + coef * sp.diff(trial, yy)
    for y_val in (sp.Rational(-6, 5), sp.Rational(1, 3), sp.Rational(7, 5)):
        for al in ((0, 0), (sp.Rational(1, 5), sp.Rational(9, 10)), (2, 3)):
            params = {alpha1: al[0], alpha2: al[1]}
            left = first.subs(params).subs(x, x_lamp.subs(yy, y_val))
            right = target.subs(params).subs(yy, y_val)
            assert abs(sp.N(left - right, 30)) < 1e-20
    assert sp.simplify(coef.subs({alpha1: sp.Rational(3, 4), alpha2: sp.Rational(3, 4)})) == 0


def test_revised_points() -> None:
    x, y, z, t, y1, y2 = sp.symbols("x y z t y1 y2", real=True)

    # A3(1): xi = x+y, eta = x-y gives 4 v_xixi
    V = sp.Function("V")
    u = V(x + y, x - y, z)
    lhs = sp.diff(u, x, 2) + 2 * sp.diff(u, x, y) + sp.diff(u, y, 2)
    w = (x + y) ** 2
    assert sp.diff(w, x, 2) + 2 * sp.diff(w, x, y) + sp.diff(w, y, 2) == 8  # v = xi^2, v_xixi = 2
    for trial in (lambda a, b, c: sp.exp(2 * a + 3 * b + c), lambda a, b, c: a**2 * b + b**3):
        a_, b_, c_ = sp.symbols("a_ b_ c_")
        ut = trial(x + y, x - y, z)
        l = sp.diff(ut, x, 2) + 2 * sp.diff(ut, x, y) + sp.diff(ut, y, 2)
        r = 4 * sp.diff(trial(a_, b_, c_), a_, 2).subs({a_: x + y, b_: x - y, c_: z})
        assert sp.simplify(l - r) == 0
    assert lhs is not None

    # Theorem 2.5, case 1 with a = 1: eta = y - b x, then scaling by sqrt(|D|)
    b, c = sp.symbols("b c", real=True)
    P = sp.Matrix([[1, 0], [-b, 1]])
    Mt = sp.expand(P * sp.Matrix([[1, b], [b, c]]) * P.T)
    assert Mt == sp.Matrix([[1, 0], [0, c - b**2]])
    for bv, cv in ((0, 3), (1, -2)):
        D = bv**2 - cv
        S = sp.diag(1, 1 / sp.sqrt(abs(D)))
        N = S * sp.diag(1, -D) * S.T
        assert N == sp.diag(1, -sp.sign(D))

    # Hyperbolic local form: J on x = x0 is -2 sqrt(D)/a
    a, rD = sp.symbols("a rD", positive=True)
    xi_x, eta_x = -(b + rD) / a, -(b - rD) / a
    assert sp.simplify(xi_x * 1 - 1 * eta_x + 2 * rD / a) == 0
    for r in (xi_x, eta_x):
        assert sp.simplify((a * r**2 + 2 * b * r + c).subs(c, (b**2 - rD**2) / a)) == 0

    # Parabolic condition is not invariant: u_xx = 0, y1 = x, y2 = t + x^2/2
    v = y1**3 * y2**2 + sp.exp(y1 + 2 * y2)
    sub = {y1: x, y2: t + x**2 / 2}
    l = sp.diff(v.subs(sub, simultaneous=True), x, 2)
    r = (sp.diff(v, y1, 2) + 2 * y1 * sp.diff(v, y1, y2) + y1**2 * sp.diff(v, y2, 2) + sp.diff(v, y2)).subs(
        sub, simultaneous=True
    )
    assert sp.simplify(l - r) == 0

    # C2(3): v_n(x,0) has L^2 norm M
    n = 3
    assert sp.integrate((sp.sqrt(2 / sp.pi) * sp.sin(n * x)) ** 2, (x, 0, sp.pi)) == 1


def main() -> None:
    test_discriminant_transform()
    test_constant_canonical_forms()
    test_tricomi()
    test_n_var_inertia()
    test_metric_dependence_diff()
    test_backward_heat_and_hadamard()
    test_kovalevskaya_series()
    test_exercises()
    test_revised_points()
    print("OK: all checks in check_ch02.py passed")


if __name__ == "__main__":
    main()
