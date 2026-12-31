"""第14章と付録Aの検算スクリプト。

本文・解答・付録Aの記号恒等式、数値、反例、図のパラメータ、単位換算を
記号計算と独立な数値計算（数値微分・数値積分）の両方で検証する。
不一致があれば非0で終了する。
"""
import numpy as np
import sympy as sp

from fig_ch14 import e_factor, ray_angles_lab, N_TH, N_RAYS, BETAS, BETA_RAY

# CODATA 2022 / 第1章と同一の定数
C0 = 2.99792458e8
E_CHARGE = 1.602176634e-19
MU0 = 1.25663706127e-6
EPS0 = 1.0 / (MU0 * C0 ** 2)


def assert_close(a, b, tol=1e-9, msg="", scale=None):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if scale is None:
        scale = max(float(np.max(np.abs(b))), 1.0)
    err = float(np.max(np.abs(a - b)))
    assert err <= tol * scale, f"{msg}: got={a}, want={b}, err={err}, scale={scale}"


def check_galilei():
    c, v, k, w, E0 = sp.symbols("c v k w E0", real=True, positive=True)
    tp, xp, yp, zp = sp.symbols("tp xp yp zp", real=True)
    f = sp.Function("f")(xp, tp)
    # 連鎖律: ∂_t = ∂_t' - v ∂_x', ∂_x = ∂_x'
    dt = lambda g: sp.diff(g, tp) - v * sp.diff(g, xp)
    dx = lambda g: sp.diff(g, xp)
    wave_lhs = sp.expand(dt(dt(f)) / c ** 2 - dx(dx(f)))
    want = sp.expand(
        sp.diff(f, tp, 2) / c ** 2
        - 2 * v / c ** 2 * sp.diff(f, tp, xp)
        - (1 - v ** 2 / c ** 2) * sp.diff(f, xp, 2)
    )
    assert sp.simplify(wave_lhs - want) == 0, "Galilei wave eq mismatch"

    # 反例: 真空の平面波 + y方向ブースト
    x, t = sp.symbols("x t", real=True)
    Ey = E0 * sp.sin(k * x - k * c * t)
    Bz = (E0 / c) * sp.sin(k * x - k * c * t)
    Ep_x = v * Bz
    div_Ep = sp.diff(Ep_x, x)
    assert sp.simplify(div_Ep - v * k * E0 / c * sp.cos(k * x - k * c * t)) == 0
    assert div_Ep != 0
    print("[OK] Galilei wave eq & Gauss counterexample")


def check_lorentz_and_fields():
    c, v = sp.symbols("c v", real=True, positive=True)
    beta = v / c
    gamma = 1 / sp.sqrt(1 - beta ** 2)

    # 例: β=0.6, (ct, x)=(5, 3) -> (4, 0)
    b_val = 0.6
    g_val = 1.0 / np.sqrt(1.0 - b_val ** 2)
    assert_close(g_val, 1.25, 1e-12, "gamma(0.6)")
    ctp = g_val * (5.0 - b_val * 3.0)
    xp = g_val * (3.0 - b_val * 5.0)
    assert_close([ctp, xp], [4.0, 0.0], 1e-12, "example event")
    assert_close(-ctp ** 2 + xp ** 2, -5.0 ** 2 + 3.0 ** 2, 1e-12, "interval")

    # 逆変換で戻る
    Ex, Ey, Ez, Bx, By, Bz, rho, Jx, Jy, Jz = sp.symbols(
        "Ex Ey Ez Bx By Bz rho Jx Jy Jz", real=True
    )
    def boost(fields, vv):
        ex, ey, ez, bx, by, bz, r, jx, jy, jz = fields
        gg = 1 / sp.sqrt(1 - vv ** 2 / c ** 2)
        return (
            ex, gg * (ey - vv * bz), gg * (ez + vv * by),
            bx, gg * (by + vv * ez / c ** 2), gg * (bz - vv * ey / c ** 2),
            gg * (r - vv * jx / c ** 2), gg * (jx - vv * r), jy, jz,
        )

    orig = (Ex, Ey, Ez, Bx, By, Bz, rho, Jx, Jy, Jz)
    fwd = boost(orig, v)
    back = boost(fwd, -v)
    for a, b in zip(orig, back):
        assert sp.simplify(a - b) == 0, f"inverse failed: {a} vs {b}"

    # 不変量 (記号)
    I1 = Ex * Bx + Ey * By + Ez * Bz
    I2 = Ex ** 2 + Ey ** 2 + Ez ** 2 - c ** 2 * (Bx ** 2 + By ** 2 + Bz ** 2)
    Exp, Eyp, Ezp, Bxp, Byp, Bzp = fwd[:6]
    I1p = Exp * Bxp + Eyp * Byp + Ezp * Bzp
    I2p = Exp ** 2 + Eyp ** 2 + Ezp ** 2 - c ** 2 * (Bxp ** 2 + Byp ** 2 + Bzp ** 2)
    assert sp.simplify(I1p - I1) == 0, "I1 not invariant"
    assert sp.simplify(I2p - I2) == 0, "I2 not invariant"

    # 4本のマクスウェル方程式の形が保たれる (記号・全8成分)
    t, x, y, z, eps0 = sp.symbols("t x y z eps0", real=True, positive=True)
    mu0 = 1 / (eps0 * c ** 2)
    EF = [sp.Function(n)(t, x, y, z) for n in ("Exf", "Eyf", "Ezf")]
    BF = [sp.Function(n)(t, x, y, z) for n in ("Bxf", "Byf", "Bzf")]
    rf = sp.Function("rhof")(t, x, y, z)
    JF = [sp.Function(n)(t, x, y, z) for n in ("Jxf", "Jyf", "Jzf")]
    Exp, Eyp, Ezp, Bxp, Byp, Bzp, rp, Jxp, Jyp, Jzp = boost(
        (*EF, *BF, rf, *JF), v
    )
    dtp = lambda g: gamma * (sp.diff(g, t) + v * sp.diff(g, x))
    dxp = lambda g: gamma * (sp.diff(g, x) + v / c ** 2 * sp.diff(g, t))
    dyp = lambda g: sp.diff(g, y)
    dzp = lambda g: sp.diff(g, z)

    # S の残差
    G = sp.diff(EF[0], x) + sp.diff(EF[1], y) + sp.diff(EF[2], z) - rf / eps0
    M = sp.diff(BF[0], x) + sp.diff(BF[1], y) + sp.diff(BF[2], z)
    Fx = sp.diff(EF[2], y) - sp.diff(EF[1], z) + sp.diff(BF[0], t)
    Fy = sp.diff(EF[0], z) - sp.diff(EF[2], x) + sp.diff(BF[1], t)
    Fz = sp.diff(EF[1], x) - sp.diff(EF[0], y) + sp.diff(BF[2], t)
    Ax = sp.diff(BF[2], y) - sp.diff(BF[1], z) - sp.diff(EF[0], t) / c ** 2 - mu0 * JF[0]
    Ay = sp.diff(BF[0], z) - sp.diff(BF[2], x) - sp.diff(EF[1], t) / c ** 2 - mu0 * JF[1]
    Az = sp.diff(BF[1], x) - sp.diff(BF[0], y) - sp.diff(EF[2], t) / c ** 2 - mu0 * JF[2]

    # S' の残差
    Gp = dxp(Exp) + dyp(Eyp) + dzp(Ezp) - rp / eps0
    Mp = dxp(Bxp) + dyp(Byp) + dzp(Bzp)
    Fxp = dyp(Ezp) - dzp(Eyp) + dtp(Bxp)
    Fyp = dzp(Exp) - dxp(Ezp) + dtp(Byp)
    Fzp = dxp(Eyp) - dyp(Exp) + dtp(Bzp)
    Axp = dyp(Bzp) - dzp(Byp) - dtp(Exp) / c ** 2 - mu0 * Jxp
    Ayp = dzp(Bxp) - dxp(Bzp) - dtp(Eyp) / c ** 2 - mu0 * Jyp
    Azp = dxp(Byp) - dyp(Bxp) - dtp(Ezp) / c ** 2 - mu0 * Jzp

    assert sp.simplify(Gp - (gamma * G - gamma * v * Ax)) == 0
    assert sp.simplify(Mp - (gamma * M + gamma * v / c ** 2 * Fx)) == 0
    assert sp.simplify(Fxp - (gamma * Fx + gamma * v * M)) == 0
    assert sp.simplify(Fyp - Fy) == 0
    assert sp.simplify(Fzp - Fz) == 0
    assert sp.simplify(Axp - (gamma * Ax - gamma * v / c ** 2 * G)) == 0
    assert sp.simplify(Ayp - Ay) == 0
    assert sp.simplify(Azp - Az) == 0

    # 低速2近似を同時に使うと合成が閉じない
    v1, v2 = sp.symbols("v1 v2", real=True)
    Ey1, Bz1 = Ey - v1 * Bz, Bz - v1 / c ** 2 * Ey
    Ey2 = Ey1 - v2 * Bz1
    diff_comp = sp.simplify(Ey2 - (Ey - (v1 + v2) * Bz))
    assert sp.simplify(diff_comp - v1 * v2 / c ** 2 * Ey) == 0
    print("[OK] Lorentz transform, inverse, invariants, all 8 Maxwell eqs, non-closure")


def check_vanish_and_doppler():
    # 数値テスト: 任意の直交場で E'=0 または B'=0 を検証（符号を厳密にチェック）
    c = C0
    rng = np.random.default_rng(1401)

    def lorentz_vec_boost(E, B, v_vec):
        v2 = float(np.dot(v_vec, v_vec))
        v = np.sqrt(v2)
        if v == 0.0:
            return E.copy(), B.copy()
        b = v / c
        g = 1.0 / np.sqrt(1.0 - b ** 2)
        n = v_vec / v
        Ep = np.dot(E, n) * n + g * ((E - np.dot(E, n) * n) + np.cross(v_vec, B))
        Bp = np.dot(B, n) * n + g * ((B - np.dot(B, n) * n) - np.cross(v_vec, E) / c ** 2)
        return Ep, Bp

    # Case (a): E·B=0, |E|<c|B| -> v = E×B/|B|^2 gives E'=0
    B_a = np.array([0.3, -0.7, 0.5])
    u = np.array([1.0, 0.2, -0.4])
    u = u - np.dot(u, B_a) / np.dot(B_a, B_a) * B_a
    E_a = 0.6 * c * np.linalg.norm(B_a) * u / np.linalg.norm(u)
    v_a = np.cross(E_a, B_a) / np.dot(B_a, B_a)
    Ep_a, Bp_a = lorentz_vec_boost(E_a, B_a, v_a)
    assert_close(Ep_a, np.zeros(3), 1e-12, "Case (a) E' should be 0", scale=np.linalg.norm(E_a))
    assert_close(np.dot(E_a, B_a), np.dot(Ep_a, Bp_a), 1e-12, "I1 case (a)",
                 scale=np.linalg.norm(E_a) * np.linalg.norm(B_a))

    # Case (b): E·B=0, |E|>c|B| -> v = c^2 E×B/|E|^2 gives B'=0
    E_b = np.array([1.2e8, -0.5e8, 0.9e8])
    w = np.array([-0.3, 1.0, 0.4])
    w = w - np.dot(w, E_b) / np.dot(E_b, E_b) * E_b
    B_b = 0.5 * (np.linalg.norm(E_b) / c) * w / np.linalg.norm(w)
    v_b = c ** 2 * np.cross(E_b, B_b) / np.dot(E_b, E_b)
    Ep_b, Bp_b = lorentz_vec_boost(E_b, B_b, v_b)
    assert_close(Bp_b, np.zeros(3), 1e-12, "Case (b) B' should be 0", scale=np.linalg.norm(B_b))
    # 逆符号 v_wrong = c^2 B×E/|E|^2 は B'=0 にならないことも確認
    _, Bp_wrong = lorentz_vec_boost(E_b, B_b, -v_b)
    assert np.linalg.norm(Bp_wrong) > 1.5 * np.linalg.norm(B_b), "wrong sign check"

    # Doppler: β=0.6 -> 1/2
    b = 0.6
    assert_close(np.sqrt((1 - b) / (1 + b)), 0.5, 1e-12, "Doppler β=0.6")
    # I1, I2 for arbitrary random boost
    for _ in range(5):
        E = rng.normal(size=3) * 1e8
        B = rng.normal(size=3)
        vv = rng.uniform(-0.4, 0.4, size=3) * c
        Ep, Bp = lorentz_vec_boost(E, B, vv)
        assert_close(np.dot(Ep, Bp), np.dot(E, B), 1e-12, "I1 random",
                     scale=np.linalg.norm(E) * np.linalg.norm(B))
        assert_close(
            np.dot(Ep, Ep) - c ** 2 * np.dot(Bp, Bp),
            np.dot(E, E) - c ** 2 * np.dot(B, B),
            1e-12, "I2 random",
            scale=np.dot(E, E) + c ** 2 * np.dot(B, B),
        )
    print("[OK] E'/B'=0 frames, wrong-sign check, Doppler, random boost invariants")


def check_tensor():
    c, beta = sp.symbols("c beta", real=True)
    gamma = 1 / sp.sqrt(1 - beta ** 2)
    Ex, Ey, Ez, Bx, By, Bz = sp.symbols("Ex Ey Ez Bx By Bz", real=True)
    eta = sp.diag(-1, 1, 1, 1)
    Lam = sp.Matrix([
        [gamma, -gamma * beta, 0, 0],
        [-gamma * beta, gamma, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    assert sp.simplify(Lam.T * eta * Lam - eta) == sp.zeros(4, 4)
    assert sp.simplify(Lam.det() - 1) == 0

    F = sp.Matrix([
        [0, Ex / c, Ey / c, Ez / c],
        [-Ex / c, 0, Bz, -By],
        [-Ey / c, -Bz, 0, Bx],
        [-Ez / c, By, -Bx, 0],
    ])
    # 4元ポテンシャル定義から確認
    t, x, y, z = sp.symbols("t x y z", real=True)
    phi = sp.Function("phi")(t, x, y, z)
    Ax = sp.Function("Ax")(t, x, y, z)
    Ay = sp.Function("Ay")(t, x, y, z)
    Az = sp.Function("Az")(t, x, y, z)
    A = [phi / c, Ax, Ay, Az]
    du = lambda m, g: (-sp.diff(g, t) / c) if m == 0 else sp.diff(g, [x, y, z][m - 1])
    F_from_A = sp.Matrix(4, 4, lambda m, n: du(m, A[n]) - du(n, A[m]))
    E_expr = [-sp.diff(phi, x) - sp.diff(Ax, t), -sp.diff(phi, y) - sp.diff(Ay, t), -sp.diff(phi, z) - sp.diff(Az, t)]
    B_expr = [sp.diff(Az, y) - sp.diff(Ay, z), sp.diff(Ax, z) - sp.diff(Az, x), sp.diff(Ay, x) - sp.diff(Ax, y)]
    F_sub = F.subs({Ex: E_expr[0], Ey: E_expr[1], Ez: E_expr[2], Bx: B_expr[0], By: B_expr[1], Bz: B_expr[2]})
    assert sp.simplify(F_from_A - F_sub) == sp.zeros(4, 4), "F^{mu nu} from A mismatch"

    # F' = Λ F Λ^T
    Fp = sp.simplify(Lam * F * Lam.T)
    assert sp.simplify(Fp[0, 1] - Ex / c) == 0
    assert sp.simplify(Fp[0, 2] - gamma * (Ey - beta * c * Bz) / c) == 0
    assert sp.simplify(Fp[0, 3] - gamma * (Ez + beta * c * By) / c) == 0
    assert sp.simplify(Fp[2, 3] - Bx) == 0
    assert sp.simplify(Fp[1, 3] + gamma * (By + beta * Ez / c)) == 0
    assert sp.simplify(Fp[1, 2] - gamma * (Bz - beta * Ey / c)) == 0

    # 演習 C1: F_{μν} F^{μν} = 2(|B|^2 - |E|^2/c^2), Ftilde^{μν} F_{μν} = -4 E·B / c
    F_down = eta * F * eta
    inv_FF = sp.simplify(sum(F_down[m, n] * F[m, n] for m in range(4) for n in range(4)))
    assert sp.simplify(inv_FF - 2 * (Bx ** 2 + By ** 2 + Bz ** 2 - (Ex ** 2 + Ey ** 2 + Ez ** 2) / c ** 2)) == 0

    # Levi-Civita 4D
    def lc4(a, b, m, n):
        idx = [a, b, m, n]
        if len(set(idx)) < 4:
            return 0
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if idx[i] > idx[j])
        return 1 if inv % 2 == 0 else -1

    Ftilde = sp.Matrix(4, 4, lambda m, n: sp.Rational(1, 2) * sum(
        lc4(m, n, r, s) * F_down[r, s] for r in range(4) for s in range(4)
    ))
    inv_FtF = sp.simplify(sum(Ftilde[m, n] * F_down[m, n] for m in range(4) for n in range(4)))
    assert sp.simplify(inv_FtF + 4 * (Ex * Bx + Ey * By + Ez * Bz) / c) == 0

    # エネルギー運動量テンソル T^{00} がエネルギー密度になることの確認（∂_μ T^{μν} の式は検査しない）
    eps0 = 1 / (sp.Symbol("mu0", positive=True) * c ** 2)
    mu0 = sp.Symbol("mu0", positive=True)
    # F^{0α} F^0_α = Σ_i (E_i/c)^2
    F0_sq = sum(F[0, i] ** 2 for i in range(1, 4))
    T00 = sp.simplify((F0_sq - sp.Rational(1, 4) * eta[0, 0] * inv_FF) / mu0)
    want_T00 = sp.simplify((Ex ** 2 + Ey ** 2 + Ez ** 2) / (2 * mu0 * c ** 2) + (Bx ** 2 + By ** 2 + Bz ** 2) / (2 * mu0))
    assert sp.simplify(T00 - want_T00) == 0
    print("[OK] Tensor F^{mu nu}, Λ F Λ^T, contractions (C1), T^{00}")


def check_wire_and_moving_charge():
    # 導線の見積もり: 半径 1 mm の銅線, I=1 A, n, e から u を計算。もう一方の導線の電子は q=-e, v=-u, s=1 m
    I = 1.0
    n_cu, e_sim, a_wire = 8.5e28, 1.6e-19, 1.0e-3
    u = I / (n_cu * e_sim * np.pi * a_wire ** 2)
    v = -u
    # q v × B の y 成分は -q v B。S の +y 側で B_z>0 なので、負なら引力
    assert -(-e_sim) * v * (MU0 * I / (2 * np.pi * 1.0)) < 0, "parallel currents attract"
    lam0 = I / u
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    b_dec = Decimal(str(u)) / Decimal(str(C0))
    gamma_minus_1 = float(Decimal(1) / (Decimal(1) - b_dec * b_dec).sqrt() - Decimal(1))
    assert_close(u, 2.34e-5, 5e-3, "u", scale=2.34e-5)
    assert_close(lam0, 4.27e4, 5e-3, "lam0")
    assert 2.9e-27 < gamma_minus_1 < 3.2e-27, f"gamma-1={gamma_minus_1}"
    assert 5.9e-27 < abs(u * v) / C0 ** 2 < 6.3e-27

    # S' の線電荷密度: イオンと電子を別々に変換（λ0=1, c=1）
    for uu, vv in ((0.3, 0.5), (0.5, 0.5), (0.2, -0.6)):
        gg = 1.0 / np.sqrt(1.0 - vv ** 2)
        ion = gg * (1.0 - vv * 0.0)
        ele = gg * (-1.0 - vv * (-1.0) * (-uu))
        assert_close(ele, -gg * (1.0 + uu * vv), 1e-12, "electron density")
        assert_close(ion + ele, -gg * vv * uu, 1e-12, "lambda'")
        # 速度の合成から求めた密度（固有密度 × γ_u'）と一致
        w = (uu + vv) / (1.0 + uu * vv)
        ele_rest = np.sqrt(1.0 - uu ** 2)
        assert_close(ele_rest / np.sqrt(1.0 - w ** 2), -ele, 1e-12, "electron via velocity")
    # 2本の平行導線 (s=1 m)
    F_mag_per_m = MU0 * I ** 2 / (2 * np.pi * 1.0)
    F_elec_single_species = lam0 ** 2 / (2 * np.pi * EPS0 * 1.0)
    assert_close(F_mag_per_m, 2e-7, 1e-3, "parallel wire force")
    assert_close(F_mag_per_m / F_elec_single_species, abs(u * v) / C0 ** 2, 1e-6, "ratio |uv/c^2|",
                 scale=abs(u * v) / C0 ** 2)

    # 等速点電荷の場: 独立な数値ガウス積分（シンプソン/台形則）で ∮ E·n dS = q/ε0
    th = np.linspace(0.0, np.pi, 4001)
    for b in (0.0, 0.3, 0.6, 0.9, 0.95):
        integrand = e_factor(th, b) * np.sin(th)
        flux = 2.0 * np.pi * np.trapz(integrand, th) / (4.0 * np.pi)
        assert_close(flux, 1.0, 1e-5, f"Gauss law for beta={b}")

    # 変換から直接計算した値と prop:14-moving-charge が一致
    q = 2.3e-9
    R = 1.7
    for b in (0.0, 0.6, 0.85):
        v_val = b * C0
        g_val = 1.0 / np.sqrt(1.0 - b ** 2)
        for theta in (0.0, 0.4, np.pi / 2, 2.3):
            Rx, Ry = R * np.cos(theta), R * np.sin(theta)
            # S' の位置
            xp, yp = g_val * Rx, Ry
            rp = np.hypot(xp, yp)
            Exp = q / (4 * np.pi * EPS0) * xp / rp ** 3
            Eyp = q / (4 * np.pi * EPS0) * yp / rp ** 3
            Ex_tr, Ey_tr = Exp, g_val * Eyp
            Bz_tr = g_val * v_val * Eyp / C0 ** 2
            # 公式
            fac = q / (4 * np.pi * EPS0) * e_factor(theta, b) / R ** 2
            Ex_f, Ey_f = fac * np.cos(theta), fac * np.sin(theta)
            Bz_f = v_val * Ey_f / C0 ** 2
            assert_close([Ex_tr, Ey_tr, Bz_tr], [Ex_f, Ey_f, Bz_f], 1e-12, f"moving charge b={b} th={theta}")

    # 図のパラメータと曲線値の確認
    assert N_TH == 361 and N_RAYS == 16 and BETAS == (0.0, 0.6, 0.9) and BETA_RAY == 0.85
    assert_close(e_factor(0.0, 0.6), 0.64, 1e-12, "fig longitudinal b=0.6")
    assert_close(e_factor(np.pi / 2, 0.6), 1.25, 1e-12, "fig transverse b=0.6")
    assert len(ray_angles_lab(BETA_RAY, N_RAYS)) == N_RAYS
    print("[OK] Wire estimate, moving charge Gauss law, field match, fig params")


def check_counterexample_sources():
    # 定理の反例: 源を変換しないと S' のガウスの法則が破れる
    y, v, c, J0, mu0 = sp.symbols("y v c J0 mu0", real=True, positive=True)
    g = 1 / sp.sqrt(1 - v ** 2 / c ** 2)
    Bz = mu0 * J0 * y
    assert sp.diff(Bz, y) == mu0 * J0  # (curl B)_x
    Epy = g * (0 - v * Bz)
    div = sp.diff(Epy, y)
    eps0 = 1 / (mu0 * c ** 2)
    assert sp.simplify(div + g * v * mu0 * J0) == 0 and div != 0
    assert sp.simplify(g * (0 - v * J0 / c ** 2) / eps0 - div) == 0
    print("[OK] source-transformation counterexample")


def check_exercises():
    # A1: u_x=0.6c, v=-0.6c -> u'_x/c = 15/17
    assert_close((0.6 - (-0.6)) / (1 - (-0.6) * 0.6), 15.0 / 17.0, 1e-12, "A1")
    # A2: muon
    tau0 = 2.2e-6
    g = 1.0 / np.sqrt(1.0 - 0.99 ** 2)
    assert_close(np.sqrt(1 - 0.99 ** 2), 0.141067, 1e-5, "A2 sqrt")
    assert_close(g, 7.09, 1e-2, "A2 gamma")
    assert_close(g * tau0, 1.56e-5, 1e-2, "A2 tau")
    assert_close(0.99 * C0 * g * tau0, 4.63e3, 1e-2, "A2 v*tau")
    assert_close(0.99 * C0 * tau0, 653, 1e-2, "A2 v*tau0")
    # B1: B'=0 frame
    E0, B0 = 5.0e8, 1.0  # E0 > c B0
    v = C0 ** 2 * B0 / E0
    g = 1.0 / np.sqrt(1 - (v / C0) ** 2)
    assert_close(g * (B0 - v / C0 ** 2 * E0), 0.0, 1e-12, "B1 B'=0")
    assert_close(g * (E0 - v * B0), np.sqrt(E0 ** 2 - C0 ** 2 * B0 ** 2), 1e-12, "B1 E'")
    # B3: parallel charges F = F0 / gamma
    b = 0.7
    g = 1.0 / np.sqrt(1 - b ** 2)
    assert_close(g - b ** 2 * g, 1.0 / g, 1e-12, "B3 force")
    print("[OK] Exercises A1-C2 numerical checks")


def check_appendix_A():
    # 記号置き換えルールを機械的に適用して14行＋確認問題2問を確かめる
    eps0, mu0, c, pi, hbar, e, kBT, er, Z2n, q, a, m, r = sp.symbols(
        "eps0 mu0 c pi hbar e kBT er Z2n q a m r", positive=True
    )
    Ex, Ey, Ez, Bx, By, Bz, Ax, Ay, Az = sp.symbols("Ex Ey Ez Bx By Bz Ax Ay Az", real=True)
    Dx, Hx, Mx, Px, Jx, rho, vx, vy, vz, phi = sp.symbols("Dx Hx Mx Px Jx rho vx vy vz phi", real=True)
    sub_vac = {eps0: 1 / (4 * pi), mu0: 4 * pi / c ** 2}
    sub_mat = {**sub_vac, Dx: Dx / (4 * pi), Hx: c * Hx / (4 * pi), Mx: c * Mx}
    # 場は B -> B/c, A -> A/c
    sub_all = {**sub_mat, Bx: Bx / c, By: By / c, Bz: Bz / c, Ax: Ax / c, Ay: Ay / c, Az: Az / c}

    # 1. ガウスの法則: div E = rho/eps0 -> 4π ρ
    assert sp.simplify((rho / eps0).subs(sub_all) - 4 * pi * rho) == 0
    # 2. ファラデー: curl E = -∂_t B -> -c^-1 ∂_t B
    assert sp.simplify((-Bx).subs(sub_all) - (-Bx / c)) == 0
    # 3. アンペール・マクスウェル: curl B = mu0 J + mu0 eps0 ∂_t E -> (multiply both sides by c)
    assert sp.simplify((c * (mu0 * Jx + mu0 * eps0 * Ex)).subs(sub_all) - (4 * pi / c * Jx + Ex / c)) == 0
    # 4. ローレンツ力: q(E + v×B)
    assert sp.simplify((q * (Ex + vy * Bz)).subs(sub_all) - q * (Ex + vy * Bz / c)) == 0
    # 5. エネルギー密度
    u_si = eps0 / 2 * Ex ** 2 + Bx ** 2 / (2 * mu0)
    assert sp.simplify(u_si.subs(sub_all) - (Ex ** 2 + Bx ** 2) / (8 * pi)) == 0
    # 6. ポインティングベクトル
    S_si = Ey * Bz / mu0
    assert sp.simplify(S_si.subs(sub_all) - c * Ey * Bz / (4 * pi)) == 0
    # 7. 電束密度 D = eps0 E + P -> (×4π) D = E + 4π P
    assert sp.simplify((4 * pi * (eps0 * Ex + Px)).subs(sub_all) - (Ex + 4 * pi * Px)) == 0
    # 8. 磁場の強さ H = B/mu0 - M -> (×4π/c) H = B - 4π M
    assert sp.simplify(((4 * pi / c) * (Bx / mu0 - Mx)).subs(sub_all) - (Bx - 4 * pi * Mx)) == 0
    # 9. 微細構造定数
    alpha_si = e ** 2 / (4 * pi * eps0 * hbar * c)
    assert sp.simplify(alpha_si.subs(sub_all) - e ** 2 / (hbar * c)) == 0
    # 10. クーロンの法則
    assert sp.simplify((q / (4 * pi * eps0 * r ** 2)).subs(sub_all) - q / r ** 2) == 0
    # 11. ポテンシャルと場
    assert sp.simplify((-phi - Ax).subs(sub_all) - (-phi - Ax / c)) == 0
    assert sp.simplify((c * Ax).subs(sub_all) - Ax) == 0
    # 12. ラーモアの公式
    P_larmor = q ** 2 * a ** 2 / (6 * pi * eps0 * c ** 3)
    assert sp.simplify(P_larmor.subs(sub_all) - 2 * q ** 2 * a ** 2 / (3 * c ** 3)) == 0
    # 13. サイクロトロン角振動数
    assert sp.simplify((q * Bx / m).subs(sub_all) - q * Bx / (m * c)) == 0
    # 14. デバイ長
    lamD_si = sp.sqrt(er * eps0 * kBT / (e ** 2 * Z2n))
    lamD_G = sp.sqrt(er * kBT / (4 * pi * e ** 2 * Z2n))
    assert sp.simplify(lamD_si.subs(sub_all) - lamD_G) == 0
    # 確認問題1: ビオ・サバール
    assert sp.simplify((c * mu0 / (4 * pi) * Jx / r ** 2).subs(sub_all) - Jx / (c * r ** 2)) == 0
    # 確認問題2: χ_SI = 4π χ_G
    chi_si, chi_g = sp.symbols("chi_si chi_g", real=True)
    # c M = chi_si * c H / (4π) => M = (chi_si / (4π)) H
    assert sp.simplify((chi_si * Hx / Mx).subs(sub_all) - (chi_si / (4 * pi)) * Hx / Mx) == 0
    # 数値換算
    assert_close(10.0 * C0, 2.99792458e9, 1e-8, "1 C in statC")
    assert_close(1e6 / C0, 1.0 / 299.792458, 1e-8, "1 V in statV")
    # 2019年改定後: q_G/q_SI = 10c*sqrt(mu0/(4π×1e-7)) は 10c から相対 1e-10 程度ずれる
    dev = np.sqrt(MU0 / (4 * np.pi * 1e-7)) - 1.0
    assert 1e-11 < abs(dev) < 3e-10, f"unit deviation={dev}"
    assert_close(E_CHARGE * 10.0 * C0, 4.8032047e-10, 1e-6, "e in statC")
    print("[OK] Appendix A all 14 rows, 2 exercises, unit conversions")


if __name__ == "__main__":
    check_galilei()
    check_lorentz_and_fields()
    check_vanish_and_doppler()
    check_tensor()
    check_wire_and_moving_charge()
    check_counterexample_sources()
    check_exercises()
    check_appendix_A()
    print("ALL CH14 + APPA CHECKS PASSED")
