"""MB4 第2章「スカラー反応拡散方程式と進行波」の検算スクリプト。

本文・解答の式をそのまま写すのではなく、行列の固有値計算・格子点評価・
ODE数値積分・数値微分・数値積分といった別の方法で各主張を照合する。
不一致があれば AssertionError（非0終了）となる。
"""
import math
import numpy as np


def check_equilibria_and_eigenvalues():
    """(1) 平衡点 (1,0) と (0,0) のヤコビアン固有値を np.linalg.eigvals で照合する。"""
    for c in (0.0, 0.5, 1.0, 1.9, 2.0, 2.5, 3.0, 5.0):
        # f(u) = u(1-u), f'(u) = 1 - 2u
        # (1, 0): f'(1) = -1
        J1 = np.array([[0.0, 1.0], [1.0, -c]])
        ev1 = np.sort(np.linalg.eigvals(J1).real)
        nu_minus = (-c - math.sqrt(c * c + 4.0)) / 2.0
        nu_plus = (-c + math.sqrt(c * c + 4.0)) / 2.0
        assert np.allclose(ev1, [nu_minus, nu_plus], atol=1e-12)
        assert nu_minus < 0.0 < nu_plus  # 常に鞍点

        # (0, 0): f'(0) = 1
        J0 = np.array([[0.0, 1.0], [-1.0, -c]])
        ev0 = np.linalg.eigvals(J0)
        if c >= 2.0:
            disc = math.sqrt(c * c - 4.0)
            s_minus = (-c - disc) / 2.0
            s_plus = (-c + disc) / 2.0
            assert np.allclose(np.max(np.abs(ev0.imag)), 0.0, atol=1e-12)
            assert np.allclose(np.sort(ev0.real), [s_minus, s_plus], atol=1e-12)
            assert s_minus <= s_plus < 0.0
        elif c > 0.0:
            assert np.allclose(ev0.real, [-c / 2.0, -c / 2.0], atol=1e-12)
            imag = math.sqrt(4.0 - c * c) / 2.0
            assert np.allclose(np.sort(ev0.imag), [-imag, imag], atol=1e-12)
        else:
            assert np.allclose(ev0.real, [0.0, 0.0], atol=1e-12)
            assert np.allclose(np.sort(ev0.imag), [-1.0, 1.0], atol=1e-12)

        # (1,0) の不安定固有ベクトルの傾き nu_plus > 0 と (-1, -nu_plus) の確認
        vals, vecs = np.linalg.eig(J1)
        idx = np.argmax(vals.real)
        v_u = vecs[:, idx].real
        v_u = v_u / abs(v_u[0])
        if v_u[0] > 0:
            v_u = -v_u
        assert np.allclose(v_u, [-1.0, -nu_plus], atol=1e-12)


def check_trapping_triangle():
    """(2) 三角形捕捉領域 T_mu = {0<=U<=1, -mu*U<=V<=0} の各辺でベクトル場が内向きか確認する。"""
    u_grid = np.linspace(1e-4, 1.0 - 1e-4, 200)

    # Fisher-KPP: f(u) = u(1-u), r = 1
    for c in (2.0, 2.2, 3.0, 5.0):
        lam_minus = (c - math.sqrt(c * c - 4.0)) / 2.0
        lam_plus = (c + math.sqrt(c * c - 4.0)) / 2.0
        for mu in (lam_minus, c / 2.0, lam_plus):
            # 上辺 V=0, 0<U<1: 外向き法線 (0, 1)
            dot_top = -u_grid * (1.0 - u_grid)
            assert np.all(dot_top < 0.0)

            # 右辺 U=1, -mu<=V<0: 外向き法線 (1, 0)
            v_grid = np.linspace(-mu, -1e-4, 200)
            dot_right = v_grid
            assert np.all(dot_right < 0.0)

            # 斜辺 V=-mu*U, 0<U<1: g(U,V) = -mu*U - V <= 0, 勾配 (-mu, -1)
            V = -mu * u_grid
            U_p = V
            V_p = -c * V - u_grid * (1.0 - u_grid)
            dot_slant = -mu * U_p - V_p
            assert np.all(dot_slant < 0.0), f"failed for c={c}, mu={mu}"

            # 右下隅 (1, -mu) でも斜辺は厳密に内向き、右辺も厳密に内向き
            assert -mu < 0.0
            assert -mu * (-mu) - (c * mu) < 0.0

    # 一般 KPP 型 f(u) = u(1-u)/(1+u) (f'(0)=1, f(u)<=u) と f(u)=u(1-u)(1+0.5u) (b=0.5<=1)
    for f in (lambda u: u * (1.0 - u) / (1.0 + u), lambda u: u * (1.0 - u) * (1.0 + 0.5 * u)):
        assert np.all(f(u_grid) <= u_grid + 1e-14)
        for c in (2.0, 2.5):
            mu = (c - math.sqrt(c * c - 4.0)) / 2.0
            V = -mu * u_grid
            dot_slant = -mu * V - (-c * V - f(u_grid))
            assert np.all(dot_slant < 0.0)

    # b=3 の Hadeler-Rothe 型は KPP 条件を破り、c=2, mu=1 の斜辺で外向きが出る
    b = 3.0
    f_hr = lambda u: u * (1.0 - u) * (1.0 + b * u)
    assert np.any(f_hr(u_grid) > u_grid)
    dot_slant_bad = -1.0 * (-u_grid) - (2.0 * u_grid - f_hr(u_grid))
    assert np.any(dot_slant_bad > 0.0)  # 反例: KPP 条件なしでは捕捉できない


def rk4_step(f_rhs, y, h):
    k1 = f_rhs(y)
    k2 = f_rhs(y + 0.5 * h * k1)
    k3 = f_rhs(y + 0.5 * h * k2)
    k4 = f_rhs(y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_unstable_branch(c, f_react, fp1=-1.0, eps=1e-4, z_max=60.0, h=0.01):
    """(1, 0) の不安定多様体（U<1, V<0 の側）に沿って RK4 で数値積分する。"""
    # (1,0) のヤコビアン [[0, 1], [-fp1, -c]]
    nu_plus = (-c + math.sqrt(c * c - 4.0 * fp1)) / 2.0
    y = np.array([1.0 - eps, -eps * nu_plus])
    rhs = lambda s: np.array([s[1], -c * s[1] - f_react(s[0])])
    n_steps = int(z_max / h)
    u_vals = np.empty(n_steps + 1)
    v_vals = np.empty(n_steps + 1)
    u_vals[0], v_vals[0] = y
    for i in range(n_steps):
        y = rk4_step(rhs, y, h)
        u_vals[i + 1], v_vals[i + 1] = y
        if abs(y[0]) > 5.0 or abs(y[1]) > 5.0:
            return u_vals[: i + 2], v_vals[: i + 2]
    return u_vals, v_vals


def check_phase_plane_shooting():
    """(2') 相平面の数値積分で c<2 なら U<0 を通り、c>=2 なら 0<=U<=1 で単調に (0,0) へ行く。"""
    f_kpp = lambda u: u * (1.0 - u)
    for c in (0.5, 1.0, 1.5, 1.85):
        u_vals, _ = integrate_unstable_branch(c, f_kpp, z_max=60.0, h=0.01)
        assert np.min(u_vals) < -1e-6, f"expected U<0 for c={c}, got min={np.min(u_vals)}"

    for c in (2.0, 2.5, 3.0, 5.0):
        u_vals, v_vals = integrate_unstable_branch(c, f_kpp, z_max=140.0, h=0.01)
        assert np.min(u_vals) >= 0.0, f"expected U>=0 for c={c}, got min={np.min(u_vals)}"
        assert np.max(v_vals) <= 0.0, f"expected V<=0 for c={c}, got max={np.max(v_vals)}"
        assert u_vals[-1] < 1e-4 and abs(v_vals[-1]) < 1e-4, f"c={c}: end=({u_vals[-1]}, {v_vals[-1]})"

        # c>2 では常に V >= -lambda_- * U を満たす（捕捉領域 T_{lambda_-}）
        lam_minus = (c - math.sqrt(c * c - 4.0)) / 2.0
        assert np.all(v_vals >= -lam_minus * u_vals - 1e-6)


def check_bistable_exact_and_sign():
    """(4) 双安定型の厳密解の残差（数値微分）と、速度の符号＝∫f の符号を確かめる。"""
    z = np.linspace(-8.0, 8.0, 801)
    hz = 1e-4
    for a in (0.1, 0.25, 0.5, 0.75, 0.9):
        kappa = 1.0 / math.sqrt(2.0)
        c = (1.0 - 2.0 * a) / math.sqrt(2.0)
        U_fn = lambda s: 1.0 / (1.0 + np.exp(kappa * s))
        U = U_fn(z)
        # 4次中心差分で独立に微分
        Up = (-U_fn(z + 2 * hz) + 8 * U_fn(z + hz) - 8 * U_fn(z - hz) + U_fn(z - 2 * hz)) / (12 * hz)
        Upp = (
            -U_fn(z + 2 * hz) + 16 * U_fn(z + hz) - 30 * U_fn(z)
            + 16 * U_fn(z - hz) - U_fn(z - 2 * hz)
        ) / (12 * hz * hz)
        f_val = U * (1.0 - U) * (U - a)
        residual = Upp + c * Up + f_val
        assert np.max(np.abs(residual)) < 1e-7, f"residual too large for a={a}: {np.max(np.abs(residual))}"

        # 積分恒等式 c * ∫(U')^2 dz = ∫_0^1 f(u) du（数値積分）
        u_int = np.linspace(0.0, 1.0, 10001)
        int_f = np.trapz(u_int * (1.0 - u_int) * (u_int - a), u_int)
        assert math.isclose(int_f, (1.0 - 2.0 * a) / 12.0, abs_tol=1e-9)

        zz = np.linspace(-40.0, 40.0, 16001)
        Up_wide = -kappa * U_fn(zz) * (1.0 - U_fn(zz))
        int_up2 = np.trapz(Up_wide * Up_wide, zz)
        assert math.isclose(int_up2, kappa / 6.0, rel_tol=1e-7)
        assert math.isclose(c * int_up2, int_f, abs_tol=1e-9)

        # 次元つき変換の照合
        r, D = 3.0, 2.0
        kappa_dim = math.sqrt(r / (2.0 * D))
        c_dim = math.sqrt(r * D / 2.0) * (1.0 - 2.0 * a)
        assert math.isclose(c_dim, c * math.sqrt(r * D), abs_tol=1e-12)
        assert math.isclose(kappa_dim, kappa * math.sqrt(r / D), abs_tol=1e-12)


def check_hadeler_rothe_and_exercises():
    """(5) Hadeler-Rothe 型 f(u)=u(1-u)(1+bu) と、演習の特殊解・数値を確かめる。"""
    z = np.linspace(-10.0, 10.0, 1001)
    hz = 1e-4
    for b in (0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 10.0):
        kappa = math.sqrt(b / 2.0)
        c = kappa + 1.0 / kappa
        U_fn = lambda s: 1.0 / (1.0 + np.exp(kappa * s))
        U = U_fn(z)
        Up = (-U_fn(z + 2 * hz) + 8 * U_fn(z + hz) - 8 * U_fn(z - hz) + U_fn(z - 2 * hz)) / (12 * hz)
        Upp = (
            -U_fn(z + 2 * hz) + 16 * U_fn(z + hz) - 30 * U_fn(z)
            + 16 * U_fn(z - hz) - U_fn(z - 2 * hz)
        ) / (12 * hz * hz)
        res = Upp + c * Up + U * (1.0 - U) * (1.0 + b * U)
        assert np.max(np.abs(res)) < 1e-6, f"HR residual too large for b={b}: {np.max(np.abs(res))}"
        if b == 2.0:
            assert math.isclose(c, 2.0, abs_tol=1e-12)
            assert math.isclose(kappa, 1.0, abs_tol=1e-12)
        elif b > 2.0:
            assert c > 2.0 and kappa > 1.0
        else:
            assert c > 2.0 and kappa < 1.0

    # Ablowitz-Zeppetella 厳密解（演習用）: Fisher-KPP, c = 5/sqrt(6)
    z = np.linspace(-10.0, 10.0, 1001)
    c_az = 5.0 / math.sqrt(6.0)
    U_az = lambda s: (1.0 + np.exp(s / math.sqrt(6.0))) ** (-2)
    U = U_az(z)
    Up = (-U_az(z + 2 * hz) + 8 * U_az(z + hz) - 8 * U_az(z - hz) + U_az(z - 2 * hz)) / (12 * hz)
    Upp = (
        -U_az(z + 2 * hz) + 16 * U_az(z + hz) - 30 * U_az(z)
        + 16 * U_az(z - hz) - U_az(z - 2 * hz)
    ) / (12 * hz * hz)
    assert np.max(np.abs(Upp + c_az * Up + U * (1.0 - U))) < 1e-7

    # ブラムソンの中点公式の確認: 2 - 3/(2t)
    for t_mid, expected in ((60.0, 1.975), (100.0, 1.985), (140.0, 1.9892857142857143)):
        assert math.isclose(2.0 - 3.0 / (2.0 * t_mid), expected, abs_tol=1e-12)
    # 区間平均値 (m(t2)-m(t1))/(t2-t1)
    for t1, t2, expected in ((40.0, 80.0, 1.9740), (80.0, 120.0, 1.9848), (120.0, 160.0, 1.9892)):
        avg = 2.0 - 1.5 * math.log(t2 / t1) / (t2 - t1)
        assert abs(avg - expected) < 1e-4

    # 裾の分散関係 c(lam) = lam + 1/lam
    for lam, expected in ((0.5, 2.5), (0.25, 4.25), (1.0, 2.0)):
        assert math.isclose(lam + 1.0 / lam, expected, abs_tol=1e-12)

    # b = 8 の Hadeler-Rothe: kappa = 2, c = 5/2
    assert math.isclose(math.sqrt(8.0 / 2.0), 2.0, abs_tol=1e-12)
    assert math.isclose(2.0 + 0.5, 2.5, abs_tol=1e-12)

    # b = 18 の Hadeler-Rothe: kappa = 3, c = 10/3
    assert math.isclose(math.sqrt(18.0 / 2.0), 3.0, abs_tol=1e-12)
    assert math.isclose(3.0 + 1.0 / 3.0, 10.0 / 3.0, abs_tol=1e-12)

    # 例題用: D=0.5, r=2 のとき c* = 2*sqrt(rD) = 2, 空間尺度 sqrt(D/r) = 0.5, 時間尺度 1/r = 0.5
    assert math.isclose(2.0 * math.sqrt(0.5 * 2.0), 2.0, abs_tol=1e-12)
    assert math.isclose(math.sqrt(0.5 / 2.0), 0.5, abs_tol=1e-12)

    # 例題 2.1: D=4, r=1 のとき x*=2, t*=1, c*=4
    assert math.isclose(math.sqrt(4.0 / 1.0), 2.0, abs_tol=1e-12)
    assert math.isclose(2.0 * math.sqrt(1.0 * 4.0), 4.0, abs_tol=1e-12)

    # 演習 A1: D=0.5, r=2, c=2.5 -> 0.5*lam^2 - 2.5*lam + 2 = 0 の小根は 1
    assert math.isclose(0.5 * 1.0**2 - 2.5 * 1.0 + 2.0, 0.0, abs_tol=1e-12)
    assert math.isclose(0.5 * 4.0**2 - 2.5 * 4.0 + 2.0, 0.0, abs_tol=1e-12)

    # 演習 A3: D=2, r=1, a=1/4,1/2,3/4 -> kappa=1/2, c=1/2,0,-1/2
    for a, c_exp in ((0.25, 0.5), (0.5, 0.0), (0.75, -0.5)):
        assert math.isclose(math.sqrt(1.0 / (2.0 * 2.0)), 0.5, abs_tol=1e-12)
        assert math.isclose(math.sqrt(2.0 / 2.0) * (1.0 - 2.0 * a), c_exp, abs_tol=1e-12)

    # 演習 B1: f(u)=u(1-u)^2 -> f'(0)=1, f'(1)=0, KPP条件成立
    uu = np.linspace(0.0, 1.0, 501)
    assert np.all(uu * (1.0 - uu) ** 2 <= uu + 1e-15)
    ev_b1 = np.sort(np.linalg.eigvals(np.array([[0.0, 1.0], [0.0, -2.5]])).real)
    assert np.allclose(ev_b1, [-2.5, 0.0], atol=1e-12)

    # 演習 B2: lambda_-, lambda_+ for c=5/sqrt(6)
    c_az = 5.0 / math.sqrt(6.0)
    assert math.isclose((c_az - math.sqrt(c_az**2 - 4.0)) / 2.0, 2.0 / math.sqrt(6.0), abs_tol=1e-12)
    assert math.isclose((c_az + math.sqrt(c_az**2 - 4.0)) / 2.0, 3.0 / math.sqrt(6.0), abs_tol=1e-12)

    # 演習 C1: delta=a のとき f(u)=u^2(1-u), c=1/sqrt(2), int_0^1 f = 1/12
    assert math.isclose(np.trapz(uu**2 * (1.0 - uu), uu), 1.0 / 12.0, abs_tol=1e-6)
    zz = np.linspace(-40.0, 40.0, 16001)
    U_c1 = 1.0 / (1.0 + np.exp(zz / math.sqrt(2.0)))
    Up_c1 = -U_c1 * (1.0 - U_c1) / math.sqrt(2.0)
    assert math.isclose(np.trapz(Up_c1**2, zz) / math.sqrt(2.0), 1.0 / 12.0, rel_tol=1e-6)

    # 演習 C2: b=8, c=2.5, lam_-=0.5 -> 斜辺の g4' = U^2(7-8U) > 0 on (0, 7/8)
    u_pos = np.linspace(0.01, 0.86, 100)
    g4p = -0.5 * (-0.5 * u_pos) - (-2.5 * (-0.5 * u_pos) - u_pos * (1.0 - u_pos) * (1.0 + 8.0 * u_pos))
    assert np.allclose(g4p, u_pos**2 * (7.0 - 8.0 * u_pos), atol=1e-12)
    assert np.all(g4p > 0.0)


def check_review_fixes():
    """解答の途中式、厳密波と斜辺の位置関係、先端の減衰、c=1 のエネルギーを別の方法で照合する。"""
    u = np.linspace(0.0, 1.0, 20001)
    for a, d in ((0.25, 0.0), (0.3, 0.2), (0.7, -0.1)):
        k = a - d
        num = np.trapz(u * (1.0 - u) * (u - k), u)
        anti = -0.25 + (1.0 + k) / 3.0 - k / 2.0  # 解答 C1(1) の途中式
        assert math.isclose(num, anti, abs_tol=1e-8)
        assert math.isclose(anti, (1.0 - 2.0 * a + 2.0 * d) / 12.0, abs_tol=1e-14)

    # b=8 の厳密波 V=-2U(1-U) は U=3/4 で斜辺 V=-U/2 を横切る
    V = lambda s: -2.0 * s * (1.0 - s)
    assert math.isclose(V(0.9), -0.18, abs_tol=1e-14) and V(0.9) > -0.45
    assert math.isclose(V(0.75), -0.375, abs_tol=1e-14) and V(0.5) < -0.25

    # c>2: W=-U'/U は lambda_- へ、U*exp(lambda_- z) は正の値へ近づく
    f_kpp = lambda s: s * (1.0 - s)
    h = 0.01
    for c in (2.5, 3.0, 5.0):
        lam = (c - math.sqrt(c * c - 4.0)) / 2.0
        U, Vv = integrate_unstable_branch(c, f_kpp, z_max=160.0, h=h)
        W = -Vv / U
        assert np.all(W > 0.0) and np.all(W <= lam + 1e-7)
        assert abs(W[-1] - lam) < 1e-6
        z = h * np.arange(len(U))
        A = U * np.exp(lam * z)
        assert A[-1] > 0.0 and abs(A[-1] / A[-1001] - 1.0) < 1e-5

    # c=1: E は増えず 1/6 未満、-1/2<U<1、V^2<1/3、(0,0) へ収束
    U, Vv = integrate_unstable_branch(1.0, f_kpp, z_max=80.0, h=h)
    E = Vv**2 / 2.0 + U**2 / 2.0 - U**3 / 3.0
    assert np.all(np.diff(E) <= 1e-12) and np.all(E < 1.0 / 6.0)
    assert -0.5 < U.min() < 0.0 and U.max() < 1.0 and np.max(Vv**2) < 1.0 / 3.0
    assert math.hypot(U[-1], Vv[-1]) < 1e-8

    # 反例（パルス）: F(u_*)=0 となる u_* が (a,1) にあり F(1)>0
    for a in (0.1, 0.25, 0.4):
        F = lambda s: -a * s**2 / 2.0 + (1.0 + a) * s**3 / 3.0 - s**4 / 4.0
        lo, hi = a, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if F(mid) < 0.0 else (lo, mid)
        assert a < lo < 1.0 and F(1.0) > 0.0 and lo * (1.0 - lo) * (lo - a) > 0.0


if __name__ == "__main__":
    check_equilibria_and_eigenvalues()
    check_trapping_triangle()
    check_phase_plane_shooting()
    check_bistable_exact_and_sign()
    check_hadeler_rothe_and_exercises()
    check_review_fixes()
    print("PASS: eigenvalues, trapping triangle, shooting, bistable exact+sign, Hadeler-Rothe, AZ exact, exercises")
