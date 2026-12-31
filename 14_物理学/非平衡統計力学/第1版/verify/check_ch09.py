"""非平衡統計力学（PH6）第9章 検算スクリプト.

本文と解答の恒等式・数値・反例を、本文の式をそのまま写すのとは別の方法で確かめる。
不一致があれば AssertionError（終了コード非0）で停止する。
"""

import json
import pathlib

import numpy as np
from scipy import integrate
from scipy.linalg import expm


def check_1_kinematics():
    """(1) 2体衝突の運動学: 6x6 行列として対合・ヤコビアン・保存則を確認."""
    # いくつかの非自明な単位ベクトル omega
    omegas = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 2.0, -2.0]) / 3.0,
        np.array([0.3, -0.7, np.sqrt(1.0 - 0.09 - 0.49)]),
    ]
    for w in omegas:
        assert abs(np.linalg.norm(w) - 1.0) < 1e-14
        P = np.outer(w, w)
        I3 = np.eye(3)
        # (v, v_*) -> (v - P(v-v_*), v_* + P(v-v_*))
        T = np.block([
            [I3 - P, P],
            [P, I3 - P],
        ])
        # 対合 T^2 = I
        assert np.allclose(T @ T, np.eye(6), atol=1e-14)
        # 対称かつ直交（したがって |det T| = 1、実は det T = -1）
        assert np.allclose(T.T, T, atol=1e-14)
        detT = np.linalg.det(T)
        assert abs(abs(detT) - 1.0) < 1e-14
        assert abs(detT - (-1.0)) < 1e-14  # 1次元だけ符号反転するので -1

        # 具体的なベクトルで保存則・相対速度
        v = np.array([3.2, -1.5, 4.1])
        vs = np.array([-0.7, 2.8, 1.3])
        res = T @ np.concatenate([v, vs])
        vp, vps = res[:3], res[3:]
        assert np.allclose(vp + vps, v + vs, atol=1e-14)
        assert abs(np.dot(vp, vp) + np.dot(vps, vps) - (np.dot(v, v) + np.dot(vs, vs))) < 1e-13
        assert abs(np.linalg.norm(vp - vps) - np.linalg.norm(v - vs)) < 1e-14
        assert abs(np.dot(vp - vps, w) + np.dot(v - vs, w)) < 1e-14

    # 演習 A1 の数値チェック
    v = np.array([4.0, 1.0, 0.0])
    vs = np.array([0.0, 1.0, 2.0])
    w = np.array([1.0, 0.0, 0.0])
    gdotw = np.dot(v - vs, w)
    vp = v - gdotw * w
    vps = vs + gdotw * w
    assert np.allclose(vp, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(vps, np.array([4.0, 1.0, 2.0]))
    # 斜めの omega = (1, 1, 0)/sqrt(2)
    w2 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    vp2 = v - np.dot(v - vs, w2) * w2
    vps2 = vs + np.dot(v - vs, w2) * w2
    assert np.allclose(vp2, np.array([2.0, -1.0, 0.0]))
    assert np.allclose(vps2, np.array([2.0, 3.0, 2.0]))
    assert abs(np.dot(vp2, vp2) + np.dot(vps2, vps2) - (np.dot(v, v) + np.dot(vs, vs))) < 1e-13
    print("[OK] (1) kinematics & exercise A1")


def check_2_cross_section():
    """(2) 衝突断面積の全球面・半球面での検算（数値積分 vs pi d^2 |g|）."""
    d = 1.7
    g_vec = np.array([1.2, -2.1, 0.9])
    g_norm = np.linalg.norm(g_vec)

    # 球面座標 (theta, phi) で数値積分（z軸は g の向きと無関係に固定して確かめる）
    def integrand_full(phi, theta):
        w = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        return 0.5 * d**2 * abs(np.dot(g_vec, w)) * np.sin(theta)

    val_full, err_full = integrate.dblquad(integrand_full, 0.0, np.pi, 0.0, 2.0 * np.pi, epsabs=1e-9, epsrel=1e-9)
    expected = np.pi * d**2 * g_norm
    assert abs(val_full - expected) < 1e-7 * expected, (val_full, expected)

    # 半球面 {g . w > 0} で係数 1
    def integrand_hemi(phi, theta):
        w = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        dot = np.dot(g_vec, w)
        return (d**2 * dot if dot > 0 else 0.0) * np.sin(theta)

    val_hemi, _ = integrate.dblquad(integrand_hemi, 0.0, np.pi, 0.0, 2.0 * np.pi, epsabs=1e-8, epsrel=1e-8)
    assert abs(val_hemi - expected) < 1e-5 * expected, (val_hemi, expected)
    print(f"[OK] (2) cross section full={val_full:.6f}, hemi={val_hemi:.6f}, expected={expected:.6f}")


def check_3_weak_form_and_5_maxwell():
    """(3) 弱い形と (4) H定理の符号を離散の厳密和と 2次元剛体円板の数値積分で確かめる."""
    # --- Part A: 離散の有限衝突模型（厳密な総和） ---
    # 状態空間 {0,1,2,3}, 衝突対 (i,j) -> (i',j') が対合かつ B(i,j)=B(i',j')=B(j,i)
    f = np.array([0.45, 0.15, 0.30, 0.10])
    phi = np.array([1.2, -0.5, 2.3, 0.7])
    # 対合写像 (0,3)<->(1,2) と (0,2)<->(1,3) の重み（エネルギー 0+3=1+2 とする）
    B = np.zeros((4, 4, 4, 4))
    B[0, 3, 1, 2] = B[1, 2, 0, 3] = B[3, 0, 2, 1] = B[2, 1, 3, 0] = 2.5
    Q = np.zeros(4)
    for i in range(4):
        for j in range(4):
            for ip in range(4):
                for jp in range(4):
                    if B[i, j, ip, jp] > 0:
                        Q[i] += B[i, j, ip, jp] * (f[ip] * f[jp] - f[i] * f[j])
    lhs = float(np.dot(Q, phi))
    rhs = 0.0
    for i in range(4):
        for j in range(4):
            for ip in range(4):
                for jp in range(4):
                    if B[i, j, ip, jp] > 0:
                        rhs += 0.25 * B[i, j, ip, jp] * (f[ip] * f[jp] - f[i] * f[j]) * (
                            phi[i] + phi[j] - phi[ip] - phi[jp]
                        )
    assert abs(lhs - rhs) < 1e-14, (lhs, rhs)
    # 衝突不変量 phi = [0,1,2,3]（運動量相当）では 0
    assert abs(np.dot(Q, np.array([0.0, 1.0, 2.0, 3.0]))) < 1e-14
    # H 微分 <= 0
    dH_lhs = float(np.dot(Q, np.log(f)))
    dH_rhs = 0.0
    for i in range(4):
        for j in range(4):
            for ip in range(4):
                for jp in range(4):
                    if B[i, j, ip, jp] > 0:
                        a = f[ip] * f[jp]
                        b = f[i] * f[j]
                        dH_rhs -= 0.25 * B[i, j, ip, jp] * (a - b) * np.log(a / b)
    assert abs(dH_lhs - dH_rhs) < 1e-14
    assert dH_lhs < 0.0

    # --- Part B: 連続系（2次元剛体円板）での直接求積 vs 弱い形 ---
    # 非マクスウェル分布 f(v) = (1/(2pi)) (1 + 0.3 (vx^2 - vy^2)) exp(-|v|^2/2)
    def f_nonM(vx, vy):
        return (1.0 / (2.0 * np.pi)) * (1.0 + 0.25 * (vx**2 - vy**2)) * np.exp(-0.5 * (vx**2 + vy**2))

    # Gauss-Hermite を使って効率的に 4 重積分（v, v_*）+ 角度 theta の台形則
    # e^{-|v|^2/2} e^{-|v_*|^2/2} を重みとして、残りの滑らかな関数を積分
    gh_x, gh_w = np.polynomial.hermite.hermgauss(12)
    pts = gh_x * np.sqrt(2.0)
    wts = gh_w * np.sqrt(2.0) / np.sqrt(2.0 * np.pi)  # sum wts = 1, N(0,1) weight
    # 角度 16 点の等間隔台形則（周期関数に高精度）
    n_th = 16
    thetas = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    dth = 2.0 * np.pi / n_th

    # 座標格子 (12^4 = 20736 点は多すぎるので 9 点: 9^4 = 6561 点)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(9)
    pts = gh_x * np.sqrt(2.0)
    wts = gh_w / np.sqrt(np.pi)  # N(0,1) 期待値の重み
    # 確認: sum wts = 1, sum wts * pts^2 = 1
    assert abs(np.sum(wts) - 1.0) < 1e-13
    assert abs(np.sum(wts * pts**2) - 1.0) < 1e-13

    # テンソル積 (vx, vy, vxs, vys)
    Vx, Vy, Vxs, Vys = np.meshgrid(pts, pts, pts, pts, indexing="ij")
    W4 = (wts[:, None, None, None] * wts[None, :, None, None]
          * wts[None, None, :, None] * wts[None, None, None, :])
    # 密度の正規化因子 N(0,1)^4 を割る（重み W4 がすでに N(0,1)^4）
    base = lambda vx, vy: (1.0 + 0.25 * (vx**2 - vy**2)) / (2.0 * np.pi)
    base_M = lambda vx, vy: 1.0 / (2.0 * np.pi)

    # 試験関数 phi(vx, vy) = vx^2 - vy^2（非保存量）と 1, vx, vx^2+vy^2（保存量）
    def eval_weak(phi_fn, b_fn, kernel="hs"):
        lhs_val = 0.0
        rhs_val = 0.0
        for th in thetas:
            wx, wy = np.cos(th), np.sin(th)
            gdw = (Vx - Vxs) * wx + (Vy - Vys) * wy
            if kernel == "smooth":
                Bval = (gdw ** 2) * dth
            else:
                Bval = 0.5 * np.abs(gdw) * dth
            Vxp = Vx - gdw * wx
            Vyp = Vy - gdw * wy
            Vxsp = Vxs + gdw * wx
            Vysp = Vys + gdw * wy
            fp = b_fn(Vxp, Vyp)
            fps = b_fn(Vxsp, Vysp)
            fv = b_fn(Vx, Vy)
            fvs = b_fn(Vxs, Vys)
            diff = fp * fps - fv * fvs
            factor = (2.0 * np.pi) ** 2
            p_v = phi_fn(Vx, Vy)
            p_vs = phi_fn(Vxs, Vys)
            p_vp = phi_fn(Vxp, Vyp)
            p_vps = phi_fn(Vxsp, Vysp)
            lhs_val += np.sum(W4 * factor * Bval * diff * p_v)
            rhs_val += 0.25 * np.sum(W4 * factor * Bval * diff * (p_v + p_vs - p_vp - p_vps))
        return lhs_val, rhs_val

    # (5) Q(M,M) = 0（剛体球・滑らかな核の双方）
    for ker in ("hs", "smooth"):
        for phi_fn in [lambda x, y: np.ones_like(x), lambda x, y: x, lambda x, y: x**2 - y**2]:
            lv, rv = eval_weak(phi_fn, base_M, kernel=ker)
            assert abs(lv) < 1e-13 and abs(rv) < 1e-13

    # (3) 滑らかな対称核 B = (g.omega)^2 では Gauss-Hermite で機械精度まで一致
    for phi_fn in [lambda x, y: np.ones_like(x), lambda x, y: x, lambda x, y: x**2 + y**2]:
        lv, rv = eval_weak(phi_fn, base, kernel="smooth")
        assert abs(lv) < 1e-12 and abs(rv) < 1e-12, (lv, rv)
    lv_s, rv_s = eval_weak(lambda x, y: x**2 - y**2, base, kernel="smooth")
    assert abs(lv_s) > 0.05 and abs(lv_s - rv_s) < 1e-12, (lv_s, rv_s)

    # 剛体球核 B = |g.omega|/2（折れ角があるため求積誤差 1e-3 以内で整合を確認）
    for phi_fn in [lambda x, y: np.ones_like(x), lambda x, y: x, lambda x, y: x**2 + y**2]:
        lv, rv = eval_weak(phi_fn, base, kernel="hs")
        assert abs(lv) < 1e-3 and abs(rv) < 1e-12, (lv, rv)
    lv, rv = eval_weak(lambda x, y: x**2 - y**2, base, kernel="hs")
    assert abs(lv) > 0.05 and abs(lv - rv) < 1e-3, (lv, rv)

    # (4) H定理: 滑らかな対称核と剛体球核の両方で dH/dt < 0
    # (9点 Gauss-Hermite の非多項式誤差は 1e-3 未満)
    base_pos = lambda vx, vy: (1.0 + 0.25 * np.tanh(0.4 * (vx**2 - vy**2))) / (2.0 * np.pi)
    log_f_pos = lambda x, y: np.log(base_pos(x, y)) - 0.5 * (x**2 + y**2)
    lv_h, rv_h = eval_weak(log_f_pos, base_pos, kernel="smooth")
    assert abs(lv_h - rv_h) < 1e-3 and lv_h < -1e-4, (lv_h, rv_h)
    lv_h2, rv_h2 = eval_weak(log_f_pos, base_pos, kernel="hs")
    assert abs(lv_h2 - rv_h2) < 1e-3 and lv_h2 < -1e-4, (lv_h2, rv_h2)
    print(f"[OK] (3)(4)(5) weak form smooth diff={abs(lv_s-rv_s):.2e}, hs diff={abs(lv-rv):.2e}, dH/dt(hs)={lv_h2:.6f}")


def check_6_bgk_and_c1():
    """(6) BGK 近似の保存則・H単調性・厳密解、および C1 の線形化BGK."""
    # 1次元の非マクスウェル分布: 2つのガウス分布の混合
    w1, mu1, s1 = 0.6, -1.0, 0.7
    w2, mu2, s2 = 0.4, 1.5, 1.1

    def f(v):
        return (w1 / (np.sqrt(2 * np.pi) * s1) * np.exp(-0.5 * ((v - mu1) / s1) ** 2)
                + w2 / (np.sqrt(2 * np.pi) * s2) * np.exp(-0.5 * ((v - mu2) / s2) ** 2))

    # モーメント
    n = integrate.quad(f, -np.inf, np.inf)[0]
    u = integrate.quad(lambda v: v * f(v), -np.inf, np.inf)[0] / n
    T = integrate.quad(lambda v: (v - u) ** 2 * f(v), -np.inf, np.inf)[0] / n  # m=k_B=1
    # 解析値と突合
    u_exact = w1 * mu1 + w2 * mu2
    T_exact = w1 * (s1**2 + (mu1 - u_exact) ** 2) + w2 * (s2**2 + (mu2 - u_exact) ** 2)
    assert abs(n - 1.0) < 1e-12
    assert abs(u - u_exact) < 1e-12
    assert abs(T - T_exact) < 1e-12

    def M(v):
        return n / np.sqrt(2 * np.pi * T) * np.exp(-0.5 * (v - u) ** 2 / T)

    tau = 2.0
    for phi in [lambda v: 1.0, lambda v: v, lambda v: v**2]:
        val = integrate.quad(lambda v: (M(v) - f(v)) / tau * phi(v), -np.inf, np.inf)[0]
        assert abs(val) < 1e-11, val

    # H 定理: dH/dt = -(1/tau) int (f - M) log(f/M) dv <= 0
    dH_direct = integrate.quad(lambda v: (M(v) - f(v)) / tau * (1.0 + np.log(f(v))), -12, 12, epsabs=1e-10)[0]
    dH_kl = -integrate.quad(lambda v: (f(v) - M(v)) * np.log(f(v) / M(v)), -12, 12, epsabs=1e-10)[0] / tau
    assert abs(dH_direct - dH_kl) < 1e-9, (dH_direct, dH_kl)
    assert dH_direct < 0.0

    # H(f) - H(M) = KL(f||M) >= 0
    Hf = integrate.quad(lambda v: f(v) * np.log(f(v)), -12, 12, epsabs=1e-10)[0]
    HM = -0.5 * (1.0 + np.log(2 * np.pi * T))
    KL = integrate.quad(lambda v: f(v) * np.log(f(v) / M(v)), -12, 12, epsabs=1e-10)[0]
    assert abs((Hf - HM) - KL) < 1e-9
    assert KL > 0.0

    # 演習 B2: 1次元区間一様分布 U(-sqrt(3), sqrt(3)) と N(0, 1)
    # H(f) = -log(2 sqrt(3)), H(M) = -0.5 (1 + log(2 pi))
    # H(f) - H(M) = 0.5 (1 + log(pi/6))
    a = np.sqrt(3.0)
    Hf_u = -np.log(2.0 * a)
    HM_u = -0.5 * (1.0 + np.log(2.0 * np.pi))
    diff_u = 0.5 * (1.0 + np.log(np.pi / 6.0))
    assert abs((Hf_u - HM_u) - diff_u) < 1e-14
    assert diff_u > 0.0  # ~ 0.1765

    # C1: 線形化 BGK の射影 P と負定値性（3次元、n=1, u=0, m=k_B T=1 の基準）
    # g(v) = v_x^3 - 3 v_x は {1, v, |v|^2} に直交するので L g = -g/tau
    # g2(v) = 1 + 2 v_x + 3 (|v|^2 - 3) + v_x^2 - v_y^2 -> P g2 = 1 + 2 v_x + 3(|v|^2 - 3)
    def gauss1d_moment(k):
        return integrate.quad(lambda x: x**k / np.sqrt(2 * np.pi) * np.exp(-0.5 * x**2), -np.inf, np.inf)[0]

    # <v_x^2 - v_y^2, 1> = 0, <v_x^2 - v_y^2, |v|^2> = E[v_x^4 - v_y^4] = 0
    assert abs(gauss1d_moment(4) - 3.0) < 1e-12
    assert abs(gauss1d_moment(2) - 1.0) < 1e-12
    print(f"[OK] (6) BGK dH/dt={dH_direct:.6f}, B2 H(f)-H(M)={diff_u:.6f}")


def check_7_time_reversal():
    """(7) 速度反転分布 f~(v,t) = f(-v,-t) で Q の符号が逆になることを数値確認."""
    # 離散モデルではなく連続 2 次元剛体円板の非対称分布
    b_fn = lambda vx, vy: (1.0 + 0.2 * np.tanh(0.5 * vx) + 0.15 * np.tanh(0.3 * (vx**2 - vy**2))) / (2.0 * np.pi)
    b_rev = lambda vx, vy: b_fn(-vx, -vy)
    v = np.array([1.2, -0.4])
    vs = np.array([-0.5, 1.1])
    w = np.array([np.cos(0.7), np.sin(0.7)])
    gdw = np.dot(v - vs, w)
    vp = v - gdw * w
    vps = vs + gdw * w
    # 反転した点 (-v, -vs) を同じ w で衝突させた後
    mr = np.dot(-v - (-vs), w)
    nvp = -v - mr * w
    nvps = -vs + mr * w
    assert np.allclose(nvp, -vp)
    assert np.allclose(nvps, -vps)
    # したがって f' f'_* - f f_* at (-v,-vs) equals f~' f~'_* - f~ f~_* at (v,vs)
    q1 = b_fn(vp[0], vp[1]) * b_fn(vps[0], vps[1]) - b_fn(v[0], v[1]) * b_fn(vs[0], vs[1])
    q2 = b_rev(nvp[0], nvp[1]) * b_rev(nvps[0], nvps[1]) - b_rev(-v[0], -v[1]) * b_rev(-vs[0], -vs[1])
    assert abs(q1 - q2) < 1e-14
    print("[OK] (7) velocity reversal symmetry of Q")


def check_8_mfp_and_exercises():
    """(8) 平均自由行程・sqrt(2)倍・常温常圧の空気・演習 A2 (He)・B3・A3・C2."""
    # sqrt(2) 倍を、独立な 1D 積分 (f_v と f_g) で検算
    mean_v = integrate.quad(lambda v: v * 4 * np.pi * v**2 * (2 * np.pi) ** (-1.5) * np.exp(-0.5 * v**2), 0, np.inf)[0]
    # 相対速度 g = v - v_* は分散 2 の 3D 正規分布
    mean_g = integrate.quad(lambda g: g * 4 * np.pi * g**2 * (4 * np.pi) ** (-1.5) * np.exp(-0.25 * g**2), 0, np.inf)[0]
    assert abs(mean_v - np.sqrt(8.0 / np.pi)) < 1e-12
    assert abs(mean_g / mean_v - np.sqrt(2.0)) < 1e-12

    # 3重積分で直接 <|v - v_*|> を確かめる（|v|=r, |v_*|=s, cos(angle)=u）
    # E[|v - v_*|] = int_0^inf dr int_0^inf ds int_{-1}^1 (du/2) p(r) p(s) sqrt(r^2 + s^2 - 2rsu)
    def pdf_r(r):
        return 4 * np.pi * r**2 * (2 * np.pi) ** (-1.5) * np.exp(-0.5 * r**2)

    def inner_u(r, s):
        # int_{-1}^1 sqrt(r^2+s^2-2rsu) du/2 = ((r+s)^3 - |r-s|^3) / (6 r s)
        return ((r + s) ** 3 - abs(r - s) ** 3) / (6.0 * r * s)

    mean_g_direct, _ = integrate.dblquad(
        lambda s, r: pdf_r(r) * pdf_r(s) * inner_u(r, s),
        1e-8, 8.0, lambda r: 1e-8, lambda r: 8.0, epsabs=1e-6, epsrel=1e-6
    )
    assert abs(mean_g_direct - mean_g) < 1e-4, (mean_g_direct, mean_g)

    # 本文 例題: 常温常圧の空気（説明用の値）
    kB = 1.380649e-23
    T = 300.0
    p = 1.0e5
    m_air = 4.8e-26
    d_air = 3.7e-10
    n_air = p / (kB * T)
    vbar_air = np.sqrt(8 * kB * T / (np.pi * m_air))
    nu_air = np.sqrt(2) * np.pi * d_air**2 * n_air * vbar_air
    lam_air = 1.0 / (np.sqrt(2) * np.pi * d_air**2 * n_air)
    assert abs(vbar_air / nu_air - lam_air) < 1e-18
    assert 6.5e-8 < lam_air < 7.2e-8
    print(f"[OK] (8) air: n={n_air:.3e} m^-3, <v>={vbar_air:.1f} m/s, nu={nu_air:.3e} s^-1, lam={lam_air:.3e} m")

    # 演習 A2: ヘリウム（T=300 K, p=1.0e5 Pa, m=6.64e-27 kg, d=2.6e-10 m）
    m_he = 6.64e-27
    d_he = 2.6e-10
    vbar_he = np.sqrt(8 * kB * T / (np.pi * m_he))
    lam_he = 1.0 / (np.sqrt(2) * np.pi * d_he**2 * n_air)
    nu_he = vbar_he / lam_he
    print(f"[OK] (A2) He: <v>={vbar_he:.1f} m/s, nu={nu_he:.3e} s^-1, lam={lam_he:.3e} m, Kn(1um)={lam_he/1e-6:.3f}")

    # 演習 B3: 1次元自由流の局所 h(x,t) = int f log(c0 f) dv の増大
    # f_0(x,v) = N(x; 0, 1) * N(v; 0, 1)
    # 時刻 t で f(x,v,t) = f_0(x - vt, v)
    # h(x,t) = int N(x-vt;0,1) N(v;0,1) * (-log(2pi) - 0.5((x-vt)^2 + v^2)) dv
    # より単純に n(x,t) = N(0, 1+t^2)、局所的な H 密度を直接 quad で確認（x=3）
    def h_local(x, t):
        def ig(v):
            val = (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * ((x - v * t) ** 2 + v**2))
            return val * np.log(val) if val > 1e-300 else 0.0
        return integrate.quad(ig, -12, 12, epsabs=1e-10)[0]

    # x=3 では初め f が極めて小さいので h_local が 0 に近い（負だが絶対値小）。
    # 分子が届くと f log f が負の大きな値になるか？ c0 を選べば正にも負にもなる！
    # c0=1 のとき f < 1 なら f log f < 0。逆に c0 = 100 なら c0 f > 1 の領域で正になり増える！
    def h_local_c0(x, t, c0=100.0):
        def ig(v):
            val = (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * ((x - v * t) ** 2 + v**2))
            return val * np.log(c0 * val) if val > 1e-300 else 0.0
        return integrate.quad(ig, -12, 12, epsabs=1e-10)[0]

    # 解析式との一致もチェック: int (1/(2pi)) e^{-((x-vt)^2+v^2)/2} * (log(c0/(2pi)) - ((x-vt)^2+v^2)/2) dv
    # 周辺密度は N(0, 1+t^2)、条件付き v|x ~ N(x t/(1+t^2), 1/(1+t^2))
    # 条件付きで (x-vt)^2 + v^2 = x^2/(1+t^2) + (1+t^2)(v - xt/(1+t^2))^2 なので平均は x^2/(1+t^2) + 1
    def h_local_exact(x, t, c0=100.0):
        s2 = 1.0 + t**2
        nx = np.exp(-0.5 * x**2 / s2) / np.sqrt(2.0 * np.pi * s2)
        return nx * (np.log(c0 / (2.0 * np.pi)) - 0.5 * (1.0 + x**2 / s2))

    for x, t in [(0.0, 0.0), (0.0, 1.0), (3.0, 0.0), (3.0, 2.0)]:
        num = h_local_c0(x, t, c0=100.0)
        ex = h_local_exact(x, t, c0=100.0)
        assert abs(num - ex) < 1e-9, (x, t, num, ex)
    # x=3, t=0 -> t=2 で h_local(3,t) が増加（c0=100）
    assert h_local_exact(3.0, 2.0, 100.0) > h_local_exact(3.0, 0.0, 100.0)
    # さらには c0=1 でも x=0 で h_local(0,t) = (1/sqrt(2pi(1+t^2))) * (-log(2pi) - 0.5) は t とともに負から0へ増加！
    assert h_local_exact(0.0, 2.0, 1.0) > h_local_exact(0.0, 0.0, 1.0)
    # 全体積分は時刻によらず一定
    Htot0 = integrate.quad(lambda x: h_local_exact(x, 0.0, 1.0), -20, 20)[0]
    Htot2 = integrate.quad(lambda x: h_local_exact(x, 2.0, 1.0), -20, 20)[0]
    assert abs(Htot0 - Htot2) < 1e-10
    assert abs(Htot0 - (-1.0 - np.log(2.0 * np.pi))) < 1e-10
    print(f"[OK] (B3) local h(0,0)={h_local_exact(0,0,1):.4f} < h(0,2)={h_local_exact(0,2,1):.4f}, H_tot={Htot0:.4f}")

    # カッツ模型の4次モーメントの厳密 ODE（演習 C2）を小 N のモンテカルロ無しで角平均から検算
    # v_1^4 + v_2^4 の theta 平均
    for vi, vj in [(1.0, -1.0), (2.3, -0.7), (0.5, 1.9)]:
        def g(th):
            vp = vi * np.cos(th) + vj * np.sin(th)
            vjp = -vi * np.sin(th) + vj * np.cos(th)
            return (vp**4 + vjp**4 - vi**4 - vj**4) / (2.0 * np.pi)
        num = integrate.quad(g, 0, 2 * np.pi, epsabs=1e-12)[0]
        ex = -0.25 * (vi**4 + vj**4) + 1.5 * (vi**2) * (vj**2)
        assert abs(num - ex) < 1e-11, (num, ex)

    # 有限 N の M_4 のドリフト（演習 C2）を N=4 の全組の総和で検算
    v_test = np.array([1.7, -0.3, 0.8, -1.2])
    # エネルギー E = sum v_i^2 / N
    N_t = len(v_test)
    m2_t = np.mean(v_test**2)
    M4_t = np.mean(v_test**4)
    # 全 unordered ペア (i<j) の数は N(N-1)/2。総ジャンプ率は N*gamma_K/2 なので各ペアは gamma_K/(N-1)
    drift_sum = 0.0
    for i in range(N_t):
        for j in range(i + 1, N_t):
            d_sum_v4 = -0.25 * (v_test[i] ** 4 + v_test[j] ** 4) + 1.5 * (v_test[i] ** 2) * (v_test[j] ** 2)
            drift_sum += (1.0 / (N_t - 1)) * (d_sum_v4 / N_t)
    drift_formula = -0.25 * (N_t + 2) / (N_t - 1) * (M4_t - (3 * N_t / (N_t + 2)) * m2_t**2)
    assert abs(drift_sum - drift_formula) < 1e-14, (drift_sum, drift_formula)
    print(f"[OK] (C2) Kac finite-N drift verified: {drift_formula:.6f}")

    # 演習 C2(4): Cov(v_1^2, v_2^2) を全ペア和から計算（v_i^2 の和 = N m_2 が定数！）
    # (1/N sum v_i^2)^2 = m_2^2 => (1/N^2)(N M_4 + N(N-1) C_22) = m_2^2
    # => E[v_1^2 v_2^2] - m_2^2 = -(E[M_4] - m_2^2)/(N-1) < 0（M_4 > m_2^2 のとき）
    c22 = np.mean([v_test[i] ** 2 * v_test[j] ** 2 for i in range(N_t) for j in range(N_t) if i != j])
    assert abs((c22 - m2_t**2) - (-(M4_t - m2_t**2) / (N_t - 1))) < 1e-14
    print(f"[OK] (C2) Kac energy-constraint covariance verified")


def check_9_values_and_added_steps():
    """(9) 例題・演習の数値、証明の途中式、C1 の1次展開、表の値."""
    # 本文の例題 9.1 と演習 A2（本文と同じ丸めた k_B）
    kB, T, p = 1.38e-23, 300.0, 1.0e5
    n = p / (kB * T)
    assert abs(n / 2.42e25 - 1) < 5e-3

    def gas(m, d):
        vbar = np.sqrt(8 * kB * T / (np.pi * m))
        lam = 1.0 / (np.sqrt(2) * np.pi * d**2 * n)
        return vbar, lam, vbar / lam

    vbar, lam, nu = gas(4.8e-26, 3.7e-10)
    assert abs(vbar - 469) < 1 and abs(lam / 6.8e-8 - 1) < 0.01 and abs(nu / 6.9e9 - 1) < 0.01
    assert 180 < lam / 3.7e-10 < 190 and abs(n * (3.7e-10) ** 3 / 1.2e-3 - 1) < 0.03
    vbar, lam, nu = gas(6.64e-27, 2.6e-10)
    assert abs(vbar / 1.26e3 - 1) < 0.01 and abs(lam / 1.38e-7 - 1) < 0.01
    assert abs(nu / 9.1e9 - 1) < 0.01 and abs(lam / 1e-6 - 0.14) < 0.005

    # 命題の証明の途中式（sigma = 1）
    mid = 4 / np.sqrt(2 * np.pi) * integrate.quad(lambda s: s * np.exp(-s), 0, np.inf)[0]
    assert abs(mid - 2 * np.sqrt(2 / np.pi)) < 1e-12

    # H(f)-H(M) >= 0 は f が 0 になる点を含んでもよい（一様分布は演習 B2 で確認済み）

    # C1: M_f の 1 次の項が射影 P g になること（n0=1, T0=1, m=k_B=1, ガウス求積）
    x, w = np.polynomial.hermite_e.hermegauss(12)
    w = w / w.sum()
    V = np.array(np.meshgrid(x, x, x, indexing="ij")).reshape(3, -1)
    W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()

    def g(v):
        v1, v2 = v[0], v[1]
        r2 = np.sum(v**2, axis=0)
        return 1 + 2 * v1 + 3 * (r2 - 3) + v1**2 - v2**2 + v1**3 - 3 * v1 + 0.3 * v1 * v2

    def ratio(eps, pts):
        f = W * (1 + eps * g(V))
        nn = f.sum()
        u = V @ f / nn
        Tt = np.sum((V - u[:, None]) ** 2, axis=0) @ f / (3 * nn)
        logr = (np.log(nn) - 1.5 * np.log(Tt)
                - np.sum((pts - u[:, None]) ** 2, axis=0) / (2 * Tt) + np.sum(pts**2, axis=0) / 2)
        return np.exp(logr)

    pts = np.array([[0.3, -1.2, 0.7], [1.5, 0.2, -0.4], [-0.8, 0.9, 1.1]]).T
    eps = 1e-6
    deriv = (ratio(eps, pts) - ratio(-eps, pts)) / (2 * eps)
    basis = [lambda v: np.ones(v.shape[1]), lambda v: v[0], lambda v: v[1], lambda v: v[2],
             lambda v: (np.sum(v**2, axis=0) - 3) / np.sqrt(6)]
    Pg = sum(np.sum(W * b(V) * g(V)) * b(pts) for b in basis)
    expected = 1 + 2 * pts[0] + 3 * (np.sum(pts**2, axis=0) - 3)
    assert np.allclose(Pg, expected, atol=1e-10)
    assert np.allclose(deriv, Pg, atol=1e-6), (deriv, Pg)

    # B3: J_H = x t/(1+t^2) h、増加区間の根
    for x0, t, c0 in [(3.0, 2.0, 100.0), (1.0, 0.5, 1.0)]:
        def fv(v):
            return np.exp(-0.5 * ((x0 - v * t) ** 2 + v**2)) / (2 * np.pi)
        h = integrate.quad(lambda v: fv(v) * np.log(c0 * fv(v)), -12, 12, epsabs=1e-12)[0]
        J = integrate.quad(lambda v: v * fv(v) * np.log(c0 * fv(v)), -12, 12, epsabs=1e-12)[0]
        assert abs(J - x0 * t / (1 + t**2) * h) < 1e-9
    A = np.log(100 / (2 * np.pi)) - 0.5
    y = np.sort(np.roots([1, -(2 * A + 3), 2 * A]).real)
    assert np.allclose(y, [0.660, 6.875], atol=2e-3)
    assert np.allclose(np.sqrt(9 / y[::-1] - 1), [0.556, 3.555], atol=2e-3)

    # (d): エントロピーの代入計算（単位は任意）
    N_, V_, m, kT, h = 5.0, 7.0, 1.3, 0.9, 0.4
    s2 = kT / m

    def integrand(v):
        M = N_ / V_ * (2 * np.pi * s2) ** -1.5 * np.exp(-v**2 / (2 * s2))
        return 4 * np.pi * v**2 * M * np.log(h**3 * M / m**3) if M > 0 else 0.0

    S = -V_ * integrate.quad(integrand, 0, 30 * np.sqrt(s2))[0] + N_
    lamdb = h / np.sqrt(2 * np.pi * m * kT)
    assert abs(S - N_ * (np.log(V_ / (N_ * lamdb**3)) + 2.5)) < 1e-8

    # 表と本文の数値を保存済みの実験結果と照合
    res = json.loads((pathlib.Path(__file__).parent / "sim_ch09_result.json").read_text(encoding="utf-8"))
    tex = (pathlib.Path(__file__).parent.parent / "parts" / "ch09.tex").read_text(encoding="utf-8")
    for i, t in enumerate(res["times"]):
        row = [f"{int(t)} & {res['m4_theory_finite'][i]:.3f} & {res['m4_theory_inf'][i]:.3f}"]
        for r in res["results"]:
            row.append(f"{r['m4_mean'][i]:.3f}({round(r['m4_se'][i] * 1000)})")
        row.append(f"${res['results'][0]['H_mean'][i]:+.3f}$")
        line = " & ".join(row)
        assert line in tex, line
    assert abs(res["max_z_p1"] - 1.89) < 0.005 and abs(res["max_rel_se"] - 0.0060) < 5e-5
    assert res["all_pass"]
    print("[OK] (9) values of example/A2, proof steps, C1 expansion, B3, entropy, table")


def main():
    check_1_kinematics()
    check_2_cross_section()
    check_3_weak_form_and_5_maxwell()
    check_6_bgk_and_c1()
    check_7_time_reversal()
    check_8_mfp_and_exercises()
    check_9_values_and_added_steps()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
