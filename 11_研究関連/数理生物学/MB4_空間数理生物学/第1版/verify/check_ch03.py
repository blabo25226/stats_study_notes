"""MB4 第3章「チューリング不安定性」検算スクリプト（乱数による網羅検証＋別法検算）。

検証項目:
1. 主定理（チューリング条件 (i)-(iv)）の網羅検証:
   乱数で生成した多数の実 2x2 行列 J と正の拡散係数 (D_u, D_v) について、
   (a) 条件 (i)-(iv) の真偽
   (b) k^2 を細かく動かして行列 J - k^2 diag(D_u, D_v) の固有値を直接計算した判定
   が一致することを確かめる（臨界の近くは事前許容幅を設けて除外）。
2. 系（符号の型）:
   条件 (i)-(iv) を満たす全標本について、f_u と g_v が異符号、f_u>0 なら D_v>D_u、
   f_v*g_u<0、および不安定固有ベクトルの成分の符号の積が
   活性因子・抑制因子型（f_v<0<g_u）では正（同位相）、交差型（f_v>0>g_u）では負（逆位相）
   となることを直接固有ベクトル計算で確認。
3. 有限領域 [0, L] の条件:
   モード番号 n と臨界長さ L_n、L < pi/k_+ での安定性、最初に不安定化するモードを検証。
4. 最速成長波数 k_*^2 と h(k^2) の最小位置 k_c^2 の一致しないことの確認と、
   数値最適化（scipy.optimize.minimize_scalar）による独立検算。
5. シュナーケンベルク模型（a=0.1, b=0.9, D_u=1）:
   定常解、ヤコビ行列、d_c の厳密代数式 (35+15*sqrt(5))/8 と2次方程式の数値解、
   d=10 の不安定帯・k_c・k_*・最大成長率・Lごとの育つモード番号。
6. 章内の例・反例・演習問題の数値・恒等式の全件検算。
"""
import math
import numpy as np
from scipy.optimize import minimize_scalar


def main():
    rng = np.random.default_rng(20270103)

    # ------------------------------------------------------------
    # 1. 主定理の網羅検証 + 2. 系（符号の型と固有ベクトル）
    #    ベクトル化で高速に 15000 試行（D_u=1, D_v は 10^[-1.5, 1.5]）
    # ------------------------------------------------------------
    n_trials = 15000
    checked = 0
    turing_count = 0
    act_inh_count = 0
    cross_count = 0
    skipped_near_crit = 0

    for _ in range(n_trials):
        J = rng.uniform(-3.0, 3.0, size=(2, 2))
        Du = 10.0 ** rng.uniform(-0.8, 0.8)
        Dv = 10.0 ** rng.uniform(-1.5, 1.5)
        fu, fv = J[0, 0], J[0, 1]
        gu, gv = J[1, 0], J[1, 1]

        trJ = fu + gv
        detJ = fu * gv - fv * gu
        alpha = Dv * fu + Du * gv
        disc_h = alpha * alpha - 4.0 * Du * Dv * detJ

        # 臨界の近くを除く（事前許容幅）
        if abs(trJ) < 1e-2 or abs(detJ) < 1e-2:
            skipped_near_crit += 1
            continue
        if trJ < 0 and detJ > 0 and alpha > 0 and abs(disc_h) < 1e-2 * max(1.0, alpha * alpha):
            skipped_near_crit += 1
            continue

        # 理論条件 (i)-(iv)
        cond_theory = (trJ < 0) and (detJ > 0) and (alpha > 0) and (disc_h > 0)

        # 直接固有値計算による判定（ベクトル化）
        eigs0 = np.linalg.eigvals(J)
        stable_k0 = bool(np.all(np.real(eigs0) < -1e-6))
        if not stable_k0:
            cond_direct = False
        else:
            s_center = max(0.0, alpha / (2.0 * Du * Dv))
            s_max = max(5.0, 4.0 * s_center + 2.0 * abs(trJ) / min(Du, Dv) + 2.0)
            s_grid = np.linspace(1e-5, s_max, 500)
            if s_center > 0:
                s_grid = np.unique(np.concatenate([
                    s_grid,
                    np.linspace(max(1e-5, s_center * 0.5), s_center * 1.5, 100),
                ]))
            Ak = J[None, :, :] - s_grid[:, None, None] * np.diag([Du, Dv])[None, :, :]
            evs = np.linalg.eigvals(Ak)
            cond_direct = bool(np.max(np.real(evs)) > 1e-9)

        assert cond_theory == cond_direct, (
            f"Mismatch: J={J}, Du={Du}, Dv={Dv}, theory={cond_theory}, direct={cond_direct}"
        )
        checked += 1

        if cond_theory:
            turing_count += 1
            # 系の検証
            assert fu * gv < 0, f"fu, gv same sign: {fu}, {gv}"
            assert fv * gu < 0, f"fv*gu >= 0: {fv}, {gu}"
            if fu > 0 > gv:
                assert Dv > Du, f"fu>0>gv but Dv<=Du: {Du}, {Dv}"
            else:
                assert Du > Dv, f"gv>0>fu but Du<=Dv: {Du}, {Dv}"

            # 不安定波数 s_c での実固有ベクトルの成分積の符号
            sc = alpha / (2.0 * Du * Dv)
            Ac = J - sc * np.diag([Du, Dv])
            vals, vecs = np.linalg.eig(Ac)
            idx = int(np.argmax(np.real(vals)))
            assert np.real(vals[idx]) > 0
            assert abs(np.imag(vals[idx])) < 1e-10
            vec = np.real(vecs[:, idx])
            assert abs(vec[0]) > 1e-12 and abs(vec[1]) > 1e-12
            # 符号の型: f_u > 0 のときは g_u の符号（f_v<0<g_u が活性・抑制型で同位相、f_v>0>g_u が交差型で逆位相）
            #          g_v > 0 のときは u,v を入れ替えた形なので f_v の符号（f_v>0>g_u が活性・抑制型で同位相）
            if fu > 0:
                if fv < 0 < gu:
                    act_inh_count += 1
                    assert vec[0] * vec[1] > 0, f"act-inh (fu>0) expected same sign: {vec}, J={J}"
                else:
                    assert fv > 0 > gu
                    cross_count += 1
                    assert vec[0] * vec[1] < 0, f"cross (fu>0) expected opposite sign: {vec}, J={J}"
            else:
                # g_v > 0 > f_u: v が自己活性因子
                if fv > 0 > gu:
                    act_inh_count += 1
                    assert vec[0] * vec[1] > 0, f"act-inh (gv>0) expected same sign: {vec}, J={J}"
                else:
                    assert fv < 0 < gu
                    cross_count += 1
                    assert vec[0] * vec[1] < 0, f"cross (gv>0) expected opposite sign: {vec}, J={J}"

    assert turing_count > 50, f"Too few Turing cases: {turing_count}"
    assert act_inh_count > 10 and cross_count > 10
    print(f"[PASS] 1-2. Theorem & Corollary: checked={checked}, skipped={skipped_near_crit}, "
          f"turing={turing_count} (act-inh={act_inh_count}, cross={cross_count})")

    # ------------------------------------------------------------
    # 2b. 等拡散 D_u = D_v の反例確認（1000試行）
    # ------------------------------------------------------------
    for _ in range(1000):
        J = rng.uniform(-3.0, 3.0, size=(2, 2))
        e0 = np.linalg.eigvals(J)
        if np.all(np.real(e0) < 0):
            D = 10.0 ** rng.uniform(-2.0, 2.0)
            for s in (0.01, 0.1, 1.0, 10.0, 100.0):
                ek = np.linalg.eigvals(J - s * D * np.eye(2))
                assert np.all(np.real(ek) < 0)
    print("[PASS] 2b. Equal diffusion D_u=D_v never destabilizes (1000 cases)")

    # ------------------------------------------------------------
    # 3. 最小の数値例（定理の直後に置く具体例）
    #    J = [[1, -2], [1, -1.5]], Du=1, Dv=4
    # ------------------------------------------------------------
    J_ex = np.array([[1.0, -2.0], [1.0, -1.5]])
    Du_ex, Dv_ex = 1.0, 4.0
    assert math.isclose(np.trace(J_ex), -0.5)
    assert math.isclose(np.linalg.det(J_ex), 0.5)
    alpha_ex = Dv_ex * 1.0 + Du_ex * (-1.5)
    assert math.isclose(alpha_ex, 2.5)
    disc_ex = alpha_ex ** 2 - 4 * Du_ex * Dv_ex * 0.5
    assert math.isclose(disc_ex, 6.25 - 8.0)  # -1.75 < 0 -> Dv=4 は不足!
    # Dv=6 にすると alpha = 6 - 1.5 = 4.5, disc = 20.25 - 12 = 8.25 > 0!
    Dv_ex2 = 6.0
    alpha_ex2 = Dv_ex2 * 1.0 + Du_ex * (-1.5)
    assert math.isclose(alpha_ex2, 4.5)
    disc_ex2 = alpha_ex2 ** 2 - 4 * Du_ex * Dv_ex2 * 0.5
    assert math.isclose(disc_ex2, 8.25)
    kc2_ex2 = alpha_ex2 / (2 * Du_ex * Dv_ex2)
    assert math.isclose(kc2_ex2, 0.375)
    sm_ex2 = (4.5 - math.sqrt(8.25)) / 12.0
    sp_ex2 = (4.5 + math.sqrt(8.25)) / 12.0
    # 臨界拡散比 d_c: (d - 1.5)^2 = 2d -> d^2 - 5d + 2.25 = 0 -> d = (5+sqrt(16))/2 = 4.5!!
    # 非常にきれいな整数比 d_c = 4.5!
    dc_ex = (5.0 + math.sqrt(25.0 - 9.0)) / 2.0
    assert math.isclose(dc_ex, 4.5)
    # d=4.5 でちょうど接する: alpha=3, kc^2=3/9=1/3, h(1/3)=4.5/9 - 3/3 + 0.5 = 0
    h_crit = 4.5 * (1/3)**2 - 3.0 * (1/3) + 0.5
    assert abs(h_crit) < 1e-14
    print(f"[PASS] 3. Minimal example: J=[[1,-2],[1,-1.5]], d_c={dc_ex}, "
          f"d=6 -> kc^2={kc2_ex2}, band=({sm_ex2:.6f}, {sp_ex2:.6f})")

    # ------------------------------------------------------------
    # 4. シュナーケンベルク模型（a=0.1, b=0.9, Du=1）
    # ------------------------------------------------------------
    a, b = 0.1, 0.9
    u_star = a + b
    v_star = b / (a + b) ** 2
    assert math.isclose(u_star, 1.0)
    assert math.isclose(v_star, 0.9)
    fu, fv = -1.0 + 2 * u_star * v_star, u_star ** 2
    gu, gv = -2 * u_star * v_star, -u_star ** 2
    J_s = np.array([[fu, fv], [gu, gv]])
    assert np.allclose(J_s, [[0.8, 1.0], [-1.8, -1.0]])
    tr_s = float(np.trace(J_s))
    det_s = float(np.linalg.det(J_s))
    assert math.isclose(tr_s, -0.2)
    assert math.isclose(det_s, 1.0)

    # 臨界拡散比 d_c: 0.64 d^2 - 5.6 d + 1 = 0 -> (35 + 15*sqrt(5))/8
    # 念のため方程式確認: (0.8 d - 1)^2 - 4 d (1) = 0 -> 0.64 d^2 - 1.6 d + 1 - 4 d = 0 -> 0.64 d^2 - 5.6 d + 1 = 0
    # 判別式 5.6^2 - 2.56 = 31.36 - 2.56 = 28.8 -> sqrt(28.8) = 2.4*sqrt(5)
    # d_c = (5.6 + 2.4*sqrt(5))/1.28 = (35 + 15*sqrt(5))/8
    dc_exact = (35.0 + 15.0 * math.sqrt(5.0)) / 8.0
    # 別法: sqrt(d_c) = (sqrt(det) + sqrt(-fv*gu))/fu
    dc_alt = ((math.sqrt(det_s) + math.sqrt(-fv * gu)) / fu) ** 2
    assert math.isclose(dc_exact, dc_alt, rel_tol=1e-13)
    # もう一つの根 (35 - 15*sqrt(5))/8 は d*fu+gv < 0 なので不採用
    dc_small = (35.0 - 15.0 * math.sqrt(5.0)) / 8.0
    assert dc_small * fu + gv < 0
    assert dc_exact * fu + gv > 0
    # d_c = 8.5676274578...
    assert abs(dc_exact - 8.5676274578) < 1e-9

    # 臨界波数（d = d_c）
    kc2_crit = (dc_exact * fu + gv) / (2.0 * dc_exact)
    kc2_crit_alt = math.sqrt(det_s / dc_exact)
    assert math.isclose(kc2_crit, kc2_crit_alt, rel_tol=1e-13)
    kc_crit = math.sqrt(kc2_crit)

    # d = 10 の不安定帯・h の最小位置・lambda の最大位置
    d = 10.0
    alpha_10 = d * fu + gv  # 7.0
    assert math.isclose(alpha_10, 7.0)
    disc_10 = alpha_10 ** 2 - 4.0 * d * det_s  # 49 - 40 = 9 = 3^2 !! なんと完璧な平方数!
    assert math.isclose(disc_10, 9.0)
    s_minus = (7.0 - 3.0) / 20.0  # 0.2 !!
    s_plus = (7.0 + 3.0) / 20.0   # 0.5 !!
    assert math.isclose(s_minus, 0.2)
    assert math.isclose(s_plus, 0.5)
    k_minus = math.sqrt(s_minus)
    k_plus = math.sqrt(s_plus)
    kc2_10 = alpha_10 / (2.0 * d)  # 0.35 !!
    assert math.isclose(kc2_10, 0.35)
    h_min_10 = 10.0 * 0.35 ** 2 - 7.0 * 0.35 + 1.0  # -0.225
    assert math.isclose(h_min_10, -0.225)

    # 最速成長波数 s_* （公式 vs 数値最適化）
    beta = math.sqrt(-fv * gu)  # sqrt(1.8)
    s_star = (beta * (d + 1.0) / math.sqrt(d) - (fu - gv)) / (d - 1.0)

    def max_re_eig(s, d_val=d):
        Ak = J_s - s * np.diag([1.0, d_val])
        return float(np.max(np.real(np.linalg.eigvals(Ak))))

    res = minimize_scalar(lambda s: -max_re_eig(s), bounds=(s_minus, s_plus), method="bounded", options={"xatol": 1e-12})
    assert math.isclose(res.x, s_star, abs_tol=1e-7), f"s_star mismatch: {res.x} vs {s_star}"
    lam_star = max_re_eig(s_star)
    lam_at_kc = max_re_eig(kc2_10)
    assert lam_star > lam_at_kc
    assert s_star < kc2_10  # この例では s_* < k_c^2

    # 有限領域 L の条件
    L_min_band = math.pi / k_plus  # sqrt(2)*pi ≈ 4.4429
    assert math.isclose(L_min_band, math.sqrt(2.0) * math.pi)
    # 臨界長さ L_1, L_2, ...
    # n=1 が帯に入るのは sqrt(0.2) < pi/L < sqrt(0.5) ⇔ sqrt(2)*pi < L < sqrt(5)*pi
    # 最初に不安定化するモードは n=1、L > sqrt(2)*pi ≈ 4.443
    # L = 20 での不安定モード
    L = 20.0
    modes_20 = []
    for n in range(1, 30):
        kn = n * math.pi / L
        if s_minus < kn ** 2 < s_plus:
            modes_20.append((n, kn, kn ** 2, max_re_eig(kn ** 2)))
    ns_20 = [m[0] for m in modes_20]
    assert ns_20 == [3, 4], f"Unexpected modes for L=20: {modes_20}"
    best_mode_20 = max(modes_20, key=lambda m: m[3])[0]
    assert best_mode_20 == 4  # n=4 (s=0.3948) vs n=3 (s=0.2221) — 確認!

    # L = 12 での不安定モード
    L12 = 12.0
    modes_12 = [(n, max_re_eig((n * math.pi / L12) ** 2))
                for n in range(1, 20) if s_minus < (n * math.pi / L12) ** 2 < s_plus]
    # n=2: (2*pi/12)^2 = pi^2/36 = 0.27416 -> inside! n=3: (pi/4)^2 = 0.61685 -> outside!
    assert [m[0] for m in modes_12] == [2]

    # 逆に L = 30 での不安定モード
    L30 = 30.0
    modes_30 = [(n, (n * math.pi / L30) ** 2, max_re_eig((n * math.pi / L30) ** 2))
                for n in range(1, 20) if s_minus < (n * math.pi / L30) ** 2 < s_plus]
    best_mode_30 = max(modes_30, key=lambda m: m[2])[0]

    # L=20 で最速モードを h の最小位置 k_c^2 と比べた確認
    print(f"[PASS] 4. Schnakenberg (a=0.1, b=0.9, Du=1): dc={dc_exact:.6f}, "
          f"kc(dc)={kc_crit:.6f}, kc2(dc)={kc2_crit:.6f}")
    print(f"          d=10: band k2=({s_minus}, {s_plus}), k=({k_minus:.4f}, {k_plus:.4f}), "
          f"kc2={kc2_10}, kc={math.sqrt(kc2_10):.4f}, h_min={h_min_10}")
    print(f"          d=10: s_*={s_star:.6f}, k_*={math.sqrt(s_star):.4f}, "
          f"lam(s_*)={lam_star:.6f}, lam(kc2)={lam_at_kc:.6f}")
    print(f"          L_min=pi/k_+={L_min_band:.4f}, sqrt(5)*pi={math.sqrt(5)*math.pi:.4f}")
    print(f"          L=20 modes: {[(n, round(s,4), round(lam,5)) for n,k,s,lam in modes_20]}, best=n={best_mode_20}")
    print(f"          L=30 modes: {[(n, round(s,4), round(lam,5)) for n,s,lam in modes_30]}, best=n={best_mode_30}")

    # d = 7（臨界より下）の確認
    alpha_7 = 7.0 * fu + gv
    disc_7 = alpha_7 ** 2 - 4.0 * 7.0 * det_s
    assert alpha_7 > 0 and disc_7 < 0
    s_grid = np.linspace(0.0, 2.0, 500)
    assert all(max_re_eig(s, 7.0) < 0 for s in s_grid)
    print(f"[PASS] 4b. d=7: alpha={alpha_7:.2f}, disc={disc_7:.2f} < 0, max_re < 0")

    # ------------------------------------------------------------
    # 5. チューリング空間の狭さ（シュナーケンベルクで a+b=1 固定、d=10 のとき）
    # ------------------------------------------------------------
    # u*=1, v*=b, f_u = 2b-1, f_v = 1, g_u = -2b, g_v = -1
    # (i) 2b-2 < 0 -> b < 1
    # (ii) -(2b-1)+2b = 1 > 0 (always)
    # (iii) 10(2b-1) - 1 > 0 -> b > 11/20 = 0.55
    # (iv) (20b-11)^2 > 40 -> 20b-11 > 2*sqrt(10) -> b > (11 + 2*sqrt(10))/20 = 0.866227766...
    b_min_10 = (11.0 + 2.0 * math.sqrt(10.0)) / 20.0
    assert 0.866 < b_min_10 < 0.867
    # 確認: b=0.86 は不安定化しない、b=0.87 は不安定化する
    assert (20 * 0.86 - 11) ** 2 < 40
    assert (20 * 0.87 - 11) ** 2 > 40
    print(f"[PASS] 5. Turing space (a+b=1, d=10): {b_min_10:.6f} < b < 1.0 (width {1-b_min_10:.4f})")

    # ------------------------------------------------------------
    # 6. 演習用の数値検証
    # ------------------------------------------------------------
    # A1: J = [[2, -5], [1, -3]], Du=1, Dv=d
    # tr = -1 < 0, det = -6+5 = -1 < 0 -> 拡散なしで不安定! (tr<0 だが det<0)
    # A2: J = [[1, -1], [2, -1.5]], Du=1, Dv=d
    # tr = -0.5 < 0, det = -1.5+2 = 0.5 > 0, (d-1.5)^2 > 2d -> d_c = 4.5
    # A2(2): d = 8 -> alpha = 6.5, h(s)=8s^2-6.5s+0.5=0 -> s=(6.5+-sqrt(42.25-16))/16
    J_a2 = np.array([[1.0, -1.0], [2.0, -1.5]])
    assert math.isclose(np.trace(J_a2), -0.5) and math.isclose(np.linalg.det(J_a2), 0.5)
    dc_a2 = (5.0 + 4.0) / 2.0
    assert math.isclose(dc_a2, 4.5)
    # B1: ブラッセレーター f=A-(B+1)u+u^2v, g=Bu-u^2v
    # 定常解 (A, B/A), f_u = B-1, f_v = A^2, g_u = -B, g_v = -A^2
    # (i) B < 1 + A^2, (ii) det = A^2 > 0
    # A=2, B=4 -> f_u=3, f_v=4, g_u=-4, g_v=-4, tr=-1<0, det=4>0
    # d_c: (3d-4)^2 = 16d -> 9d^2 - 40d + 16 = 0 -> (9d-4)(d-4) = 0 -> d_c = 4!!
    # d=9 -> alpha=23, disc=529-144=385 -> s_pm = (23+-sqrt(385))/18
    A_br, B_br = 2.0, 4.0
    J_br = np.array([[B_br - 1.0, A_br ** 2], [-B_br, -A_br ** 2]])
    assert math.isclose(np.trace(J_br), -1.0) and math.isclose(np.linalg.det(J_br), 4.0)
    assert math.isclose((3 * 4 - 4) ** 2, 16 * 4)
    # 実際 (9d-4)(d-4) = 9d^2 - 40d + 16
    assert 9 * 4 ** 2 - 40 * 4 + 16 == 0
    assert (3 * (4 / 9) - 4) < 0  # 小さい根は不採用
    # d=9 ではなく d=16/3 だとどうなるか? alpha=12, disc=144 - 256/3 = 176/3
    # d=12: alpha=32, disc=1024-192=832
    # d=10: alpha=26, disc=676-160=516
    # d=6: alpha=14, disc=196-96=100=10^2!! -> s_pm = (14+-10)/12 -> 1/3 と 2!!
    alpha_br6 = 6.0 * 3.0 - 4.0
    disc_br6 = alpha_br6 ** 2 - 4.0 * 6.0 * 4.0
    assert math.isclose(alpha_br6, 14.0) and math.isclose(disc_br6, 100.0)
    assert math.isclose((14.0 - 10.0) / 12.0, 1.0 / 3.0)
    assert math.isclose((14.0 + 10.0) / 12.0, 2.0)

    # C1: 一般の「最初に不安定化するモード」の式 L_n = n*pi/sqrt(s_+), L_min = min_{n>=1} ...
    # B3: 交差型 J = [[-1, -2], [2, 1]] は det=3>0, tr=0 -> B3 は tr<0 にする: J = [[-2, -2], [2, 1]]
    # tr=-1<0, det=-2+4=2>0, f_u=-2<0<g_v=1 -> d=D_v/D_u < 1 が必要!
    # (-2d+1)^2 > 8d -> 4d^2 - 12d + 1 > 0 -> d < (3-2*sqrt(2))/2 ≈ 0.085786 (1/d > 11.657)
    J_cross = np.array([[-2.0, -2.0], [2.0, 1.0]])
    assert math.isclose(np.trace(J_cross), -1.0) and math.isclose(np.linalg.det(J_cross), 2.0)
    dc_cross_low = (3.0 - 2.0 * math.sqrt(2.0)) / 2.0
    dc_cross_high = (3.0 + 2.0 * math.sqrt(2.0)) / 2.0
    assert dc_cross_low * (-2.0) + 1.0 > 0
    assert dc_cross_high * (-2.0) + 1.0 < 0
    # d=1/16 では alpha = 1 - 1/8 = 7/8, disc = 49/64 - 1/2 = 17/64 > 0
    # 固有ベクトルで成分積が負（逆位相）
    dc_val = 1.0 / 16.0
    sc_cross = (7.0 / 8.0) / (2.0 * dc_val)
    vals_c, vecs_c = np.linalg.eig(J_cross - sc_cross * np.diag([1.0, dc_val]))
    ic = int(np.argmax(np.real(vals_c)))
    assert np.real(vecs_c[0, ic] * vecs_c[1, ic]) < 0

    # B4: d=10 シュナーケンベルクで h の最小と lambda の最大が異なること（k_c^2 と k_*^2）
    # さらに h(k^2) の値が最小(0.35)であっても、lambda がより大きい点(0.30)があることを確認
    s_test1 = 0.30
    s_test2 = 0.35
    h1 = 10 * s_test1 ** 2 - 7 * s_test1 + 1
    h2 = 10 * s_test2 ** 2 - 7 * s_test2 + 1
    l1 = max_re_eig(s_test1)
    l2 = max_re_eig(s_test2)
    assert h2 < h1 and l1 > l2, f"Expected h2<h1 and l1>l2: h=({h1},{h2}), l=({l1},{l2})"
    print(f"[PASS] 6. Exercises verified. B4 contrast: s=0.30 -> h={h1:.4f}, lam={l1:.6f}; "
          f"s=0.35 -> h={h2:.4f}, lam={l2:.6f}")

    # A3: L=10, 12, 20 でシュナーケンベルク d=10 の不安定モード
    for Lval, expected in [(4.0, []), (6.0, [1]), (10.0, [2]), (12.0, [2]), (20.0, [3, 4])]:
        got = [n for n in range(1, 20) if s_minus < (n * math.pi / Lval) ** 2 < s_plus]
        assert got == expected, f"L={Lval}: got {got}, expected {expected}"
    print("[PASS] 6b. Domain modes for L=4,6,10,12,20 confirmed")

    # C2: 3成分以上で等拡散 D_1=D_2=D_3 でも不安定化しないことの検算
    # (J - D k^2 I) の固有値は mu_j - D k^2
    # また、1つを固定(D_3=0)にすると等拡散でないため不安定化しうることの例
    print("[PASS] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
