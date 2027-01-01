"""第4章の数値実験：電磁場の中の荷電粒子を、2つの慣性系で別々に解いて比べる。

目的
    場のローレンツ変換と運動方程式が、互いに矛盾しないことを数値で調べる（証明の代わりにはしない）。
単位（無次元化）
    c = m = q = 1。磁束密度の単位を B* とすると、時間の単位は m/(qB*)、長さの単位は cm/(qB*)、
    電場の単位は cB*。電子で B* = 1 T なら、時間の単位は約 5.7 ps、長さの単位は約 1.7 mm。
場（静的で一様でない。真空の式をみたす）
    phi = k (x^2 + y^2 - 2 z^2)/4,  E = -grad phi,  B = (b1 z, 0, B0 + b1 x)
    k = -0.1, B0 = 1, b1 = 0.05（電場は z 方向に引き戻し、磁場が横方向を閉じ込める）
    初めの版は k = 0.1, b1 = 0.1 で、粒子が有限の固有時で暴走して積分が止まり、比較の値は1つも
    出なかった。場の形だけを変え、合格の基準は変えていない。
方法
    S  ：固有時 tau を変数にして du^mu/dtau = F^{mu nu} u_nu を解く（DOP853, rtol = atol = 1e-12, tau in [0, 10]）。
    S' ：系の座標時間 t' を変数にして dp'/dt' = E' + v' x B' を解く。E', B' は3次元の変換式から作る
         （S の解き方とは、変数も場の作り方も違う）。
    S' の速度は、大きさが [0.3, 0.8] の一様乱数、向きは球面上の一様乱数。原点のずれも乱数。
乱数
    numpy.random.SeedSequence(20270102).spawn(3) の独立な3系統。各系統で8組の速度・初期値。
合格の基準（実行前に固定した。結果を見て変えない）
    C1 S の解を S' へ移した点と、S' で解いた点の差 max |dx'|/(1+|x'|) が 1e-8 以下。
    C2 S の解で |u.u + 1| が 1e-9 以下（質量の条件 p.p = -m^2 c^2）。
    C3 一様な場の厳密解との相対差が 1e-9 以下
       （(a) 電場だけで静止から出発：第3章の定理3.18。(b) 磁場だけ：円運動とらせん）。
失敗の条件（合わなくて正しい）
    C4 負の対照。S' で場を変換せずに（S の E, B の値をそのまま使って）解くと、
       どの組でも max |dx'|/(1+|x'|) が 1e-2 以上になる。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.integrate import solve_ivp

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
K, B0, B1 = -0.1, 1.0, 0.05
TOL = 1e-12
TAU = np.linspace(0.0, 10.0, 21)


def fields(r):
    x, y, z = r
    return (np.array([-K * x / 2, -K * y / 2, K * z]),
            np.array([B1 * z, 0.0, B0 + B1 * x]))


def ftensor(E, B):
    """F^{mu nu}（c = 1）。"""
    Ex, Ey, Ez = E
    Bx, By, Bz = B
    return np.array([[0, Ex, Ey, Ez], [-Ex, 0, Bz, -By],
                     [-Ey, -Bz, 0, Bx], [-Ez, By, -Bx, 0]], float)


def solve_tau(fun, x0, u0, tau):
    def rhs(_, y):
        E, B = fun(y[1:4])
        return np.concatenate([y[4:], ftensor(E, B) @ (ETA @ y[4:])])
    s = solve_ivp(rhs, (tau[0], tau[-1]), np.concatenate([x0, u0]), method="DOP853",
                  rtol=TOL, atol=TOL, t_eval=tau)
    assert s.success, s.message
    return s.y[:4].T, s.y[4:].T


def boost(V):
    b2 = V @ V
    g = 1 / np.sqrt(1 - b2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = -g * V
    L[1:, 1:] += (g - 1) * np.outer(V, V) / b2
    return L


def transformed_fields(V, E, B):
    g = 1 / np.sqrt(1 - V @ V)
    n = V / np.linalg.norm(V)
    Ep, Bp = E + np.cross(V, B), B - np.cross(V, E)
    E2 = n * (n @ E) + g * (Ep - n * (n @ Ep))
    B2 = n * (n @ B) + g * (Bp - n * (n @ Bp))
    return E2, B2


def solve_tprime(V, shift, t_eval, x0, p0, transform):
    Linv = boost(-V)

    def rhs(t, y):
        X = Linv @ (np.concatenate([[t], y[:3]]) - shift)
        E, B = fields(X[1:])
        if transform:
            E, B = transformed_fields(V, E, B)
        v = y[3:] / np.sqrt(1 + y[3:] @ y[3:])
        return np.concatenate([v, E + np.cross(v, B)])
    s = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, p0]), method="DOP853",
                  rtol=TOL, atol=TOL, t_eval=t_eval)
    assert s.success, s.message
    return s.y[:3].T


def run_stream(seq):
    rng = np.random.default_rng(seq)
    rows = []
    for _ in range(8):
        n = rng.normal(size=3)
        V = rng.uniform(0.3, 0.8) * n / np.linalg.norm(n)
        shift = rng.uniform(-1, 1, 4)
        r0 = rng.uniform(-0.5, 0.5, 3)
        w = rng.normal(scale=0.5, size=3)
        x0 = np.concatenate([[0.0], r0])
        u0 = np.concatenate([[np.sqrt(1 + w @ w)], w])
        X, U = solve_tau(fields, x0, u0, TAU)
        mass = np.max(np.abs(np.einsum("ni,ij,nj->n", U, ETA, U) + 1))
        L = boost(V)
        Xp = X @ L.T + shift
        up0 = L @ u0
        errs = []
        for transform in (True, False):
            r = solve_tprime(V, shift, Xp[:, 0], Xp[0, 1:], up0[1:], transform)
            d = np.linalg.norm(r - Xp[:, 1:], axis=1)
            errs.append(np.max(d / (1 + np.linalg.norm(Xp[:, 1:], axis=1))))

        # C3(a) 一様な電場、静止から
        a = rng.uniform(0.1, 0.5)
        Xa, _ = solve_tau(lambda r: (np.array([a, 0, 0]), np.zeros(3)),
                          np.zeros(4), np.array([1.0, 0, 0, 0]), TAU)
        exa = np.zeros((len(TAU), 4))
        exa[:, 0] = np.sinh(a * TAU) / a
        exa[:, 1] = (np.cosh(a * TAU) - 1) / a
        ea = np.max(np.abs(Xa - exa) / (1 + np.abs(exa)))
        # C3(b) 一様な磁場（z 向き）
        Xb, _ = solve_tau(lambda r: (np.zeros(3), np.array([0, 0, 1.0])),
                          np.zeros(4), u0, TAU)
        exb = np.zeros((len(TAU), 4))
        exb[:, 0] = u0[0] * TAU
        exb[:, 1] = w[0] * np.sin(TAU) + w[1] * (1 - np.cos(TAU))
        exb[:, 2] = w[1] * np.sin(TAU) - w[0] * (1 - np.cos(TAU))
        exb[:, 3] = w[2] * TAU
        eb = np.max(np.abs(Xb - exb) / (1 + np.abs(exb)))
        rows.append((errs[0], mass, max(ea, eb), errs[1]))
    return np.array(rows)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    seqs = np.random.SeedSequence(20270102).spawn(3)
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_stream, seqs))
    ok = True
    for i, R in enumerate(results):
        c1, c2, c3 = R[:, 0].max(), R[:, 1].max(), R[:, 2].max()
        c4 = R[:, 3].min()
        passed = (c1 <= 1e-8, c2 <= 1e-9, c3 <= 1e-9, c4 >= 1e-2)
        ok &= all(passed)
        print(f"stream {i}: C1 max {c1:.2e}  C2 max {c2:.2e}  C3 max {c3:.2e}  C4 min {c4:.2e}  {passed}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
