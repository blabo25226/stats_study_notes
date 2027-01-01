"""第3章 数値実験：4元運動量の保存、不変質量、2体崩壊のエネルギー分布

【実行前に固定した仕様・合格基準・失敗条件】
- 単位は c = 1。質量・運動量・エネルギーは同じ単位。
- 乱数は SeedSequence(20270103).spawn(3) の独立な3系統。系統ごとに事象 N = 200 000 個。
- (i-a) 2体崩壊：M = 5, m1 = 1, m2 = 2。重心系で向きは球面上一様。
  2体散乱：m1 = 1, m2 = 2、重心系の運動量の大きさ 3、入射と放出の向きは独立に一様。
  事象ごとに、向きは一様、速さは [0, 0.99] の一様乱数のブーストで別の系に移す。
  合格 A1: 移した系で |前の合計 - 後の合計| の最大成分 / 前のエネルギーの合計 <= 1e-12。
  合格 A2: 移した系の不変質量と重心系の値の相対差が <= 1e-10。
- (i-b) 親を速さ beta0 = 0.6 で +x に走らせる。粒子1のエネルギーは
  [g0 (E* - b0 q), g0 (E* + b0 q)] の一様分布になるはず。
  合格 B: 等幅 20 階級の度数がすべて N/20 から 4 sqrt(N (1/20)(19/20)) 以内。
  区間の外に出る事象が 0（丸めの幅 1e-9）。
- (ii) dp/dt = F（a = F/m = 1）を t in [0, 5] で solve_ivp（rtol=1e-12）により積分し、
  閉じた式の x(t), v(t), tau(t) と比べる。合格 C: 相対差の最大 <= 1e-9（t >= 0.1 で評価）。
- (iii) 負の対照。合格 D1: (i-a) の崩壊で、移した系の sum m v の食い違い |M V - m1 v1 - m2 v2| の
  中央値が 1e-2 以上（4元運動量は保存するのに、ニュートンの運動量は保存しない）。
  合格 D2: 合体の衝突（V = 0.6, m = 1、合体後の質量 2、U = V の系）の食い違いが
  2 m V^3 / (1 + V^2) に相対差 1e-12 以内で一致。
- 失敗条件：速さ 1 以上のブーストが混じる。向きを角度の一様乱数で作ると (i-b) が一様にならない。
NumPy と SciPy のみを使う。
"""
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp

N = 200_000


def sphere(rng, n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def vec(m, q):
    return np.concatenate([np.sqrt(m * m + np.sum(q * q, axis=1))[:, None], q], axis=1)


def boost(p, bvec):
    """p (n,4) を、座標系の速度 bvec (n,3) の系に移す"""
    b2 = np.sum(bvec * bvec, axis=1)
    g = 1 / np.sqrt(1 - b2)
    bp = np.sum(bvec * p[:, 1:], axis=1)
    e = g * (p[:, 0] - bp)
    coef = (g - 1) * bp / np.where(b2 > 0, b2, 1) - g * p[:, 0]
    return np.concatenate([e[:, None], p[:, 1:] + coef[:, None] * bvec], axis=1)


def mass(P):
    return np.sqrt(P[:, 0] ** 2 - np.sum(P[:, 1:] ** 2, axis=1))


def main():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    ok = True
    for s, seed in enumerate(np.random.SeedSequence(20270103).spawn(3)):
        rng = np.random.default_rng(seed)
        M, m1, m2 = 5.0, 1.0, 2.0
        E1 = (M**2 + m1**2 - m2**2) / (2 * M)
        q = np.sqrt(E1**2 - m1**2)
        n1 = sphere(rng, N)
        parent = vec(M, np.zeros((N, 3)))
        d1, d2 = vec(m1, q * n1), vec(m2, -q * n1)
        ni, no = sphere(rng, N), sphere(rng, N)
        in1, in2 = vec(m1, 3 * ni), vec(m2, -3 * ni)
        out1, out2 = vec(m1, 3 * no), vec(m2, -3 * no)
        b = sphere(rng, N) * rng.uniform(0, 0.99, N)[:, None]
        a1err = a2err = 0.0
        for before, after in [([parent], [d1, d2]), ([in1, in2], [out1, out2])]:
            pb = sum(boost(p, b) for p in before)
            pa = sum(boost(p, b) for p in after)
            a1err = max(a1err, np.max(np.max(np.abs(pb - pa), axis=1) / pb[:, 0]))
            M0 = mass(sum(before))
            a2err = max(a2err, np.max(np.abs(mass(pa) - M0) / M0))
        # (iii) D1
        P, p1, p2 = boost(parent, b), boost(d1, b), boost(d2, b)
        newton = M * P[:, 1:] / P[:, 0:1] - m1 * p1[:, 1:] / p1[:, 0:1] - m2 * p2[:, 1:] / p2[:, 0:1]
        d1med = np.median(np.linalg.norm(newton, axis=1))
        # (i-b)
        b0 = 0.6
        g0 = 1.25
        lab = boost(d1, np.tile([-b0, 0, 0], (N, 1)))[:, 0]
        lo, hi = g0 * (E1 - b0 * q), g0 * (E1 + b0 * q)
        outside = int(np.sum((lab < lo - 1e-9) | (lab > hi + 1e-9)))
        counts = np.histogram(lab, bins=20, range=(lo - 1e-9, hi + 1e-9))[0]
        se = np.sqrt(N * 0.05 * 0.95)
        zmax = np.max(np.abs(counts - N / 20)) / se
        passed = a1err <= 1e-12 and a2err <= 1e-10 and zmax <= 4 and outside == 0 and d1med >= 1e-2
        ok &= bool(passed)
        print(f"stream {s}: A1={a1err:.2e} A2={a2err:.2e} B zmax={zmax:.2f} outside={outside} "
              f"D1 median={d1med:.3f} -> {'PASS' if passed else 'FAIL'}")

    # (ii)
    def rhs(t, y):
        p, x, tau = y
        v = p / np.sqrt(1 + p * p)
        return [1.0, v, np.sqrt(1 - v * v)]

    t = np.linspace(0.1, 5, 50)
    sol = solve_ivp(rhs, (0, 5), [0, 0, 0], t_eval=t, rtol=1e-12, atol=1e-14)
    p, x, tau = sol.y
    err = max(np.max(np.abs(p / np.sqrt(1 + p * p) * np.sqrt(1 + t * t) / t - 1)),
              np.max(np.abs(x / (np.sqrt(1 + t * t) - 1) - 1)),
              np.max(np.abs(tau / np.arcsinh(t) - 1)))
    ok &= bool(err <= 1e-9)
    print(f"C max relative error={err:.2e}")

    # (iii) D2
    V = 0.6
    u = np.array([V, -V])
    before = np.sum((u - V) / (1 - u * V))
    after = 2 * (-V)
    diff = abs(before - after)
    rel = abs(diff / (2 * V**3 / (1 + V**2)) - 1)
    ok &= bool(rel <= 1e-12)
    print(f"D2 difference={diff:.6f} rel={rel:.1e}")
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
