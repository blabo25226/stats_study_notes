"""PH2 第4章 4.8節の数値実験：一様な電場の中の誘電体球を差分法で解く（乱数は使わない）。

phi = f(r) cos(theta) とおくと (eps_r r^2 f')' = 2 eps_r f。R = 1、E0 = 1、0 <= r <= L = 4、
球の中の eps_r = 78.30、外は 1。f(0) = 0、f(L) = 解析解の値。中心に最も近い格子点の -f(h)/h を
3/(eps_r + 2) と比べる（球の中の解は r に比例するので、この比が中の電場）。

実行の前に決めた合否の基準
  方式A（面の eps_r を面の位置で与える。境界 r = 1 は格子点）:
    h を半分にするたびの誤差の次数が 1.8〜2.2 なら合格。
  方式B（境界の格子点に内側の値を割り当て、面の eps_r を両端の点の値の算術平均にする）:
    次数は 0.8〜1.2 と予想する。この範囲から外れれば失敗とする。
    （実行前の理由づけ「境界の半径が h/2 ずれる」は誤り。中の場は半径によらない。
      実際には面 r = 1 + h/2 の値が (78.30+1)/2 になり、区間 [1, 1+h] に中間の
      誘電率の薄い層が付くので、誤差が h に比例する。）
  格子: N = 20, 40, 80, 160（h = 1/N）。
"""
import numpy as np
from scipy.linalg import solve_banded

EPS_IN, E0, R, L = 78.30, 1.0, 1.0, 4.0
EXACT = 3.0 * E0 / (EPS_IN + 2.0)


def solve(N, method):
    h = R / N
    M = int(round(L / h))
    r = h * np.arange(M + 1)
    faces = r[:-1] + h / 2
    if method == "A":
        eps_face = np.where(faces < R, EPS_IN, 1.0)
    else:
        eps_node = np.where(np.arange(M + 1) <= N, EPS_IN, 1.0)
        eps_face = 0.5 * (eps_node[:-1] + eps_node[1:])
    k = eps_face * faces**2 / h                      # 面の流れの係数
    i = np.arange(1, M)
    # セル [r_i - h/2, r_i + h/2] の 2 * 積分 eps dr（面の値で左右半分ずつ）
    sink = 2.0 * (eps_face[i - 1] + eps_face[i]) * h / 2
    diag = -(k[i - 1] + k[i]) - sink
    lower, upper = k[i - 1], k[i]
    fL = -E0 * L + (EPS_IN - 1) / (EPS_IN + 2) * E0 * R**3 / L**2
    rhs = np.zeros(M - 1)
    rhs[-1] = -upper[-1] * fL
    ab = np.zeros((3, M - 1))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    f = solve_banded((1, 1), ab, rhs)
    return -f[0] / h


if __name__ == "__main__":
    ok = True
    for method, lo, hi in (("A", 1.8, 2.2), ("B", 0.8, 1.2)):
        prev = None
        for N in (20, 40, 80, 160):
            err = abs(solve(N, method) / EXACT - 1.0)
            order = np.log2(prev / err) if prev else None
            if order is not None:
                ok &= lo <= order <= hi
            print(method, N, f"{err:.3e}", "" if order is None else f"{order:.3f}")
            prev = err
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
