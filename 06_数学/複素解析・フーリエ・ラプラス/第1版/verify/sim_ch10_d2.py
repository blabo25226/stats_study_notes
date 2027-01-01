"""演習10.11（enshu:10-D2）の解答にある数値：実軸の雑音つきの値から f を復元する。

使い方: python verify/sim_ch10_d2.py   （数分かかる）

実行の前に固定した設定（結果を見た後に変えない）:
  - データ: s = 1, ..., 20 の F(s) に、独立な正規雑音（標準偏差 tau = 1e-4）
  - 基底: [0, 12] を幅 h = 0.1 で区切った折れ線（頂点の値 alpha_j >= 0、t > 12 では 0）
  - 目的関数: sum ((F_m - (A alpha)_m)/tau)^2 + lambda * sum (2階差分)^2 / h^3
  - lambda: 1e-10 から 1e8 まで 10^0.25 刻み。残差の2乗和が max(20, 1.1 r_min) 以下になる最大のもの
    （r_min は lambda = 1e-10 のときの残差の2乗和）
  - 試行 30 回、シード 20261226。条件を比べるときは同じ雑音を使う
  - 指標: [0,5] の最大絶対誤差（平均と標準偏差）、相対 L2 誤差（中央値と最大）
  - 比較: h = 0.2, 0.05。選んだ lambda の 0.1 倍と 10 倍。基底に合わない例（角をならした指示関数）
これは測定で、定理の根拠でも合否の検定でもない。
経過: 最初の規則は「残差の2乗和が 20 以下」だった。14 回目の試行で、非負の制約のためにどの lambda でも
20 以下にならず停止したので、上の規則に直した。次の実行では lambda が上限 1e2 に張り付いたので、
上限を 1e8 に広げた（どちらもシードと他の設定は変えていない）。
"""
import sys

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import nnls

SEED, REPS, TAU, TMAX = 20261226, 30, 1e-4, 12.0
S = np.arange(1, 21, dtype=float)
LAMS = 10 ** np.arange(-10, 8.01, 0.25)
TT = np.linspace(0, 5, 5001)


def f1(t):
    return t * np.exp(-t)


def f2(t):
    return 1 / (1 + np.exp(-(t - 1) / 0.1)) - 1 / (1 + np.exp(-(t - 2) / 0.1))


def data(name):
    if name == "f1":
        return 1 / (S + 1) ** 2
    return np.array([quad(lambda t: np.exp(-s * t) * f2(t), 0, 40, points=[1, 2], limit=200)[0] for s in S])


def design(h):
    J = round(TMAX / h)
    node = h * np.arange(J + 1)
    s = S[:, None]
    A = np.exp(-s * node) * 2 * (np.cosh(s * h) - 1) / (s**2 * h)
    A[:, 0] = 1 / S - (1 - np.exp(-S * h)) / (S**2 * h)
    A[:, -1] = np.exp(-S * TMAX) * ((np.exp(S * h) - 1) / (S**2 * h) - 1 / S)
    D = np.diff(np.eye(J + 1), 2, axis=0) / h**1.5
    return node, A, D


def solve(A, D, F, lam):
    M = np.vstack([A / TAU, np.sqrt(lam) * D])
    b = np.concatenate([F / TAU, np.zeros(len(D))])
    alpha = nnls(M, b, maxiter=50 * A.shape[1])[0]
    return alpha, np.sum(((A @ alpha - F) / TAU) ** 2)


def choose(A, D, F):
    """残差の2乗和が max(20, 1.1 r_min) 以下になる最大の lambda（大きい方から調べる）。"""
    alpha0, r_min = solve(A, D, F, LAMS[0])
    target = max(len(S), 1.1 * r_min)
    # 残差は lambda について減らないので、格子を二分探索する
    lo, hi, best = 0, len(LAMS), alpha0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        alpha, res = solve(A, D, F, LAMS[mid])
        if res <= target:
            lo, best = mid, alpha
        else:
            hi = mid
    return LAMS[lo], best, r_min


def run(name, h, factor=1.0):
    node, A, D = design(h)
    clean = data(name)
    truth = (f1 if name == "f1" else f2)(TT)
    rng = np.random.default_rng(SEED)
    noise = TAU * rng.standard_normal((REPS, len(S)))
    sup, rel, lams, over = [], [], [], 0
    for k in range(REPS):
        F = clean + noise[k]
        lam, alpha, r_min = choose(A, D, F)
        over += r_min > len(S)
        if factor != 1.0:
            alpha = solve(A, D, F, lam * factor)[0]
        err = np.interp(TT, node, alpha) - truth
        sup.append(np.abs(err).max())
        rel.append(np.linalg.norm(err) / np.linalg.norm(truth))
        lams.append(lam)
    print(f"{name} h={h:<4} lambda x{factor:<4} sup mean={np.mean(sup):.3f} sd={np.std(sup, ddof=1):.3f} "
          f"relL2 med={np.median(rel):.3f} max={np.max(rel):.3f} "
          f"lambda med={np.median(lams):.1e} [{min(lams):.1e}, {max(lams):.1e}] r_min>20: {over}/{REPS}")


def main() -> int:
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    # 離散化の確認：折れ線の変換の式を、直接の数値積分と比べる
    node, A, _ = design(0.1)
    for m, j in ((0, 0), (4, 7), (19, len(node) - 1)):
        hat = np.eye(len(node))[j]
        lo, hi = max(node[j] - 0.1, 0), min(node[j] + 0.1, TMAX)
        num = quad(lambda t: np.exp(-S[m] * t) * np.interp(t, node, hat), lo, hi, points=[node[j]])[0]
        assert abs(num - A[m, j]) <= 1e-9 * max(num, 1e-300), (m, j, num, A[m, j])
    for name in ("f1", "f2"):
        run(name, 0.1)
    for h in (0.2, 0.05):
        run("f1", h)
    for factor in (0.1, 10.0):
        run("f1", 0.1, factor)
    return 0


if __name__ == "__main__":
    sys.exit(main())
