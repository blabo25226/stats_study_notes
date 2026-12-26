"""E7: 回転するOU過程の識別不能性と、正則化した最適輸送（第9章）。

モデル: dX = (-X + nu G X) dt + sqrt(2 D) dW, G = [[0,-1],[1,0]], D = 0.5。
定常分布は N(0, D E)。遷移は厳密: X_{t+h} | X_t = x ~ N(e^{-h} R(nu h) x, D(1-e^{-2h}) E)。

理論値（本文の節9.2と節9.7）
  定常共分散 D E（nu によらない）。
  E[X_{t+tau} X_t^T] = D e^{-tau} R(nu tau)。
  nu と nu + 2 pi/Delta の遷移行列は一致する。
  独立な2時点の標本の間の正則化最適輸送の回転の量の平均は 0、
  同じ個体を追った対の回転の量の平均は 2 D e^{-Delta} sin(nu Delta)。

合否の基準（実行前に固定。結果を見て変えない）
  C1: nu = 0, 2, 7 でリヤプノフ方程式の解と D E の差の最大が 1e-10 未満。
  C2: 独立な 200000 組 (X_0, X_tau), tau = 0.4 の 4 成分の相互モーメントが、
      nu = 0, 2, 7 のすべてで理論値から標準誤差の 4 倍以内。
  C3: Delta = 0.5 で nu = 1 と 1 + 2 pi/Delta の遷移行列の差の最大が 1e-12 未満。
  C4: nu = 2, Delta = 0.5, 各時点 300 個の独立な標本、コスト |x-y|^2、
      正則化の強さ eps = 0.5、200 回の繰り返し。
      (a) シンクホーンの周辺の誤差の最大が 1e-8 未満。
      (b) 最適輸送の回転の量の平均が 0 から標準誤差の 4 倍以内。
      (c) 同じ個体を追った対の回転の量の平均が理論値から標準誤差の 4 倍以内。
シード 20261240。失敗条件に当たれば非 0 で終わる。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

SEED = 20261240
D = 0.5
G = np.array([[0.0, -1.0], [1.0, 0.0]])
TAU, DELTA, EPS = 0.4, 0.5, 0.5
NPTS, REPS = 300, 200
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def step(rng, x, nu, h):
    m = math.exp(-h) * x @ rot(nu * h).T
    return m + math.sqrt(D * (1 - math.exp(-2 * h))) * rng.standard_normal(x.shape)


def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def sinkhorn(x, y, eps, tol=1e-9, maxit=20000):
    """一様な重みの点群の間の、エントロピーで正則化した最適輸送の行列。"""
    n, m = len(x), len(y)
    c = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    k = np.exp(-c / eps)
    u, v = np.ones(n), np.ones(m)
    for it in range(maxit):
        u = (1 / n) / (k @ v)
        v = (1 / m) / (k.T @ u)
        if it % 10 == 9:
            err = np.abs(u * (k @ v) - 1 / n).max()
            if err < tol:
                break
    p = u[:, None] * k * v[None, :]
    err = max(np.abs(p.sum(1) - 1 / n).max(), np.abs(p.sum(0) - 1 / m).max())
    return p, err


def rot_stat(p, x, y):
    return float(x[:, 0] @ p @ y[:, 1] - x[:, 1] @ p @ y[:, 0])


def one_rep(seed):
    rng = np.random.default_rng(seed)
    nu = 2.0
    x0 = math.sqrt(D) * rng.standard_normal((NPTS, 2))
    # 同じ個体を追った対
    x1 = step(rng, x0, nu, DELTA)
    tracked = float(np.mean(x0[:, 0] * x1[:, 1] - x0[:, 1] * x1[:, 0]))
    # 別の個体を測った2時点目（分布は定常分布）
    y = step(rng, math.sqrt(D) * rng.standard_normal((NPTS, 2)), nu, DELTA)
    p, err = sinkhorn(x0, y, EPS)
    return rot_stat(p, x0, y), tracked, err


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4))
    for col, nu in enumerate((0.0, 4.0)):
        rng = np.random.default_rng(SEED + 1)
        cloud = math.sqrt(D) * rng.standard_normal((500, 2))
        ax[0, col].scatter(cloud[:, 0], cloud[:, 1], s=5, alpha=0.5, color="#1F4E79")
        ax[0, col].set_title(f"1時点の分布（ν={nu:g}）", fontsize=10)
        x = np.array([[1.4, 0.0]])
        path = [x[0]]
        for _ in range(150):
            x = step(rng, x, nu, 0.01)
            path.append(x[0])
        path = np.array(path)
        ax[1, col].plot(path[:, 0], path[:, 1], lw=0.8, color="#A12A2A")
        ax[1, col].plot(*path[0], "ko", ms=5)
        ax[1, col].plot(*path[-1], "ks", ms=5)
        ax[1, col].set_title(f"1個体の道（ν={nu:g}、0≦t≦1.5）", fontsize=10)
    for a in ax.ravel():
        a.set_xlim(-2.4, 2.4)
        a.set_ylim(-2.4, 2.4)
        a.set_aspect("equal")
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ch09_rot.pdf")
    plt.close(fig)

    # 乗法的な雑音の例
    x = np.linspace(-3.5, 3.5, 1401)
    h = 1 + 3 * np.exp(-x**2)
    integ = np.concatenate([[0], np.cumsum((x[1:] / h[1:] + x[:-1] / h[:-1]) / 2 * np.diff(x))])
    logp = -np.log(h) - integ
    p = np.exp(logp)
    p /= ((p[1:] + p[:-1]) / 2 * np.diff(x)).sum()
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.5))
    ax[0].plot(x, h, color="#555555")
    ax[0].set_title("拡散係数の半分 h(x)", fontsize=10)
    ax[1].plot(x, x**2 / 2, color="#2E6B30", label="U(x)")
    phi = -np.log(p)
    ax[1].plot(x, phi - phi.min(), color="#A12A2A", ls="--", label="-log p（定数をずらす）")
    ax[1].set_ylim(0, 4)
    ax[1].legend(fontsize=7)
    ax[1].set_title("ポテンシャルと -log p", fontsize=10)
    ax[2].plot(x, p, color="#1F4E79")
    ax[2].set_title("定常密度 p", fontsize=10)
    for a in ax:
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ch09_mult.pdf")
    plt.close(fig)


def main():
    import scipy
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    fail = []
    # C1
    worst = 0.0
    for nu in (0.0, 2.0, 7.0):
        a = -np.eye(2) + nu * G
        s = solve_continuous_lyapunov(a, -2 * D * np.eye(2))
        worst = max(worst, np.abs(s - D * np.eye(2)).max())
    print(f"C1 max|Sigma-DE| = {worst:.2e}")
    if not worst < 1e-10:
        fail.append("C1")
    # C2
    rng = np.random.default_rng(SEED)
    n = 200000
    worst_z = 0.0
    for nu in (0.0, 2.0, 7.0):
        x0 = math.sqrt(D) * rng.standard_normal((n, 2))
        x1 = step(rng, x0, nu, TAU)
        prod = x1[:, :, None] * x0[:, None, :]
        theory = D * math.exp(-TAU) * rot(nu * TAU)
        mean = prod.mean(0)
        se = prod.std(0, ddof=1) / math.sqrt(n)
        worst_z = max(worst_z, np.abs((mean - theory) / se).max())
        print(f"C2 nu={nu:g} E[X2(t+tau)X1(t)]={mean[1,0]:.4f} theory={theory[1,0]:.4f} se={se[1,0]:.4f}")
    print(f"C2 max|z| = {worst_z:.2f}")
    if not worst_z <= 4:
        fail.append("C2")
    # C3
    def trans(nu):
        return expm((-np.eye(2) + nu * G) * DELTA)

    diff = np.abs(trans(1.0) - trans(1.0 + 2 * math.pi / DELTA)).max()
    print(f"C3 diff = {diff:.2e}")
    if not diff < 1e-12:
        fail.append("C3")
    # C4
    seeds = np.random.SeedSequence(SEED).spawn(REPS)
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = np.array(list(ex.map(one_rep, seeds, chunksize=4)))
    ot, tr, err = out[:, 0], out[:, 1], out[:, 2]
    truth = 2 * D * math.exp(-DELTA) * math.sin(2.0 * DELTA)
    se_ot = ot.std(ddof=1) / math.sqrt(REPS)
    se_tr = tr.std(ddof=1) / math.sqrt(REPS)
    print(f"C4a max marginal error = {err.max():.1e}")
    print(f"C4b OT   mean={ot.mean():+.5f} se={se_ot:.5f} sd={ot.std(ddof=1):.4f} theory=0")
    print(f"C4c pair mean={tr.mean():+.5f} se={se_tr:.5f} sd={tr.std(ddof=1):.4f} theory={truth:.5f}")
    if not err.max() < 1e-8:
        fail.append("C4a")
    if not abs(ot.mean()) <= 4 * se_ot:
        fail.append("C4b")
    if not abs(tr.mean() - truth) <= 4 * se_tr:
        fail.append("C4c")
    figure()
    print("FAIL" if fail else "ALL PASS", fail)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
