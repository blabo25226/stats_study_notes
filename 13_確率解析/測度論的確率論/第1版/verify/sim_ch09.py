"""PR2 第9章：ガウス系の数値実験と図 fig:09-sim。

目的：本文の次の主張を乱数で検査する（証明の代わりではない）。
  (A) 共分散行列 (t_i ∧ t_j) のコレスキー分解 L から作った X=LZ の共分散が s∧t になること（15組）。
  (B) (A) の X から B_t = X_t - t X_1 を作ると、共分散が s∧t - st になること（6組）。
  (C) 共分散 e^{-theta|t-s|}（theta=2）のコレスキー分解による標本の共分散（3組）。
  (D) 残差 R = X_{1/2} - (X_{1/4}+X_{3/4})/2 について、Var(R)=1/8、E[R X_{1/4}]=0、
      E[R^2 (X_{1/4}+X_{3/4})^2] = (1/8)(3/2)（R が X_{1/4}, X_{3/4} と独立なら成り立つ値）。
  (E) 同時にガウスでない組 Y = eps X：P(X+Y=0)=1/2、E[X^2 Y^2]=3（独立なら 1 になるはずの値）。
  理論値の導出箇所は本文の thm:indep9, thm:cond9, reidai:09-2, cex:epsx。

設定（結果を見る前に固定した）
  シード 20261229。独立な 40 系列（SeedSequence.spawn）、並列。反復数 N=20万。
  格子は t_k=k/200（k=1,...,200）。平均は 0 と分かっているので、共分散は積の平均で推定する。
  格子の上の分布は正確に作れるので、時間離散化の誤差はない。誤差は統計誤差と丸め誤差だけである。

合否の基準（結果を見る前に固定した）
  比較は 15+6+3+3+2=29 個。|推定値-理論値| <= z SE、z は両側確率 0.005/29 の値。
  分解能：SE <= 0.02|理論値|。理論値が 0 の E[R X_{1/4}] では、SE <= 0.02 sqrt(Var(R)Var(X_{1/4}))。
  失敗条件の確認：(E) の E[X^2 Y^2] は、独立とした値 1 から z SE を超えて離れること。

出力：標準出力の表と、図 ../figs/ch09_gauss.pdf（図は合否の判定に使わない）。
使い方: python sim_ch09.py
"""
import pathlib
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy
from scipy import stats

SEED, STREAMS, K, N, M, THETA = 20261229, 40, 29, 200_000, 200, 2.0
Z = stats.norm.isf(0.005 / K / 2)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch09_gauss.pdf"
T = np.arange(1, M + 1) / M
IDX = np.array([20, 50, 100, 150, 200]) - 1          # t=0.1,0.25,0.5,0.75,1
L_BM = np.linalg.cholesky(np.minimum.outer(T, T))
L_OU = np.linalg.cholesky(np.exp(-THETA * np.abs(np.subtract.outer(T, T))))


def stat(x):
    """和と2乗和（あとで平均と標準誤差にする）"""
    return np.array([x.sum(), (x * x).sum()])


def block(ss):
    rng = np.random.default_rng(ss)
    r = N // STREAMS
    X = rng.standard_normal((r, M)) @ L_BM.T
    out = []
    P = X[:, IDX]
    for i in range(5):
        for j in range(i, 5):
            out.append(stat(P[:, i] * P[:, j]))
    B = X[:, IDX[1:4]] - T[IDX[1:4]] * X[:, [M - 1]]
    for i in range(3):
        for j in range(i, 3):
            out.append(stat(B[:, i] * B[:, j]))
    U = (rng.standard_normal((r, M)) @ L_OU.T)[:, IDX[1:4]]
    for j in range(3):
        out.append(stat(U[:, 0] * U[:, j]))
    R = P[:, 2] - (P[:, 1] + P[:, 3]) / 2
    out += [stat(R * R), stat(R * P[:, 1]), stat(R * R * (P[:, 1] + P[:, 3]) ** 2)]
    x = rng.standard_normal(r)
    y = x * (2 * rng.integers(0, 2, r) - 1)
    out += [stat((x + y == 0).astype(float)), stat(x * x * y * y)]
    return np.array(out), X.T @ X[:, IDX[1:4]]


def theory():
    t = T[IDX]
    rows = [(f"min  s={t[i]:.2f} t={t[j]:.2f}", min(t[i], t[j]), None) for i in range(5) for j in range(i, 5)]
    b = t[1:4]
    rows += [(f"bridge s={b[i]:.2f} t={b[j]:.2f}", b[i] - b[i] * b[j], None) for i in range(3) for j in range(i, 3)]
    rows += [(f"exp  s=0.25 t={b[j]:.2f}", float(np.exp(-THETA * (b[j] - b[0]))), None) for j in range(3)]
    rows += [("Var(R)", 1 / 8, None), ("E[R X_{1/4}]", 0.0, float(np.sqrt(1 / 8 * 1 / 4))),
             ("E[R^2 (X_{1/4}+X_{3/4})^2]", 1 / 8 * 1.5, None)]
    rows += [("P(X+Y=0)", 0.5, None), ("E[X^2 Y^2]", 3.0, None)]
    return rows


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"seed={SEED}, streams={STREAMS}, N={N}, z={Z:.3f}")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(block, np.random.SeedSequence(SEED).spawn(STREAMS)))
    S = sum(o[0] for o in res)
    cov = sum(o[1] for o in res) / N
    rows = theory()
    assert len(rows) == K == len(S)
    ok, worst = True, 0.0
    for (nm, th, scale), (a, b) in zip(rows, S):
        m = a / N
        se = np.sqrt((b / N - m * m) / (N - 1))
        d = abs(m - th) / se
        good = d <= Z and se <= 0.02 * (abs(th) if scale is None else scale)
        ok &= bool(good)
        worst = max(worst, d)
        print(f"{nm:28s} est={m:.5f} theory={th:.5f} SE={se:.5f} |diff|/SE={d:.2f} {'ok' if good else 'NG'}")
    print(f"max |diff|/SE = {worst:.2f}")
    m = S[-1][0] / N
    se = np.sqrt((S[-1][1] / N - m * m) / (N - 1))
    ok &= bool(abs(m - 1) > Z * se)
    draw(cov)
    if not ok:
        sys.exit("FAILED")
    print("sim_ch09: ok")


def draw(cov):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    blue, orange, green = "#1F4E79", "#B35C00", "#2E6B30"
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(STREAMS + 1)[-1])
    t0 = np.concatenate([[0], T])
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    W = rng.standard_normal((6, M)) @ L_BM.T
    for k, w in enumerate(W):
        ax[0].plot(t0, np.concatenate([[0], w]), lw=0.8, color=[blue, orange, green][k % 3], alpha=1.0 if k < 3 else 0.5)
    ax[0].set(xlabel="$t$", title="$K(s,t)=s\\wedge t$ の標本道（6本）")
    for j, (s, c) in enumerate(zip((0.25, 0.5, 0.75), (blue, orange, green))):
        ax[1].plot(t0, np.minimum(s, t0), color=c, lw=1.0)
        ax[1].plot(T[9::10], cov[9::10, j], "o", ms=2.6, color=c)
        ax[1].text(1.02, s, f"$s={s}$", color=c, fontsize=8, va="center")
    ax[1].set(xlabel="$t$", title="共分散の推定値（点）と $s\\wedge t$（線）", xlim=(0, 1.27), ylim=(0, 0.85),
              xticks=[0, 0.5, 1])
    h = np.subtract.outer(T, T)
    z = rng.standard_normal((2, M))
    ell = 0.2
    lam, Q = np.linalg.eigh(np.exp(-h * h / (2 * ell * ell)))   # 数値的に特異なので固有値で作る
    A = Q * np.sqrt(np.clip(lam, 0, None))
    Le = np.linalg.cholesky(np.exp(-np.abs(h) / ell))
    ax[2].plot(T, Le @ z[0], color=blue, lw=0.8)
    ax[2].plot(T, A @ z[1], color=orange, lw=1.5)
    ax[2].set(xlabel="$t$", title="分散 1 の2つの共分散関数")
    for v in ax:
        v.title.set_fontsize(9)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
