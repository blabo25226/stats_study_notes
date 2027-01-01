"""SV3 第10章の数値実験（人工データ）。時間依存交絡のある離散時間の生存データ。

=== 実行の前に固定したこと（結果を見た後で変えない） ===
データ生成（1人分。区間 k = 0,...,4。死亡したら終わり。打ち切りはない）
  U ~ Bernoulli(0.5)（測らない）
  L_k : P(L_k=1) = expit(-0.5 + bU*U + bLA*A_{k-1} + 1.0*L_{k-1})     (A_{-1}=L_{-1}=0)
  A_k : P(A_k=1) = expit(-1.0 + bAL*L_k + 1.5*A_{k-1})
  区間 (k,k+1] の死亡 : P = expit(-3.0 + eU*U + eL*L_k - 0.5*A_k)
  本設定    : bU=1.0, bLA=-1.0, bAL=2.0, eU=1.0, eL=1.0
  交絡0設定 : bU=1.0, bLA= 0.0, bAL=0.0, eU=0.0, eL=0.0
              （A が L と U によらず、L も U も死亡に影響しないので、3法すべてが真値を推定する）
推定対象 : 5区間の死亡確率の差  Delta = P(T^{常に使う} <= 5) - P(T^{使わない} <= 5)
真値     : U と L の全経路を足し合わせて厳密に計算する。確認として、
           処置を固定した 200万人の大きな標本でも計算する（4倍の標準誤差以内なら一致とする）。
方法
  (i)   調整なし : 区間 k ごとの飽和プール回帰 logit = theta_k + beta*A_k を当てはめ、
                   常に A=1 / A=0 を代入して死亡確率を作る。
  (ii)  L を調整 : logit = theta_k + beta*A_k + gamma*L_k。常に A=a を代入し、
                   各区間のリスク集合で観測された L の割合で平均してからハザードを積む。
  (iii) 周辺構造モデル（2つの戦略で飽和）: 区間 k まで戦略どおりの人で、
                   安定化した重み sw_k = prod_{j<=k} f(A_j|A_{j-1})/f(A_j|A_{j-1},L_j)
                   （セルの割合で推定。生存者で推定）をつけた離散ハザードを積む。
反復      : 1データ n=4000 人、反復 R=300、独立なシード 20270101, 20270102, 20270103 の3つ
合格の基準: 本設定で (iii) の |平均 - 真値| <= 3*MCSE（シードごと。MCSE=反復の標準偏差/sqrt(R)）
予想      : 本設定では (i) も (ii) も偏りが正（薬の利益が小さく見える）で、3*MCSE を超える。
            (i) は状態の悪い人ほど薬を使うため。(ii) は薬が L を下げる通り道を落とし、
            L での条件づけが A と U の関連を作るため。
失敗の条件: 交絡0設定で 3法のどれかが |平均 - 真値| > 3*MCSE なら、プログラムの誤りとして不合格。
組が空などで推定できない反復は数えて報告し、除いて平均する。
"""
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

K, N, R = 5, 4000, 300
SEEDS = [20270101, 20270102, 20270103]
MAIN = dict(bU=1.0, bLA=-1.0, bAL=2.0, eU=1.0, eL=1.0)
NULL = dict(bU=1.0, bLA=0.0, bAL=0.0, eU=0.0, eL=0.0)
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def true_risk(par, a):
    """P(T^{a,...,a} <= K) を U と L の全経路の和で計算する。"""
    total = 0.0
    for u in (0, 1):
        # alive[l] = P(生存, L_{k-1}=l)
        alive = np.array([1.0, 0.0])
        for k in range(K):
            ap = a if k > 0 else 0
            new = np.zeros(2)
            for lp in (0, 1):
                q = expit(-0.5 + par["bU"] * u + par["bLA"] * ap + 1.0 * lp)
                new[1] += alive[lp] * q
                new[0] += alive[lp] * (1 - q)
            h = expit(-3.0 + par["eU"] * u + par["eL"] * np.array([0, 1]) - 0.5 * a)
            alive = new * (1 - h)
        total += 0.5 * (1 - alive.sum())
    return total


def big_sample_risk(par, a, n, rng):
    u = rng.random(n) < 0.5
    l = np.zeros(n, bool)
    dead = np.zeros(n, bool)
    for k in range(K):
        ap = a if k > 0 else 0
        l = rng.random(n) < expit(-0.5 + par["bU"] * u + par["bLA"] * ap + 1.0 * l)
        d = rng.random(n) < expit(-3.0 + par["eU"] * u + par["eL"] * l - 0.5 * a)
        dead |= d
    return dead.mean()


def simulate(par, rng):
    """人×区間の配列を返す。risk は区間の初めに生存しているか。"""
    u = rng.random(N) < 0.5
    A = np.zeros((N, K), np.int8)
    L = np.zeros((N, K), np.int8)
    D = np.zeros((N, K), np.int8)
    risk = np.zeros((N, K), bool)
    alive = np.ones(N, bool)
    ap = np.zeros(N, np.int8)
    lp = np.zeros(N, np.int8)
    for k in range(K):
        risk[:, k] = alive
        l = (rng.random(N) < expit(-0.5 + par["bU"] * u + par["bLA"] * ap + 1.0 * lp)).astype(np.int8)
        a = (rng.random(N) < expit(-1.0 + par["bAL"] * l + 1.5 * ap)).astype(np.int8)
        d = (rng.random(N) < expit(-3.0 + par["eU"] * u + par["eL"] * l - 0.5 * a)).astype(np.int8)
        L[:, k], A[:, k] = l, a
        D[:, k] = d * alive
        alive &= d == 0
        ap, lp = a, l
    return A, L, D, risk


def logistic_cells(X, n, y, iters=30):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ beta)
        score = X.T @ (y - n * p)
        info = X.T @ (X * (n * p * (1 - p))[:, None])
        step = np.linalg.solve(info, score)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            return beta
    raise RuntimeError("ロジスティック回帰が収束しない")


def estimate(A, L, D, risk):
    # セル (k, a, l) の人数と死亡数
    idx = (np.arange(K)[None, :] * 4 + A * 2 + L)
    n_c = np.bincount(idx[risk], minlength=4 * K).astype(float)
    y_c = np.bincount(idx[risk], weights=D[risk], minlength=4 * K)
    k_c = np.repeat(np.arange(K), 4)
    a_c = np.tile([0, 0, 1, 1], K)
    l_c = np.tile([0, 1, 0, 1], K)
    dum = np.eye(K)[k_c]
    keep = n_c > 0

    # (i)
    b = logistic_cells(np.column_stack([dum, a_c])[keep], n_c[keep], y_c[keep])
    est1 = np.diff([1 - np.prod(1 - expit(b[:K] + b[K] * a)) for a in (0, 1)])[0]
    # (ii)
    b = logistic_cells(np.column_stack([dum, a_c, l_c])[keep], n_c[keep], y_c[keep])
    pl = n_c.reshape(K, 2, 2).sum(axis=1)
    pl = pl[:, 1] / pl.sum(axis=1)
    est2 = []
    for a in (0, 1):
        h0 = expit(b[:K] + b[K] * a)
        h1 = expit(b[:K] + b[K] * a + b[K + 1])
        est2.append(1 - np.prod(1 - ((1 - pl) * h0 + pl * h1)))
    est2 = est2[1] - est2[0]
    # (iii) 安定化した重み
    Ap = np.concatenate([np.zeros((N, 1), np.int8), A[:, :-1]], axis=1)
    sw = np.ones((N, K))
    for k in range(K):
        r = risk[:, k]
        c = np.bincount((Ap[r, k] * 4 + L[r, k] * 2 + A[r, k]), minlength=8).astype(float).reshape(2, 2, 2)
        den = c / np.maximum(c.sum(axis=2, keepdims=True), 1)
        m = c.sum(axis=1)
        num = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        sw[r, k] = num[Ap[r, k], A[r, k]] / den[Ap[r, k], L[r, k], A[r, k]]
        sw[~r, k] = 1.0
    sw = np.cumprod(sw, axis=1)
    est3 = []
    for a in (0, 1):
        follow = np.cumprod(A == a, axis=1).astype(bool) & risk
        num = np.where(follow, sw * D, 0.0).sum(axis=0)
        den = np.where(follow, sw, 0.0).sum(axis=0)
        if np.any(den == 0):
            return None
        est3.append(1 - np.prod(1 - num / den))
    est3 = est3[1] - est3[0]
    w = sw[risk]
    return (est1, est2, est3, w.max(), w.mean(), np.quantile(w, 0.99))


def run_seed(args):
    name, par, seed = args
    rows, bad = [], 0
    for ss in np.random.SeedSequence(seed).spawn(R):
        out = estimate(*simulate(par, np.random.default_rng(ss)))
        if out is None:
            bad += 1
        else:
            rows.append(out)
    return name, seed, np.array(rows), bad


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    truth = {}
    ok = True
    for name, par in (("main", MAIN), ("null", NULL)):
        risks = [true_risk(par, a) for a in (0, 1)]
        truth[name] = risks[1] - risks[0]
        rng = np.random.default_rng(20261299)
        for a, r in zip((0, 1), risks):
            big = big_sample_risk(par, a, 2_000_000, rng)
            se = np.sqrt(r * (1 - r) / 2_000_000)
            print(f"{name} a={a}: 厳密 {r:.5f} 大標本 {big:.5f} 差/SE {(big - r) / se:.2f}")
            ok &= abs(big - r) <= 4 * se
        print(f"{name} 真値 Delta = {truth[name]:.5f}")
    jobs = [(n, p, s) for n, p in (("main", MAIN), ("null", NULL)) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run_seed, jobs))
    keep = {}
    for name, seed, rows, bad in res:
        keep.setdefault(name, []).append(rows)
        mean = rows[:, :3].mean(axis=0)
        sd = rows[:, :3].std(axis=0, ddof=1)
        mcse = sd / np.sqrt(len(rows))
        z = (mean - truth[name]) / mcse
        print(f"{name} seed={seed} 除外={bad}")
        for j, lab in enumerate(("(i)", "(ii)", "(iii)")):
            print(f"   {lab}: 平均 {mean[j]: .5f} 偏り {mean[j]-truth[name]: .5f} SD {sd[j]:.4f} MCSE {mcse[j]:.5f} z {z[j]: .2f}")
        print(f"   重み: 最大の中央値 {np.median(rows[:,3]):.2f} 最大の最大 {rows[:,3].max():.2f} 平均 {rows[:,4].mean():.4f} 99%点 {rows[:,5].mean():.2f}")
        if name == "main":
            good = abs(z[2]) <= 3
            print("   合格(iii)" if good else "   不合格(iii)")
            ok &= good
        else:
            good = np.all(np.abs(z) <= 3)
            print("   交絡0: 一致" if good else "   交絡0: 不一致")
            ok &= good
    for name, lst in keep.items():
        all_ = np.concatenate(lst)
        m = all_[:, :3].mean(axis=0)
        s = all_[:, :3].std(axis=0, ddof=1)
        print(f"{name} 3シード合計 n={len(all_)}: 平均 {np.round(m,4)} SD {np.round(s,4)} MCSE {np.round(s/np.sqrt(len(all_)),5)}")
        print(f"   重み: 最大 {all_[:,3].max():.2f} 最大の中央値 {np.median(all_[:,3]):.2f} 平均 {all_[:,4].mean():.4f} 99%点 {all_[:,5].mean():.2f}")
    figure(np.concatenate(keep["main"]), truth["main"])
    print("判定:", "合格" if ok else "不合格")
    return 0 if ok else 1


def figure(rows, truth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    labels = ["(i) 調整なし", "(ii) Lを調整", "(iii) 重みつきMSM"]
    colors = ["#A12A2A", "#B35C00", "#1F4E79"]
    bins = np.linspace(rows[:, :3].min(), rows[:, :3].max(), 55)
    for j in range(3):
        ax.hist(rows[:, j], bins=bins, histtype="stepfilled", alpha=0.45, color=colors[j], label=labels[j])
    ax.axvline(truth, color="black", linestyle="--", linewidth=1)
    ax.text(truth, ax.get_ylim()[1] * 0.97, " 真値", va="top", fontsize=9)
    ax.set_xlabel("死亡確率の差の推定値（常に使う − 使わない）", fontsize=9)
    ax.set_ylabel("反復の数", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch10_sim.pdf")


if __name__ == "__main__":
    sys.exit(main())
