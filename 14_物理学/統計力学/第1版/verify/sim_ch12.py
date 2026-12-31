"""第12章の数値実験：4スピンの逆イジング問題。

この説明は、計算を実行する前に書いた。結果を見てから基準を変えない。

目的
    P(s) ∝ exp(Σ h_i s_i + Σ_{i<j} J_ij s_i s_j)（s_i = ±1、n = 4）の真の母数 θ* を決め、
    16状態の確率から厳密に抽出した M 組のデータで、最尤推定（ニュートン法）と
    擬似尤度の推定が θ* に戻るかを調べる。あわせて、M が小さいときに最尤推定量が
    存在しない割合（失敗の条件）と、3体の項を加えた分布（モデルが正しくない場合）の
    大標本の極限を調べる。

合否（実行の前に固定）
    M = 40000。乱数は SeedSequence(20261231).spawn(3) の3本の独立な流れ。
    10個の母数 × 2つの方法 × 3本 = 60個の比較すべてで
        |推定値 - θ*| <= z SE,  z = 両側確率 0.005/60 の正規の点（約3.93）
    かつ SE <= 0.02。SE は θ* での漸近分散（最尤はフィッシャー情報量の逆行列、
    擬似尤度はサンドイッチ型）の平方根を M の平方根で割ったもの。
失敗の条件
    データの平均が、とりうる値の凸包の内部にないとき、最尤推定量は存在しない。
    内部にあるかどうかは、現れた状態の集合だけで決まるので、線形計画
    （16状態すべてに正の確率を与えて同じ平均を作れるか）で判定する。
    M = 10, 20, 40, 80, 160 で各2000組。
誤差の図
    M = 300, 1000, 3000, 10000, 30000 で各200組、10母数の平均2乗誤差の平方根の中央値。
    推定量が存在しない組は除く。
"""
import itertools
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"

n = 4
PAIRS = list(itertools.combinations(range(n), 2))
S = np.array(list(itertools.product([-1, 1], repeat=n)), float)  # 16 x 4
B = np.hstack([S, np.array([[s[i] * s[j] for i, j in PAIRS] for s in S])])  # 16 x 10
d = B.shape[1]

THETA = np.array([0.3, -0.2, 0.1, 0.0,  # h
                  0.5, -0.3, 0.0, 0.2, 0.4, -0.4])  # J12 J13 J14 J23 J24 J34

# 条件つき分布の説明変数: u_i = Z_i θ（状態ごと）
Zc = np.zeros((n, 16, d))
for i in range(n):
    Zc[i, :, i] = 1
    for a, (j, k) in enumerate(PAIRS):
        if i == j:
            Zc[i, :, n + a] = S[:, k]
        elif i == k:
            Zc[i, :, n + a] = S[:, j]


def probs(theta, extra=None):
    e = B @ theta
    if extra is not None:
        e = e + extra
    w = np.exp(e - e.max())
    return w / w.sum()


def newton(fun, x0):
    """凹な目的の最大化。fun は (値, 勾配, ヘッセ行列) を返す。"""
    x = x0.copy()
    f, g, H = fun(x)
    for _ in range(100):
        if np.abs(g).max() < 1e-10:
            return x
        step = np.linalg.solve(-H + 1e-12 * np.eye(len(x)), g)
        t = 1.0
        while True:
            f2, g2, H2 = fun(x + t * step)
            if f2 >= f - 1e-14 or t < 1e-6:
                break
            t /= 2
        x, f, g, H = x + t * step, f2, g2, H2
    raise RuntimeError("ニュートン法が収束しない")


def ml(freq):
    bbar = freq @ B

    def fun(th):
        e = B @ th
        m = e.max()
        w = np.exp(e - m)
        p = w / w.sum()
        mean = p @ B
        cov = (B * p[:, None]).T @ B - np.outer(mean, mean)
        return th @ bbar - (m + np.log(w.sum())), bbar - mean, -cov

    return newton(fun, np.zeros(d))


def pl(freq):
    def fun(th):
        f, g, H = 0.0, np.zeros(d), np.zeros((d, d))
        for i in range(n):
            u = Zc[i] @ th
            f += freq @ (S[:, i] * u - np.logaddexp(u, -u))
            g += (freq * (S[:, i] - np.tanh(u))) @ Zc[i]
            H -= (Zc[i] * (freq * (1 - np.tanh(u) ** 2))[:, None]).T @ Zc[i]
        return f, g, H

    return newton(fun, np.zeros(d))


def asymptotic_se(theta, M):
    p = probs(theta)
    mean = p @ B
    cov = (B * p[:, None]).T @ B - np.outer(mean, mean)
    se_ml = np.sqrt(np.diag(np.linalg.inv(cov)) / M)
    H = np.zeros((d, d))
    g = np.zeros((16, d))
    for i in range(n):
        u = Zc[i] @ theta
        H += (Zc[i] * (p * (1 - np.tanh(u) ** 2))[:, None]).T @ Zc[i]
        g += (S[:, i] - np.tanh(u))[:, None] * Zc[i]
    V = (g * p[:, None]).T @ g
    Hi = np.linalg.inv(H)
    se_pl = np.sqrt(np.diag(Hi @ V @ Hi) / M)
    return se_ml, se_pl


_cache = {}


def exists(support):
    """現れた状態の集合から、最尤推定量の存在を判定する。"""
    key = tuple(np.flatnonzero(support))
    if len(key) == 16:
        return True
    if key not in _cache:
        target = B[list(key)].mean(axis=0)
        # 変数 (p_1..p_16, t): t を最大化, p_k >= t, Σp = 1, B^T p = target
        c = np.r_[np.zeros(16), -1]
        A_eq = np.vstack([np.r_[np.ones(16), 0], np.hstack([B.T, np.zeros((d, 1))])])
        b_eq = np.r_[1, target]
        A_ub = np.hstack([-np.eye(16), np.ones((16, 1))])
        r = linprog(c, A_ub=A_ub, b_ub=np.zeros(16), A_eq=A_eq, b_eq=b_eq,
                    bounds=[(0, None)] * 17, method="highs")
        assert r.status == 0, r.message
        _cache[key] = -r.fun > 1e-9
    return _cache[key]


def main():
    p = probs(THETA)
    M = 40000
    z = norm.isf(0.005 / 60 / 2)
    se_ml, se_pl = asymptotic_se(THETA, M)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(20261231).spawn(3)]
    ests, worst, ok = [], 0.0, True
    for rng in streams:
        freq = rng.multinomial(M, p) / M
        assert exists(freq > 0)
        a, b = ml(freq), pl(freq)
        ests.append((a, b))
        for est, se in ((a, se_ml), (b, se_pl)):
            worst = max(worst, np.abs((est - THETA) / se).max())
            ok &= bool(np.all(np.abs(est - THETA) <= z * se) and np.all(se <= 0.02))
    print(f"z={z:.3f} worst |err|/SE={worst:.2f} max SE ml={se_ml.max():.4f} pl={se_pl.max():.4f} pass={ok}")

    rng = np.random.default_rng(np.random.SeedSequence(20261232))
    Ms_fail = [10, 20, 40, 80, 160]
    fail = []
    for m in Ms_fail:
        counts = rng.multinomial(m, p, size=2000)
        fail.append(np.mean([not exists(c > 0) for c in counts]))
    print("nonexistence", dict(zip(Ms_fail, np.round(fail, 4).tolist())))

    Ms = [300, 1000, 3000, 10000, 30000]
    rmse_ml, rmse_pl = [], []
    for m in Ms:
        e1, e2, skipped = [], [], 0
        for c in rng.multinomial(m, p, size=200):
            if not exists(c > 0):
                skipped += 1
                continue
            e1.append(np.sqrt(np.mean((ml(c / m) - THETA) ** 2)))
            e2.append(np.sqrt(np.mean((pl(c / m) - THETA) ** 2)))
        rmse_ml.append(np.median(e1))
        rmse_pl.append(np.median(e2))
        print(f"M={m} median rmse ml={rmse_ml[-1]:.4f} pl={rmse_pl[-1]:.4f} skipped={skipped}")

    # モデルが正しくない場合: 3体の項 K s1 s2 s3 (K = 0.8) を加えた分布の大標本の極限
    q = probs(THETA, extra=0.8 * S[:, 0] * S[:, 1] * S[:, 2])
    a, b = ml(q), pl(q)
    print(f"misspecified max|ml-pl|={np.abs(a - b).max():.4f}")

    names = [f"$h_{i+1}$" for i in range(n)] + [f"$J_{{{i+1}{j+1}}}$" for i, j in PAIRS]
    rows = []
    for k, name in enumerate(names):
        cells = [f"{THETA[k]:+.1f}" if THETA[k] else "0.0"]
        cells += [f"{e[0][k]:+.3f}" for e in ests]
        cells += [f"{e[1][k]:+.3f}" for e in ests]
        cells += [f"{se_ml[k]:.4f}", f"{se_pl[k]:.4f}"]
        rows.append(name + " & " + " & ".join(f"${c}$" for c in cells) + r" \\")
    table = "\n".join([
        r"\begin{table}[!htb]",
        r"\centering\footnotesize",
        r"\caption{逆イジングの推定値（$M_{\mathrm d}=40000$、3つの独立な乱数の流れ）と漸近の標準誤差。流れは\texttt{SeedSequence(20261231).spawn(3)}で作った（非存在の割合と\cref{fig:12-sim}は\texttt{SeedSequence(20261232)}）。}\label{tab:12-sim}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{最尤} & \multicolumn{3}{c}{擬似尤度} & \multicolumn{2}{c}{SE} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
        r"母数 & 真値 & 1 & 2 & 3 & 1 & 2 & 3 & 最尤 & 擬似 \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]) + "\n"
    (FIGS / "ch12_table.tex").write_text(table, encoding="utf-8")

    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax[0].loglog(Ms, rmse_ml, "o-", label="最尤")
    ax[0].loglog(Ms, rmse_pl, "s--", label="擬似尤度")
    ax[0].loglog(Ms, rmse_ml[0] * np.sqrt(Ms[0] / np.array(Ms)), ":", color="gray", label=r"$\propto M_{\mathrm{d}}^{-1/2}$")
    ax[0].set_xlabel(r"$M_{\mathrm{d}}$")
    ax[0].set_ylabel("誤差（中央値）")
    ax[0].set_yticks([0.01, 0.02, 0.05], ["0.01", "0.02", "0.05"])
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].legend(fontsize=8)
    ax[1].semilogx(Ms_fail, fail, "o-", color="C3")
    ax[1].set_xticks(Ms_fail, [str(m) for m in Ms_fail])
    ax[1].minorticks_off()
    ax[1].set_xlabel(r"$M_{\mathrm{d}}$")
    ax[1].set_ylabel("最尤推定量がない割合")
    fig.tight_layout()
    fig.savefig(FIGS / "ch12_sim.pdf")
    if not ok:
        raise SystemExit("不合格")


if __name__ == "__main__":
    main()
