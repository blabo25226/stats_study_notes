"""第3章の数値実験（相関 rho と、Lasso の予測誤差・台の回復率）。

目的：真の変数2つと偽の変数1つからなる組で、偽の変数と各真の変数の相関 rho を動かし、
      標本内の予測誤差 ||X(b-beta*)||^2/n と、台がちょうど一致する割合を別々に記録する。
      irrepresentable condition の左辺は 2 rho である。
設定：n=100, p=30。組を2つ（真の変数は4個、係数はすべて 2）、残り24列は互いに直交。
      X^T X/n が指定どおりになる固定した計画行列を作る（向きはシード 7 で1回だけ決める）。
      誤差は独立な N(0,1)。同じシードの中では、すべての rho とすべての規則で同じ誤差を使う。
      規則1（理論）：lam = 2 sqrt(2 log(2p/0.1)/n)。
      規則2（Cp 型）：格子の各 lam で T + 2*sigma^2*(0でない係数の個数)/n を計算し、最小のものを選ぶ。
シード：20261231, 20270101, 20270102。各シードから SeedSequence(seed).spawn で実験ごとに分ける。
反復数：主実験は1シードあたり N=1000。被覆率の実験は1シードあたり 400000。
解法：自作の座標降下（反復をまとめてベクトル化）。KKT 条件の残差が TOL=1e-8 以下で止める。
合格の基準（実行の前に固定）：
  (a) すべての当てはめで KKT 残差 <= TOL。先頭5標本で scikit-learn の Lasso との係数の差 <= 1e-5。
  (b) 事象 A={||X^T eps||_inf/n <= lam/2} の上のすべての標本で、遅い評価 <= 3 lam ||beta*||_1、
      錐の条件、速い評価 <= 9 s lam^2/kappa が成り立つ（丸めの許容 1e-6）。
  (c) 事象 A の頻度 >= 0.9 - 4 SE。
  (d) 自由度：eps^T X b の平均と 0でない係数の個数の平均の差が、対応のある差の SE の 4 倍以内。
  (e) 規則1の回復率：rho=0 での値 - rho=0.6 での値が、対応のある差の SE の 4 倍より大きい。
  (f) 被覆率の実験：条件付き被覆率と理論値が SE の 4 倍以内。
  予測誤差の大小と規則2の結果は記録だけで、合否は付けない。
失敗条件：(a)〜(f) のどれかが基準を満たさない、または座標降下が上限の回数で止まらなければ非0で終わる。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
import sklearn
from scipy import stats
from sklearn.linear_model import Lasso

SEEDS = [20261231, 20270101, 20270102]
N_OBS, P, N_REP, N_COV = 100, 30, 1000, 400_000
RHOS = [0.0, 0.15, 0.3, 0.4, 0.5, 0.6]
ALPHA, TOL, MAXIT = 0.1, 1e-8, 20000
LAM = 2 * np.sqrt(2 * np.log(2 * P / ALPHA) / N_OBS)
GRID = np.geomspace(1.0, 0.05, 15)
BETA = np.zeros(P)
BETA[[0, 1, 3, 4]] = 2.0
SUPP = BETA != 0
S = SUPP.sum()


def gram(rho):
    C = np.eye(P)
    for g in (0, 3):
        for j in (g, g + 1):
            C[j, g + 2] = C[g + 2, j] = rho
    return C


def design(rho):
    Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((N_OBS, P)))
    w, V = np.linalg.eigh(gram(rho))
    return np.sqrt(N_OBS) * Q @ (V * np.sqrt(w)) @ V.T


def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def kkt(C, c, B, lam):
    g = c - B @ C
    r = np.where(B != 0, np.abs(g - lam * np.sign(B)), np.maximum(np.abs(g) - lam, 0))
    return r.max(axis=1)


def lasso_cd(C, c, lam, B0=None):
    B = np.zeros_like(c) if B0 is None else B0.copy()
    g = c - B @ C
    for it in range(MAXIT):
        for j in range(len(C)):
            new = soft(g[:, j] + C[j, j] * B[:, j], lam) / C[j, j]
            d = new - B[:, j]
            if np.any(d):
                B[:, j] = new
                g -= d[:, None] * C[j]
        if it % 5 == 4 and kkt(C, c, B, lam).max() <= TOL:
            return B
    raise RuntimeError("coordinate descent did not converge")


def se(v):
    return v.std(ddof=1) / np.sqrt(len(v))


def perr(C, B):
    D = B - BETA
    return np.einsum("ij,jk,ik->i", D, C, D)


def rec(B):
    return np.all((B != 0) == SUPP, axis=1).astype(float)


def main_exp(stream, bad, tag):
    E = np.random.default_rng(stream).standard_normal((N_REP, N_OBS))
    out = {}
    maxdiff = 0.0
    for rho in RHOS:
        X = design(rho)
        C = X.T @ X / N_OBS
        Y = X @ BETA + E
        c = Y @ X / N_OBS
        B = lasso_cd(C, c, LAM)
        for i in range(5):
            ref = Lasso(alpha=LAM, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, Y[i]).coef_
            maxdiff = max(maxdiff, np.abs(ref - B[i]).max())
        noise = np.abs(E @ X / N_OBS).max(axis=1)
        A = noise <= LAM / 2
        fa = A.mean()
        if fa < 1 - ALPHA - 4 * max(se(A.astype(float)), 1e-12):
            bad.append((tag, rho, "freq", fa))
        D = B[A] - BETA
        pe = perr(C, B[A])
        kappa = np.linalg.eigvalsh(C)[0]  # 最小固有値は制限固有値の下界
        if np.any(pe > 3 * LAM * np.abs(BETA).sum() + 1e-6) or np.any(pe > 9 * S * LAM**2 / kappa + 1e-6):
            bad.append((tag, rho, "bound"))
        if np.any(np.abs(D[:, ~SUPP]).sum(1) > 3 * np.abs(D[:, SUPP]).sum(1) + 1e-6):
            bad.append((tag, rho, "cone"))
        dd = np.einsum("ij,ij->i", E, B @ X.T) - (B != 0).sum(1)
        if abs(dd.mean()) > 4 * se(dd):
            bad.append((tag, rho, "df", dd.mean(), se(dd)))
        # Cp 型
        yy = (Y**2).sum(1) / N_OBS
        best = np.full(N_REP, np.inf)
        Bc = np.zeros_like(c)
        W = None
        for lam in GRID:
            W = lasso_cd(C, c, lam, W)
            T = yy - 2 * (W * c).sum(1) + np.einsum("ij,jk,ik->i", W, C, W)
            crit = T + 2 * (W != 0).sum(1) / N_OBS
            m = crit < best
            best[m] = crit[m]
            Bc[m] = W[m]
        out[rho] = dict(pe=perr(C, B), rc=rec(B), pe2=perr(C, Bc), rc2=rec(Bc),
                        k2=(Bc != 0).sum(1), fa=fa, df=(B != 0).sum(1).mean(), dd=(dd.mean(), se(dd)))
    if maxdiff > 1e-5:
        bad.append((tag, "sklearn", maxdiff))
    d = out[0.0]["rc"] - out[0.6]["rc"]
    if not d.mean() > 4 * se(d):
        bad.append((tag, "rec", d.mean()))
    return out, maxdiff


def coverage(stream, bad, tag):
    """Z~N(mu,1)。|Z|>t のとき選び、選ばれた場合の Z±1.96 の被覆率。"""
    Z0 = np.random.default_rng(stream).standard_normal(N_COV)
    res = []
    for mu, t in [(0.0, 1.5), (0.0, 1.0), (1.0, 1.5)]:
        Z = mu + Z0
        sel = np.abs(Z) > t
        cov = (np.abs(Z[sel] - mu) <= 1.96).astype(float)
        F = lambda a: stats.norm.cdf(a - mu)
        seg = lambda a, b: max(F(b) - F(a), 0.0) if b > a else 0.0
        lo, hi = mu - 1.96, mu + 1.96
        th = (seg(max(lo, t), hi) + seg(lo, min(hi, -t))) / (1 - F(t) + F(-t))
        if abs(cov.mean() - th) > 4 * se(cov):
            bad.append((tag, "cov", mu, t))
        res.append((mu, t, cov.mean(), se(cov), th))
    return res


def figure(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for a, (k1, k2), title in [(ax[0], ("pe", "pe2"), "標本内の予測誤差"), (ax[1], ("rc", "rc2"), "台の回復率")]:
        for k, col, mk, lab in [(k1, "#1F4E79", "o", "理論の λ"), (k2, "#B35C00", "s", r"$C_p$ 型で選ぶ λ")]:
            v = [np.concatenate([r[rho][k] for r in runs]) for rho in RHOS]
            a.errorbar(RHOS, [x.mean() for x in v], yerr=[2 * se(x) for x in v], color=col, marker=mk, ms=3.5, label=lab, capsize=2)
        a.axvline(0.5, color="#555555", ls="--", lw=0.8)
        a.set_xlabel("相関 ρ")
        a.set_title(title)
        a.set_ylim(bottom=0)
    ax[1].set_ylim(0, 1.02)
    ax[0].set_ylabel(r"$\|X\Delta\|^2/n$")
    ax[1].set_ylabel("割合")
    ax[0].legend(frameon=False, loc="center left")
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "ch03_rho.pdf", metadata={"CreationDate": None})


def main():
    print(platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__, f"lam={LAM:.4f}")
    bad, runs = [], []
    for seed in SEEDS:
        s1, s2 = np.random.SeedSequence(seed).spawn(2)
        r, md = main_exp(s1, bad, seed)
        runs.append(r)
        print(f"seed {seed} max|cd-sklearn|={md:.1e}")
        for rho in RHOS:
            o = r[rho]
            print(f"  rho {rho:.2f}: pe {o['pe'].mean():.4f}({se(o['pe']):.4f}) rc {o['rc'].mean():.3f}({se(o['rc']):.3f}) "
                  f"| cp pe {o['pe2'].mean():.4f}({se(o['pe2']):.4f}) rc {o['rc2'].mean():.3f}({se(o['rc2']):.3f}) k {o['k2'].mean():.1f} "
                  f"| A {o['fa']:.3f} df {o['df']:.3f} diff {o['dd'][0]:.3f}({o['dd'][1]:.3f})")
        for c in coverage(s2, bad, seed):
            print("  cov mu=%.1f t=%.1f: %.4f(%.4f) theory %.4f" % c)
    print("pooled")
    cat = lambda rho, k: np.concatenate([r[rho][k] for r in runs])
    for rho in RHOS:
        dpe = cat(rho, "pe2") - cat(rho, "pe")
        print(f"  rho {rho:.2f}: " + " ".join(f"{k} {cat(rho, k).mean():.4f}({se(cat(rho, k)):.4f})" for k in ("pe", "rc", "pe2", "rc2"))
              + f" diff(cp-th) {dpe.mean():.4f}({se(dpe):.4f}) k2 {cat(rho, 'k2').mean():.2f}")
    for k in ("pe", "rc", "pe2"):
        d = cat(0.6, k) - cat(0.0, k)
        print(f"  paired {k}(0.6)-{k}(0): {d.mean():.4f}({se(d):.4f})")
    figure(runs)
    print("failures:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
