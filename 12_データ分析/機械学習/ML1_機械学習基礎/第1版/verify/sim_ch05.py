"""第5章の数値実験。

実験1：理論の上界と実測。
  二次関数：f(x)=x^T diag(a) x/2、p=20、a は 0.01 から 1 まで等比。L=1、mu=0.01、x0 は全成分 1。
  ロジスティック回帰：n=200、p=5、切片なし。目的関数は (1/n) sum log(1+exp(-z_i w_i^T x)) + (lam/2)||x||^2、
    lam=0.05（全成分に罰則）。データはシード 5 で1回だけ作って固定。L=(最大固有値)/4+lam、mu=lam、x0=0。
    最小点はニュートン法で求める。
  (1a) 刻み 1/L の勾配降下 k=1..1000。
  (1b) ロジスティック回帰で、毎回独立に一様に1件を選ぶ SGD。射影なし。T in {25,50,100,200,400,800}、
    刻み D/(G sqrt(T))、平均は x_1..x_T。D=||x*||。
    G の決め方：E||g_t||^2 <= 2 max||w_i||^2 + 2 lam^2 E||x_t||^2。G を仮に置き、
    E||x_t||^2 <= 2D^2 + 2 E||x_t-x*||^2 <= 2D^2 + 2(D^2 + T eta^2 G^2) = 6 D^2 が帰納的に成り立つように
    G^2 = 2 max||w_i||^2 + 12 lam^2 D^2 とする（本文の定理の証明の不等式による）。
    反復は1シードあたり 500。同じ反復の中では、すべての T と「最後の点 x_{T+1}」に同じ抽出列を使う。
実験2：刻み一定の SGD の定常分散。
  (2a) 加法的雑音 x_{t+1}=(1-eta a)x_t - eta xi_t、a=1、sigma=1、xi は独立な N(0,1)。eta in {0.1,0.25,0.5,1.0,1.5}。
    理論値 eta sigma^2/(a(2-eta a))、OU の値 eta sigma^2/(2a)。
  (2b) 状態依存の雑音 g_t = a x_t + (sigma + c x_t) zeta_t、zeta=±1（確率1/2）、c=1、eta=0.5。
    理論値 eta sigma^2/(a(2-eta a)-eta c^2)。
  独立な鎖を1シードあたり 20000 本、x_1=0 から 400 歩進め、最後の x の2乗の平均をとる。
  同じシードの中では、すべての eta に同じ雑音を使う。
シード：20261231, 20270101, 20270102。SeedSequence(seed).spawn で実験ごとに分ける。
合格の基準（実行の前に固定）：
  (a) ニュートン法の勾配ノルム <= 1e-12。
  (b) 勾配降下の誤差 <= 各上界 + 1e-10（丸めの許容）、かつ誤差は増えない（許容 1e-12）。
  (c) SGD の平均反復の誤差の標本平均 <= 上界 DG/sqrt(T) + 4 SE。各 t の ||g_t||^2 の標本平均 <= G^2 + 4 SE。
  (d) (2a)(2b) の標本平均と理論値の差 <= 4 SE（打ち切りの系統誤差は 1e-12 未満なので B=0）。
  (e) eta=1.5 で、標本平均 - OU の値 > 4 SE。
  平均反復と最後の点の差は記録だけで、合否は付けない。
失敗条件：(a)〜(e) と、本文に書き写した値の照合のどれかが満たされなければ不合格として非0で終わる。
  不合格のときは実装、丸め、（期待値の検査では）標本の変動を調べる。
"""
import pathlib
import platform
import sys

import numpy as np
import scipy
from scipy.special import expit

SEEDS = [20261231, 20270101, 20270102]
K, LAM = 1000, 0.05
TS = [25, 50, 100, 200, 400, 800]
N_REP, N_CHAIN, N_STEP = 500, 20000, 400
ETAS = [0.1, 0.25, 0.5, 1.0, 1.5]


def se(v):
    return v.std(ddof=1) / np.sqrt(len(v))


def run_gd(grad, gap, x0, xs, L, mu, bad, tag):
    x, g0, r2 = x0.copy(), gap(x0), ((x0 - xs) ** 2).sum()
    out = np.empty(K)
    prev = g0
    for k in range(K):
        x = x - grad(x) / L
        out[k] = gap(x)
        if out[k] > prev + 1e-12:
            bad.append((tag, "mono", k))
        prev = out[k]
    k = np.arange(1, K + 1)
    b1 = L * r2 / (2 * k)
    b2 = (1 - mu / L) ** k * g0
    if np.any(out > b1 + 1e-10) or np.any(out > b2 + 1e-10):
        bad.append((tag, "bound"))
    return out, b1, b2


def logistic_data():
    rng = np.random.default_rng(5)
    W = rng.standard_normal((200, 5)) * np.array([2.0, 1.5, 1.0, 0.7, 0.5])
    z = np.where(rng.random(200) < expit(W @ np.array([1.0, -1.0, 0.5, 0.0, 0.5])), 1.0, -1.0)
    return W * z[:, None]


def logit_funs(M):
    f = lambda x: np.logaddexp(0, -(M @ x)).mean() + LAM / 2 * x @ x
    grad = lambda x: -(M * expit(-(M @ x))[:, None]).mean(0) + LAM * x
    hess = lambda x: (M * (expit(M @ x) * expit(-(M @ x)))[:, None]).T @ M / len(M) + LAM * np.eye(M.shape[1])
    return f, grad, hess


def sgd(stream, M, xs, fs, D, G, bad, tag):
    rng = np.random.default_rng(stream)
    idx = rng.integers(0, len(M), size=(max(TS), N_REP))
    res = {}
    for T in TS:
        eta = D / (G * np.sqrt(T))
        x = np.zeros((N_REP, M.shape[1]))
        s = np.zeros_like(x)
        for t in range(T):
            s += x
            m = M[idx[t]]
            g = -m * expit(-(m * x).sum(1))[:, None] + LAM * x
            g2 = (g ** 2).sum(1)
            if g2.mean() > G ** 2 + 4 * se(g2):
                bad.append((tag, "G", T, t))
            x = x - eta * g
        val = lambda X: np.logaddexp(0, -(X @ M.T)).mean(1) + LAM / 2 * (X ** 2).sum(1) - fs
        avg, last = val(s / T), val(x)
        if avg.mean() > D * G / np.sqrt(T) + 4 * se(avg):
            bad.append((tag, "sgd bound", T))
        res[T] = (avg, last)
    return res


def stationary(stream, bad, tag):
    rng = np.random.default_rng(stream)
    etas = np.array(ETAS)[:, None]
    x = np.zeros((len(ETAS), N_CHAIN))
    y = np.zeros(N_CHAIN)
    for _ in range(N_STEP):
        x = (1 - etas) * x - etas * rng.standard_normal(N_CHAIN)
        zeta = rng.integers(0, 2, N_CHAIN) * 2.0 - 1.0
        y = y - 0.5 * (y + (1 + y) * zeta)
    res = []
    for e, v in zip(ETAS, x ** 2):
        th = e / (2 - e)
        if abs(v.mean() - th) > 4 * se(v):
            bad.append((tag, "var", e))
        if e == 1.5 and not v.mean() - e / 2 > 4 * se(v):
            bad.append((tag, "ou", e))
        res.append(v)
    v = y ** 2
    th = 0.5 / (1.5 - 0.5)
    if abs(v.mean() - th) > 4 * se(v):
        bad.append((tag, "state", v.mean()))
    return res, v


def transcription(q, lg, runs, st, L, D, G):
    """本文に書き写した実験の値が、今回の実行結果の丸めと一致するかを調べる。"""
    tex = (pathlib.Path(__file__).resolve().parent.parent / "parts" / "ch05.tex").read_text(encoding="utf-8")
    u = np.concatenate([r[800][0] for r in runs])
    w = np.concatenate([r[800][1] for r in runs])
    v1 = np.concatenate([s[0][0] for s in st])
    v15 = np.concatenate([s[0][4] for s in st])
    vs = np.concatenate([s[1] for s in st])
    mant = f"{q[0][99] / 1e-3:.1f}"
    want = [
        f"\\approx{L:.4f}$", f"$G\\approx{G:.2f}$", f"$D\\approx{D:.3f}$",
        f"実測${mant}\\times10^{{-3}}$に対し上界は${q[1][99]:.1f}$",
        f"上界${D * G / np.sqrt(800):.3f}$に対し平均反復が${u.mean():.4f}$（標準誤差${se(u):.4f}$）",
        f"$x_{{T+1}}$が${w.mean():.4f}$で、対応のある差は${(w - u).mean():.4f}$（標準誤差${se(w - u):.4f}$）",
        f"$\\eta=0.1$で${v1.mean():.4f}$（標準誤差${se(v1):.4f}$、式${0.1 / 1.9:.4f}$、OU $0.05$）",
        f"$\\eta=1.5$で${v15.mean():.3f}$（${se(v15):.3f}$、式$3$、OU $0.75$）",
        f"では${vs.mean():.3f}$（${se(vs):.3f}$）",
    ]
    return [("transcription", t) for t in want if t not in tex]


def figure(q, lg, runs, D, G, st):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 8.5})
    out = pathlib.Path(__file__).resolve().parent.parent / "figs"
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.6))
    k = np.arange(1, K + 1)
    for a, (o, b1, b2), title in [(ax[0], q, "二次関数の勾配降下"), (ax[1], lg, "ロジスティック回帰の勾配降下")]:
        a.loglog(k, b1, "--", color="#A12A2A", label="上界 $O(1/k)$")
        a.loglog(k, b2, ":", color="#B35C00", lw=1.6, label="上界 $(1-\\mu/L)^k$")
        a.loglog(k, np.maximum(o, 1e-16), color="#1F4E79", label="実測")
        a.set_title(title, fontsize=8.5)
        a.set_xlabel("反復 $k$")
        a.set_ylim(max(o.min(), 1e-12) / 3, b1.max() * 3)
    ax[0].set_ylabel("$f(x_k)-f^*$")
    ax[0].legend(frameon=False, fontsize=7, loc="lower left")
    T = np.array(TS)
    ax[2].loglog(T, D * G / np.sqrt(T), "--", color="#A12A2A", label="上界 $DG/\\sqrt{T}$")
    for j, col, mk, lab in [(0, "#1F4E79", "o", "平均反復"), (1, "#2E6B30", "s", "最後の点")]:
        v = [np.concatenate([r[t][j] for r in runs]) for t in TS]
        ax[2].errorbar(T, [u.mean() for u in v], yerr=[2 * se(u) for u in v], color=col, marker=mk, ms=3, label=lab)
    ax[2].set_title("ロジスティック回帰の SGD", fontsize=8.5)
    ax[2].set_xlabel("反復 $T$")
    ax[2].set_ylim(0.002, 3)
    ax[2].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "ch05_bound.pdf", metadata={"CreationDate": None})

    fig, a = plt.subplots(figsize=(4.6, 2.5))
    e = np.linspace(0.02, 1.6, 200)
    a.plot(e, e / (2 - e), color="#1F4E79", label="SGD の式 $\\eta\\sigma^2/\\{a(2-\\eta a)\\}$")
    a.plot(e, e / 2, "--", color="#A12A2A", label="OU の値 $\\eta\\sigma^2/(2a)$")
    v = [np.concatenate([s[0][i] for s in st]) for i in range(len(ETAS))]
    a.errorbar(ETAS, [u.mean() for u in v], yerr=[2 * se(u) for u in v], fmt="o", ms=3.5, color="k", label="実測")
    a.set_xlabel("刻み $\\eta$")
    a.set_ylabel("定常分散")
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ch05_var.pdf", metadata={"CreationDate": None})


def main():
    print(platform.python_version(), np.__version__, scipy.__version__)
    bad = []
    a = np.geomspace(0.01, 1.0, 20)
    q = run_gd(lambda x: a * x, lambda x: 0.5 * (a * x * x).sum(), np.ones(20), np.zeros(20), 1.0, 0.01, bad, "quad")
    M = logistic_data()
    f, grad, hess = logit_funs(M)
    xs = np.zeros(5)
    for _ in range(30):
        xs = xs - np.linalg.solve(hess(xs), grad(xs))
    if np.linalg.norm(grad(xs)) > 1e-12:
        bad.append("newton")
    fs = f(xs)
    L = np.linalg.eigvalsh(M.T @ M / len(M))[-1] / 4 + LAM
    lg = run_gd(grad, lambda x: f(x) - fs, np.zeros(5), xs, L, LAM, bad, "logit")
    D = np.linalg.norm(xs)
    G = np.sqrt(2 * (M ** 2).sum(1).max() + 12 * LAM ** 2 * D ** 2)
    print(f"L={L:.4f} mu={LAM} D={D:.4f} G={G:.4f} gap0={f(np.zeros(5))-fs:.4f}")
    for name, r in [("quad", q), ("logit", lg)]:
        for k in (10, 100, 1000):
            print(f"  {name} k={k}: obs {r[0][k-1]:.3e} b1 {r[1][k-1]:.3e} b2 {r[2][k-1]:.3e}")
    runs, st = [], []
    for seed in SEEDS:
        s1, s2 = np.random.SeedSequence(seed).spawn(2)
        runs.append(sgd(s1, M, xs, fs, D, G, bad, seed))
        st.append(stationary(s2, bad, seed))
        print(seed, " ".join(f"{v.mean():.4f}({se(v):.4f})" for v in st[-1][0]), f"state {st[-1][1].mean():.4f}({se(st[-1][1]):.4f})")
    for T in TS:
        u = np.concatenate([r[T][0] for r in runs])
        w = np.concatenate([r[T][1] for r in runs])
        print(f"T={T}: bound {D*G/np.sqrt(T):.4f} avg {u.mean():.5f}({se(u):.5f}) last {w.mean():.5f}({se(w):.5f}) diff {(w-u).mean():.5f}({se(w-u):.5f})")
    for i, e in enumerate(ETAS):
        v = np.concatenate([s[0][i] for s in st])
        print(f"eta={e}: obs {v.mean():.4f}({se(v):.4f}) th {e/(2-e):.4f} ou {e/2:.4f}")
    d = np.concatenate([s[0][4] - s[0][2] for s in st])
    print(f"paired var(1.5)-var(0.5): {d.mean():.4f}({se(d):.4f}) th {3-1/3:.4f}")
    v = np.concatenate([s[1] for s in st])
    print(f"state: obs {v.mean():.4f}({se(v):.4f}) th 0.5 ou 0.25")
    bad += transcription(q, lg, runs, st, L, D, G)
    figure(q, lg, runs, D, G, st)
    print("failures:", bad[:10])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
