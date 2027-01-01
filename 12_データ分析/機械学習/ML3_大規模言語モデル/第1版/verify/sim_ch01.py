"""第1章の数値実験（乱数を使う）。合否の基準は、結果を見る前にここに固定した。

目的
  (ア) 2次のマルコフ連鎖から作った文書に、次数 0,1,2 の表のモデルを最尤推定で当てはめ、
       訓練と検証の 1 トークンあたりの平均負対数尤度（と perplexity）を比べる。
  (イ) 検証の値を、遷移の表から線形方程式で厳密に求めた値（次数 2 は真の値 H_tok、
       次数 0,1 はモデルの中の最良の値 L*_m）と比べる。
  (ウ) 各時点で終わる確率が 1/(t+1)^2 の機械で、長さ N までに終わる割合が
       N/(2(N+1))（1/2 に近づく）に合うかを見る。

設定
  語彙 3 語 + 終端記号。表は乱数の種 TABLE_SEED で 1 回だけ作る。
  種 SEED から SeedSequence.spawn で独立な 3 本の流れ（反復）を作る。
  各反復で訓練 20000 文書、検証 20000 文書（独立）。(ウ) は各反復 100000 本、N=1,10,100,1000。

合格の基準（すべて満たすと合格。満たさなければ非0で終了し、種は取り替えない）
  A. 検証の平均負対数尤度 - 理論値（m=2 は H_tok、m=0,1 は L*_m）が z*SE 以内。
     9 個の比較なので z は両側確率 0.005/9 の点。あわせて SE <= 0.02*理論値。
     SE は文書を単位にしたデルタ法（比の推定量）。母数の推定による偏り
     （母数の個数/(2*訓練トークン数) の大きさ、約 2e-4）は SE より 1 桁小さい見込み。
  B. 同じ検証データでの対応のある差 (m=0)-(m=1)、(m=1)-(m=2) が、どの反復でも 5*SE より大きい。
  C. 訓練の平均負対数尤度は次数について増えない（入れ子のモデルの最尤推定の恒等的な性質）。
  D. (ウ) の割合の誤差が z*SE 以内（12 個の比較、両側確率 0.005/12）。SE=sqrt(p(1-p)/本数)。
失敗条件（理論の仮定を外した設定。結果を記録する）
  E. 訓練を 10 文書にして次数 2 を当てはめると、検証に確率 0 の語が出て perplexity が
     無限大になる反復がある。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import norm

TABLE_SEED = 20270102
SEED = 31415
REPS = 3
N_DOC = 20000
N_SMALL = 10
N_PATH = 100000
V = 3                      # 語は 0,1,2。3 は eos（行の添字）または bos（文脈の添字）
K = V + 1


def make_table():
    """文脈 (x_{t-2}, x_{t-1})（bos=3）を 4x4 の添字にした、次の記号の確率の表。"""
    rng = np.random.default_rng(TABLE_SEED)
    T = np.zeros((16, K))
    for c in range(16):
        stop = rng.uniform(0.1, 0.25)
        T[c, :V] = (1 - stop) * rng.dirichlet(np.full(V, 0.5))
        T[c, V] = stop
    return T


START = 3 * 4 + 3


def nxt(c, a):
    return (c % 4) * 4 + a


def ctx(m, c):
    """次数 m の表が見る文脈の番号。"""
    return np.zeros_like(c) if m == 0 else (c % 4 if m == 1 else c)


def exact(T):
    Q = np.zeros((16, 16))
    for c in range(16):
        for a in range(V):
            Q[c, nxt(c, a)] += T[c, a]
    e = np.zeros(16)
    e[START] = 1
    nu = np.linalg.solve(np.eye(16) - Q.T, e)          # 訪問回数の期待値
    EN = nu[:, None] * T                               # E N(c,a)
    n_mean = nu.sum()
    L = {}
    for m in range(3):
        G = np.zeros((16, K))
        np.add.at(G, ctx(m, np.arange(16)), EN)
        row = G.sum(1, keepdims=True)
        th = np.divide(G, row, out=np.zeros_like(G), where=row > 0)
        L[m] = -(G[G > 0] * np.log(th[G > 0])).sum() / n_mean
    return nu, n_mean, L


def sample(T, n, rng):
    """文書を n 本。返り値は (文書番号, 文脈, 次の記号) の列。eos も 1 トークン。"""
    cum = np.cumsum(T, axis=1)
    alive = np.arange(n)
    c = np.full(n, START)
    D, C, A = [], [], []
    while alive.size:
        u = rng.random(alive.size)
        a = np.minimum((u[:, None] >= cum[c]).sum(1), V)
        D.append(alive)
        C.append(c)
        A.append(a)
        keep = a != V
        alive, c = alive[keep], nxt(c[keep], a[keep])
    return np.concatenate(D), np.concatenate(C), np.concatenate(A)


def fit(m, C, A):
    G = np.bincount(ctx(m, C) * K + A, minlength=16 * K).reshape(16, K).astype(float)
    row = G.sum(1, keepdims=True)
    return np.divide(G, row, out=np.zeros_like(G), where=row > 0)


def doc_nll(th, m, data, n_doc):
    D, C, A = data
    with np.errstate(divide="ignore"):
        ell = -np.log(th[ctx(m, C), A])
    return np.bincount(D, weights=ell, minlength=n_doc), np.bincount(D, minlength=n_doc).astype(float)


def ratio(L, n):
    est = L.sum() / n.sum()
    se = np.std(L - est * n, ddof=1) / (np.sqrt(n.size) * n.mean())
    return est, se


def main():
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}")
    T = make_table()
    nu, n_mean, Lstar = exact(T)
    H = Lstar[2]
    print(f"E[n]={n_mean:.5f}  L*: m0={Lstar[0]:.5f} m1={Lstar[1]:.5f} m2=H_tok={H:.5f}")
    print("PPL*:", [round(float(np.exp(Lstar[m])), 4) for m in range(3)])
    ok = True
    za = norm.ppf(1 - 0.005 / 9 / 2)
    zd = norm.ppf(1 - 0.005 / 12 / 2)
    streams = np.random.SeedSequence(SEED).spawn(REPS)
    tr_all, va_all, small_inf = [], [], []
    for r, ss in enumerate(streams):
        s1, s2, s3, s4 = [np.random.default_rng(x) for x in ss.spawn(4)]
        tr, va = sample(T, N_DOC, s1), sample(T, N_DOC, s2)
        tr_nll, va_nll, va_doc = [], [], []
        for m in range(3):
            th = fit(m, tr[1], tr[2])
            Lt, nt = doc_nll(th, m, tr, N_DOC)
            Lv, nv = doc_nll(th, m, va, N_DOC)
            et, _ = ratio(Lt, nt)
            ev, se = ratio(Lv, nv)
            good = abs(ev - Lstar[m]) <= za * se and se <= 0.02 * Lstar[m]
            ok &= bool(good)
            print(f"rep{r} m={m}: train {et:.5f} valid {ev:.5f} SE {se:.5f} "
                  f"theory {Lstar[m]:.5f} z={(ev - Lstar[m]) / se:+.2f} PPL tr {np.exp(et):.4f} va {np.exp(ev):.4f} {'OK' if good else 'NG'}")
            tr_nll.append(et)
            va_nll.append(ev)
            va_doc.append(Lv)
        for i in (0, 1):
            d, se = ratio(va_doc[i] - va_doc[i + 1], nv)
            good = d > 5 * se
            ok &= bool(good)
            print(f"rep{r} paired m{i}-m{i+1}: {d:.5f} SE {se:.5f} {'OK' if good else 'NG'}")
        ok &= bool(tr_nll[0] >= tr_nll[1] >= tr_nll[2])
        tr_all.append(tr_nll)
        va_all.append(va_nll)
        # E: 訓練が小さい場合
        small = sample(T, N_SMALL, s3)
        th = fit(2, small[1], small[2])
        Lv, nv = doc_nll(th, 2, va, N_DOC)
        zero = int(np.sum(th[va[1], va[2]] == 0))
        small_inf.append(zero > 0)
        print(f"rep{r} small train: zero-probability tokens in valid = {zero} / {va[2].size}")
        # D: 終わる確率 1/(t+1)^2
        alive = N_PATH
        ended = 0
        for t in range(1, 1001):
            k = int(np.sum(s4.random(alive) < 1.0 / (t + 1) ** 2))
            alive -= k
            ended += k
            if t in (1, 10, 100, 1000):
                p = t / (2 * (t + 1))
                se = np.sqrt(p * (1 - p) / N_PATH)
                good = abs(ended / N_PATH - p) <= zd * se
                ok &= bool(good)
                print(f"rep{r} N={t}: ended {ended / N_PATH:.5f} theory {p:.5f} SE {se:.5f} z={(ended / N_PATH - p) / se:+.2f} {'OK' if good else 'NG'}")
    ok &= any(small_inf)
    print("failure condition (infinite perplexity) reps:", small_inf)

    # 図：次数と perplexity（反復の平均）
    plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    m = np.arange(3)
    ax.plot(m, np.exp(np.mean(tr_all, 0)), "o--", color="#B35C00", label="訓練")
    ax.plot(m, np.exp(np.mean(va_all, 0)), "s-", color="#1F4E79", label="検証", markerfacecolor="none", markersize=8)
    ax.axhline(np.exp(H), color="#2E6B30", lw=1, ls=":", label="真の分布")
    ax.set_xticks(m)
    ax.set_xlabel("表の次数 m")
    ax.set_ylabel("perplexity")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch01_ppl.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
