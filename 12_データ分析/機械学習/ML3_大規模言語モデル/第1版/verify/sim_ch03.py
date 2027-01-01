"""ML3 第3章の数値実験。numpy だけで書く（自動微分の道具は使わない）。

実行前に固定した設定（結果を見てから変えない）
- 環境: Python と numpy（版は実行時に表示）、CPU、倍精度。
- 種: 20270103, 20270104, 20270105 の3個（numpy.random.default_rng）。
- (i) 手で書いた逆伝播と中心差分の照合。1層の網（T=5, d=8, h=2, K=6, MLP の幅 4d、活性化は tanh、
  層正規化の eps=1e-5）。刻み 1e-5。母数の配列ごとに
  |g_手 - g_差分| / (|g_手| + |g_差分|)（ユークリッドノルム）が 1e-6 未満なら合格。
- (ii) 因果マスク。L=3 の網で位置 t より後の入力の語を全部取り替え、t 行目までの出力が
  ビット単位で一致すれば合格。負の対照: マスクを外すと、差の最大値が 1e-8 を超える。
- (iii) T=16 の鍵、q と k の成分は独立な標準正規、d_k = 4, 16, 64, 256, 1024、各種 2000 反復。
  割る場合と割らない場合は同じ q, k で比べる（対応のある比較）。合否:
  (a) 割らない場合の重みの最大値の平均が d_k とともに増え、d_k=1024 で 0.9 以上。
  (b) 割る場合の d_k=1024 の平均が、独立な標準正規16個のスコアから直接求めた値（別の乱数、
      反復 20000）と、両者の標準誤差を合わせた値の 4 倍以内で一致。
  (c) すべての反復で |J| <= 2(1-m) + 1e-12（m は重みの最大値、|J| は作用素ノルム）。
- (iv) 使い回し。L=3, d=16, h=4, T=32。全部計算し直した最後の行と、鍵と値を保存して計算した行の
  差の最大値が 1e-10 未満なら合格。掛け算の回数（積を作る関数が数える）が、1層あたり
  全体の順伝播で 12 T d^2 + T(T+1) d、t 番目の1語で 12 d^2 + 2 t d と完全に一致すれば合格。
- 失敗条件: 上のどれかが外れたら非0で終了し、結果はそのまま報告する。
"""
import sys
import time

import numpy as np

SEEDS = [20270103, 20270104, 20270105]
EPS = 1e-5
FAIL = []


def check(ok, msg):
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


# ---------- 網 ----------
def init(rng, K, d, L, scale=None):
    s = scale or 1 / np.sqrt(d)
    P = {"E": rng.normal(0, 1, (d, K)), "U": rng.normal(0, s, (d, K)),
         "gf": np.ones(d), "bf": np.zeros(d)}
    for l in range(L):
        for nm in ("WQ", "WK", "WV", "WO"):
            P[f"{nm}{l}"] = rng.normal(0, s, (d, d))
        P[f"W1_{l}"] = rng.normal(0, s, (d, 4 * d))
        P[f"W2_{l}"] = rng.normal(0, s / 2, (4 * d, d))
        P[f"c1_{l}"] = rng.normal(0, 0.1, 4 * d)
        P[f"c2_{l}"] = rng.normal(0, 0.1, d)
        for nm in ("g1", "g2"):
            P[f"{nm}_{l}"] = 1 + rng.normal(0, 0.1, d)
        for nm in ("b1", "b2"):
            P[f"{nm}_{l}"] = rng.normal(0, 0.1, d)
    return P


def ln_fwd(x, g, b):
    v = x - x.mean(axis=1, keepdims=True)
    n = np.sqrt((v * v).mean(axis=1, keepdims=True) + EPS)
    return g * v / n + b, (v, n)


def ln_bwd(ybar, cache, g):
    v, n = cache
    u = v / n
    gbar = g * ybar
    d = v.shape[1]
    vbar = gbar / n - v * (v * gbar).sum(axis=1, keepdims=True) / (d * n ** 3)
    xbar = vbar - vbar.mean(axis=1, keepdims=True)
    return xbar, (ybar * u).sum(axis=0), ybar.sum(axis=0)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def forward(P, w, h, L, causal=True):
    T = len(w)
    d = P["E"].shape[0]
    dk = d // h
    mask = np.tril(np.ones((T, T), bool)) if causal else np.ones((T, T), bool)
    X = P["E"][:, w].T
    C = []
    for l in range(L):
        Y, c1 = ln_fwd(X, P[f"g1_{l}"], P[f"b1_{l}"])
        Q, Km, V = Y @ P[f"WQ{l}"], Y @ P[f"WK{l}"], Y @ P[f"WV{l}"]
        heads = []
        for r in range(h):
            s = slice(r * dk, (r + 1) * dk)
            Z = Q[:, s] @ Km[:, s].T / np.sqrt(dk)
            A = softmax(np.where(mask, Z, -np.inf))
            heads.append((A, A @ V[:, s]))
        O = np.concatenate([o for _, o in heads], axis=1)
        X1 = X + O @ P[f"WO{l}"]
        Y2, c2 = ln_fwd(X1, P[f"g2_{l}"], P[f"b2_{l}"])
        H = np.tanh(Y2 @ P[f"W1_{l}"] + P[f"c1_{l}"])
        X2 = X1 + H @ P[f"W2_{l}"] + P[f"c2_{l}"]
        C.append((c1, Y, Q, Km, V, heads, O, c2, Y2, H))
        X = X2
    Zf, cf = ln_fwd(X, P["gf"], P["bf"])
    return Zf @ P["U"], (C, cf, Zf)


def loss(P, w, y, h, L):
    logits, _ = forward(P, w, h, L)
    p = softmax(logits)
    return -np.log(p[np.arange(len(w)), y]).mean()


def grad(P, w, y, h, L):
    T = len(w)
    d = P["E"].shape[0]
    dk = d // h
    logits, (C, cf, Zf) = forward(P, w, h, L)
    G = {k: np.zeros_like(v) for k, v in P.items()}
    Lb = softmax(logits)
    Lb[np.arange(T), y] -= 1
    Lb /= T
    G["U"] = Zf.T @ Lb
    Xbar, G["gf"], G["bf"] = ln_bwd(Lb @ P["U"].T, cf, P["gf"])
    for l in reversed(range(L)):
        c1, Y, Q, Km, V, heads, O, c2, Y2, H = C[l]
        # MLP の残差の枝
        G[f"W2_{l}"] = H.T @ Xbar
        G[f"c2_{l}"] = Xbar.sum(axis=0)
        Hbar = Xbar @ P[f"W2_{l}"].T * (1 - H * H)
        G[f"W1_{l}"] = Y2.T @ Hbar
        G[f"c1_{l}"] = Hbar.sum(axis=0)
        tmp, G[f"g2_{l}"], G[f"b2_{l}"] = ln_bwd(Hbar @ P[f"W1_{l}"].T, c2, P[f"g2_{l}"])
        X1bar = Xbar + tmp
        # 注意の残差の枝
        G[f"WO{l}"] = O.T @ X1bar
        Obar = X1bar @ P[f"WO{l}"].T
        Qb, Kb, Vb = np.zeros_like(Q), np.zeros_like(Km), np.zeros_like(V)
        for r in range(h):
            s = slice(r * dk, (r + 1) * dk)
            A = heads[r][0]
            Vb[:, s] = A.T @ Obar[:, s]
            Ab = Obar[:, s] @ V[:, s].T
            Sb = A * (Ab - (A * Ab).sum(axis=1, keepdims=True))
            Qb[:, s] = Sb @ Km[:, s] / np.sqrt(dk)
            Kb[:, s] = Sb.T @ Q[:, s] / np.sqrt(dk)
        G[f"WQ{l}"], G[f"WK{l}"], G[f"WV{l}"] = Y.T @ Qb, Y.T @ Kb, Y.T @ Vb
        Ybar = Qb @ P[f"WQ{l}"].T + Kb @ P[f"WK{l}"].T + Vb @ P[f"WV{l}"].T
        tmp, G[f"g1_{l}"], G[f"b1_{l}"] = ln_bwd(Ybar, c1, P[f"g1_{l}"])
        Xbar = X1bar + tmp
    np.add.at(G["E"].T, w, Xbar)
    return G


def exp_grad():
    worst = 0.0
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        P = init(rng, K=6, d=8, L=1)
        w, y = rng.integers(0, 6, 5), rng.integers(0, 6, 5)
        G = grad(P, w, y, 2, 1)
        for name, arr in P.items():
            num = np.zeros_like(arr)
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + 1e-5
                fp = loss(P, w, y, 2, 1)
                arr[idx] = old - 1e-5
                fm = loss(P, w, y, 2, 1)
                arr[idx] = old
                num[idx] = (fp - fm) / 2e-5
            rel = np.linalg.norm(G[name] - num) / (np.linalg.norm(G[name]) + np.linalg.norm(num))
            worst = max(worst, rel)
    check(worst < 1e-6, f"(i) 逆伝播と中心差分の相対誤差の最大 {worst:.2e}")


def exp_causal():
    same, moved = True, []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        P = init(rng, K=11, d=16, L=3)
        w = rng.integers(0, 11, 12)
        for t in (1, 5, 11):
            w2 = w.copy()
            w2[t:] = (w2[t:] + 1 + rng.integers(0, 10, 12 - t)) % 11
            a, _ = forward(P, w, 4, 3)
            b, _ = forward(P, w2, 4, 3)
            same &= np.array_equal(a[:t], b[:t])
            a, _ = forward(P, w, 4, 3, causal=False)
            b, _ = forward(P, w2, 4, 3, causal=False)
            moved.append(np.abs(a[:t] - b[:t]).max())
    check(same, "(ii) マスクあり: t 行目までがビット単位で一致")
    check(min(moved) > 1e-8, f"(ii) マスクなし: 差の最大値の最小 {min(moved):.2e}")


def exp_scale():
    T, R = 16, 2000
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        res = {}
        bound_ok = True
        for dk in (4, 16, 64, 256, 1024):
            q = rng.standard_normal((R, dk))
            k = rng.standard_normal((R, T, dk))
            s = np.einsum("rd,rtd->rt", q, k)
            out = {}
            for name, c in (("div", 1 / np.sqrt(dk)), ("raw", 1.0)):
                p = softmax(s * c)
                m = p.max(axis=1)
                J = np.einsum("ri,ij->rij", p, np.eye(T)) - p[:, :, None] * p[:, None, :]
                nJ = np.linalg.eigvalsh(J)[:, -1]
                bound_ok &= bool(np.all(nJ <= 2 * (1 - m) + 1e-12))
                out[name] = (m, nJ)
            diff = out["raw"][0] - out["div"][0]
            res[dk] = {n: tuple((a.mean(), a.std(ddof=1) / np.sqrt(R)) for a in v) for n, v in out.items()}
            f = res[dk]
            print(f"  seed {seed} d_k={dk:4d} m割る {f['div'][0][0]:.4f}({f['div'][0][1]:.4f}) "
                  f"m割らない {f['raw'][0][0]:.4f}({f['raw'][0][1]:.4f}) "
                  f"差 {diff.mean():.4f}({diff.std(ddof=1)/np.sqrt(R):.4f}) "
                  f"|J|割る {f['div'][1][0]:.4f}({f['div'][1][1]:.4f}) |J|割らない {f['raw'][1][0]:.4f}({f['raw'][1][1]:.4f})")
        ms = [res[dk]["raw"][0][0] for dk in (4, 16, 64, 256, 1024)]
        check(all(a < b for a, b in zip(ms, ms[1:])) and ms[-1] >= 0.9, f"(iii a) seed {seed}")
        g = np.random.default_rng(seed + 1000).standard_normal((20000, T))
        m0 = softmax(g).max(axis=1)
        se = np.hypot(m0.std(ddof=1) / np.sqrt(len(m0)), res[1024]["div"][0][1])
        gap = res[1024]["div"][0][0] - m0.mean()
        check(abs(gap) <= 4 * se, f"(iii b) seed {seed}: 直接の値 {m0.mean():.4f}、差 {gap:+.4f}、4SE {4*se:.4f}")
        check(bound_ok, f"(iii c) seed {seed}: |J| <= 2(1-m)")


class Count:
    n = 0

    def mm(self, A, B):
        self.n += A.shape[0] * A.shape[1] * B.shape[1]
        return A @ B


def layer_rows(P, l, X, rows, cache, h, c):
    """層 l を、X（新しく計算する行だけ）に適用する。cache は過去の鍵と値。"""
    d = X.shape[1]
    dk = d // h
    Y, _ = ln_fwd(X, P[f"g1_{l}"], P[f"b1_{l}"])
    Q, Kn, Vn = c.mm(Y, P[f"WQ{l}"]), c.mm(Y, P[f"WK{l}"]), c.mm(Y, P[f"WV{l}"])
    Ka = np.vstack([cache[0], Kn])
    Va = np.vstack([cache[1], Vn])
    O = np.zeros_like(Q)
    for i, t in enumerate(rows):  # t は 1 始まりの位置
        for r in range(h):
            s = slice(r * dk, (r + 1) * dk)
            z = c.mm(Q[i:i + 1, s], Ka[:t, s].T) / np.sqrt(dk)
            O[i:i + 1, s] = c.mm(softmax(z), Va[:t, s])
    X1 = X + c.mm(O, P[f"WO{l}"])
    Y2, _ = ln_fwd(X1, P[f"g2_{l}"], P[f"b2_{l}"])
    H = np.tanh(c.mm(Y2, P[f"W1_{l}"]) + P[f"c1_{l}"])
    return X1 + c.mm(H, P[f"W2_{l}"]) + P[f"c2_{l}"], (Ka, Va)


def exp_cache():
    L, d, h, T = 3, 16, 4, 32
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        P = init(rng, K=11, d=d, L=L)
        w = rng.integers(0, 11, T)
        empty = (np.zeros((0, d)), np.zeros((0, d)))
        caches = [empty] * L
        worst, count_ok, total_inc = 0.0, True, 0
        for t in range(1, T + 1):
            x = P["E"][:, w[t - 1:t]].T
            for l in range(L):
                c = Count()
                x, caches[l] = layer_rows(P, l, x, [t], caches[l], h, c)
                count_ok &= c.n == 12 * d * d + 2 * t * d
                total_inc += c.n
            z, _ = ln_fwd(x, P["gf"], P["bf"])
            full, _ = forward(P, w[:t], h, L)
            worst = max(worst, np.abs(z @ P["U"] - full[-1:]).max())
        x = P["E"][:, w].T
        total_full = 0
        for l in range(L):
            c = Count()
            x, _ = layer_rows(P, l, x, range(1, T + 1), empty, h, c)
            count_ok &= c.n == 12 * T * d * d + T * (T + 1) * d
            total_full += c.n
        check(worst < 1e-10, f"(iv) seed {seed}: 差の最大 {worst:.2e}")
        check(count_ok and total_inc == total_full,
              f"(iv) seed {seed}: 掛け算の回数が式と一致（1語ずつの合計 {total_inc}、全体1回 {total_full}）")


def figure_data():
    """本文の最初の図の値（合否には使わない）。1組の q と8個の k の先頭 d_k 成分を使う。"""
    rng = np.random.default_rng(7)
    q = rng.standard_normal(1024)
    k = rng.standard_normal((8, 1024))
    for dk in (4, 64, 1024):
        s = k[:, :dk] @ q[:dk]
        print(f"  図 d_k={dk}: 割る", np.round(softmax(s / np.sqrt(dk)), 4).tolist(),
              "割らない", np.round(softmax(s), 4).tolist())


if __name__ == "__main__":
    t0 = time.time()
    print("numpy", np.__version__, "python", sys.version.split()[0])
    figure_data()
    exp_grad()
    exp_causal()
    exp_scale()
    exp_cache()
    print(f"time {time.time()-t0:.1f}s  fail {len(FAIL)}")
    sys.exit(1 if FAIL else 0)
