"""第10章の数値実験：木の平均の分散、out-of-bag 誤差、候補の変数の数、木の数と深さ、重要度。

目的・理論値（ch10.tex の定理・命題）・合否の基準は、実行の前にここへ固定した。
  乱数: SeedSequence(20261231).spawn(3)。3本のシードそれぞれで同じ実験を行い、値は3本をまとめて出し、
        合否はシードごとにも確かめる。標準誤差は学習用の標本（反復）の間のばらつきから出す。
  模型（A〜D）: X は [0,1]^6 の一様分布、m(x)=2*1{x1>0.5}+2*x2+x3、Y=m(X)+sd*正規。n=100。
        木は二乗誤差の貪欲な分割。ブートストラップは n 個の復元抽出。深さの指定がなければ分けきる。
  A 分散の式  q=6, sd=1。固定した20点。推定用の標本 150組（B=25）から Var G と E Var(g|D) を推定し、
      これとは独立な標本 150組で、B=1,5,25 本の平均の分散を直接測る（組の数はシード1本あたり）。
      合格: 各 B で |直接 - 予測| <= 4 SE（SE は両者の標準誤差の2乗の和の平方根）。
  B OOB      q=2, sd=1, B=25, 150組。OOB 誤差、独立な2000点での森の誤差（25本）、9本（約 B/e）の森の誤差を
      同じ標本で比べる（対応のある差）。予測値: R_hat + V_hat*E[1/K | K>=1]（R, V は独立な2000点から。
      大きさ n と n-1 の違いは系統誤差 0.03 とする）。
      合格: (OOB - 25本の誤差) の平均が 2 SE より大きく正。|OOB - 予測値| の平均差 <= 4 SE + 0.03。
  C 候補の数  q=1,2,4,6, sd=1, 固定した20点、200組、B=30。Var g, Var G, rho=Var G/Var g, 偏り^2,
      B=無限大の MSE - sd^2 を測る。予想: rho は q=1 の方が q=6 より 4SE 以上小さい。これだけを合否にする。
  D 木の数と深さ  q=2, sd=2, 深さ 2, 4, 分けきり。B=1,2,5,10,25,50,100。150組、独立な500点の誤差。
      予想（合否）: 分けきりの森は B=100 でも深さ4の森より誤差が大きい（対応のある差が 4SE より大きい）。
      また B=100 の誤差は B=1 より小さい。
  E 重要度    Y は X と独立な標準正規。x1 は2値、x2 は4値、x3 は連続（独立）。n=200, B=25, q=3, 100組。
      不純度の重要度の割合（和が1）と、独立な500点での置換重要度（二乗誤差の増分の平均）を測る。
      合格: 連続変数の不純度の割合が 2値の割合より 4SE 以上大きい。置換重要度は各変数で |平均| <= 4 SE
      （理論値は 0）。根で固定の分割の減り方の平均 1（命題の値）と、最良の分割の減り方の平均が 1 より大きいことも見る。
失敗条件: どれか1つでも外れたら非0で終了する。シードを変えて通るまで試さない。
変更の記録: 1回目の実行は全項目合格だったが約3分半かかったので、木を1節ずつ作る書き方から、
  深さごとに一括で分割する書き方に改めた。シード、反復数、模型、合否の基準は変えていない
  （候補の変数を引く乱数の使い方が変わったので、値は少し変わる）。
追記: 表の標準誤差（rho、B=無限大の MSE、q=2 と q=4 の MSE の対応のある差）の出力を加えた。
  乱数、反復数、模型、合否の基準は変えていない。
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from math import comb, sqrt

import numpy as np

SEED = 20261231
P = 6
N = 100


def m_true(X):
    return 2.0 * (X[:, 0] > 0.5) + 2.0 * X[:, 1] + X[:, 2]


def grow(rng, X, y, I, Xt, q, depth=10 ** 6, imp=None):
    """I の各行をブートストラップ標本として回帰木をまとめて作り（深さごとに一括で分割）、
    Xt での予測を (木の数, 点の数) で返す。imp には不純度の減り方（木の平均）を足す。"""
    B, n = I.shape
    nt, p = len(Xt), X.shape[1]
    rank = np.column_stack([np.unique(X[:, j], return_inverse=True)[1] for j in range(p)])
    row = I.ravel()                      # まだ葉になっていない学習の行
    node = np.repeat(np.arange(B), n)    # その行がいる節
    trow = np.tile(np.arange(nt), B)     # まだ葉に着いていない予測の点
    tnode = np.repeat(np.arange(B), nt)
    tpos = np.arange(B * nt)
    out = np.empty(B * nt)
    nnode, d = B, 0
    while nnode:
        yy = y[row]
        k = np.bincount(node, minlength=nnode)
        tot = np.bincount(node, weights=yy, minlength=nnode)
        best = np.full(nnode, -np.inf)
        bj = np.zeros(nnode, dtype=int)
        bt = np.zeros(nnode)
        if d < depth:
            ymin, ymax = np.full(nnode, np.inf), np.full(nnode, -np.inf)
            np.minimum.at(ymin, node, yy)
            np.maximum.at(ymax, node, yy)
            usable = ymax > ymin
            chosen = np.ones((nnode, p), dtype=bool)
            if q < p:
                keys = rng.random((nnode, p))
                chosen = keys <= np.sort(keys, axis=1)[:, q - 1:q]
            start = np.concatenate([[0], np.cumsum(k)[:-1]])
            for j in range(p):
                order = np.argsort(node * n + rank[row, j], kind="stable")
                s, r, v = node[order], row[order], X[row[order], j]
                c = np.cumsum(y[r])
                before = np.concatenate([[0.0], c])[start]
                c = c - before[s]
                nl = np.arange(1, len(r) + 1) - start[s]
                valid = np.zeros(len(r), dtype=bool)
                valid[:-1] = (s[1:] == s[:-1]) & (v[1:] > v[:-1])
                valid &= chosen[s, j] & usable[s]
                iv = np.flatnonzero(valid)
                if len(iv) == 0:
                    continue
                sv = s[iv]
                score = c[iv] ** 2 / nl[iv] + (tot[sv] - c[iv]) ** 2 / (k[sv] - nl[iv])
                first = np.flatnonzero(np.concatenate([[True], sv[1:] != sv[:-1]]))
                mx = np.maximum.reduceat(score, first)
                hit = np.flatnonzero(score == np.repeat(mx, np.diff(np.concatenate([first, [len(sv)]]))))
                nodes, ih = np.unique(sv[hit], return_index=True)
                pos = iv[hit[ih]]
                better = mx > best[nodes]
                nodes, pos, mxb = nodes[better], pos[better], mx[better]
                best[nodes] = mxb
                bj[nodes] = j
                bt[nodes] = 0.5 * (v[pos] + v[pos + 1])
        split = np.isfinite(best)
        leaf_value = tot / np.maximum(k, 1)
        done = ~split[tnode]
        out[tpos[done]] = leaf_value[tnode[done]]
        ns = int(split.sum())
        if imp is not None and ns:
            gain = best[split] - tot[split] ** 2 / k[split]
            np.add.at(imp, bj[split], gain / n / B)
        new_id = np.full(nnode, -1)
        new_id[split] = 2 * np.arange(ns)
        keep = split[node]
        row, node = row[keep], node[keep]
        node = new_id[node] + (X[row, bj[node]] > bt[node])
        go = ~done
        trow, tnode, tpos = trow[go], tnode[go], tpos[go]
        tnode = new_id[tnode] + (Xt[trow, bj[tnode]] > bt[tnode])
        nnode, d = 2 * ns, d + 1
    return out.reshape(B, nt)


def data(rng, n, sd):
    X = rng.random((n, P))
    return X, m_true(X) + sd * rng.standard_normal(n)


def forest_preds(rng, X, y, Xt, q, B, depth=10 ** 6):
    I = rng.integers(0, len(y), (B, len(y)))
    ins = np.zeros((B, len(y)), dtype=bool)
    ins[np.arange(B)[:, None], I] = True
    return grow(rng, X, y, I, Xt, q, depth), ins


def job_points(args):
    """固定した点での B 本の予測（実験 A, C）。"""
    ss, x0, q, B = args
    rng = np.random.default_rng(ss)
    X, y = data(rng, N, 1.0)
    return forest_preds(rng, X, y, x0, q, B)[0]


def job_oob(ss):
    rng = np.random.default_rng(ss)
    B, q = 25, 2
    X, y = data(rng, N, 1.0)
    Xt, yt = data(rng, 2000, 1.0)
    preds, ins = forest_preds(rng, X, y, np.vstack([X, Xt]), q, B)
    po, pt = preds[:, :N], preds[:, N:]
    out = ~ins
    K = out.sum(0)
    use = K > 0
    oob = np.mean(((y[use] - (po * out).sum(0)[use] / K[use])) ** 2)
    e25 = np.mean((yt - pt.mean(0)) ** 2)
    e9 = np.mean((yt - pt[:9].mean(0)) ** 2)
    V = np.mean(pt.var(0, ddof=1))
    R = e25 - V / B
    return oob, e25, e9, R, V


def job_depth(ss):
    rng = np.random.default_rng(ss)
    X, y = data(rng, N, 2.0)
    Xt, yt = data(rng, 500, 2.0)
    res = []
    for depth in (2, 4, 10 ** 6):
        preds = forest_preds(rng, X, y, Xt, 2, 100, depth)[0]
        cs = np.cumsum(preds, axis=0)
        res.append([np.mean((yt - cs[B - 1] / B) ** 2) for B in BS])
    return np.array(res)


BS = (1, 2, 5, 10, 25, 50, 100)


def job_imp(ss):
    rng = np.random.default_rng(ss)

    def draw(n):
        return np.column_stack([rng.integers(0, 2, n), rng.integers(0, 4, n), rng.random(n)]).astype(float), \
            rng.standard_normal(n)

    n = 200
    X, y = draw(n)
    Xt, yt = draw(500)
    perm = rng.permutation(500)
    Xs = [Xt]
    for j in range(3):
        Z = Xt.copy()
        Z[:, j] = Xt[perm, j]
        Xs.append(Z)
    allX = np.vstack(Xs)
    imp = np.zeros(3)
    I = rng.integers(0, n, (25, n))
    acc = grow(rng, X, y, I, allX, 3, imp=imp).mean(0).reshape(4, 500)
    err = ((yt - acc) ** 2).mean(1)
    # 根の分割：固定した分割（x3 <= 0.5）と、各変数の最良の分割の減り方
    def gain(mask):
        nl, nr = mask.sum(), n - mask.sum()
        return nl * nr / n * (y[mask].mean() - y[~mask].mean()) ** 2 if nl and nr else 0.0

    fixed = gain(X[:, 2] <= 0.5)
    best = [max(gain(X[:, j] <= t) for t in np.unique(X[:, j])[:-1]) for j in range(3)]
    return imp / imp.sum(), err[1:] - err[0], np.array([fixed] + best)


def se(a, axis=0):
    return np.std(a, axis=axis, ddof=1) / np.sqrt(np.shape(a)[axis])


def var_with_se(M):
    """M: (組, 点) の予測。点ごとの分散の平均と、その標準誤差。"""
    D = len(M)
    z = ((M - M.mean(0)) ** 2).mean(1) * D / (D - 1)
    return z.mean(), se(z)


def decomposition(T):
    """T: (組, B, 点)。Var G と E Var(g|D) の推定と標準誤差（組を単位とする）。"""
    D, B, _ = T.shape
    mean = T.mean(1)
    w = T.var(1, ddof=1).mean(1)
    b = ((mean - mean.mean(0)) ** 2).mean(1) * D / (D - 1)
    zG = b - w / B
    return zG, w


def main():
    fails = []

    def check(name, ok):
        print(("ok  " if ok else "NG  ") + name)
        if not ok:
            fails.append(name)

    roots = np.random.SeedSequence(SEED).spawn(3)
    x0 = np.random.default_rng(12345).random((20, P))
    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 4)) as ex:
        A, Bres, C, Dres, E = [], [], [], [], []
        for root in roots:
            sa, sa2, sb, sc, sd, se_ = root.spawn(6)
            A.append((ex.map(job_points, [(s, x0, 6, 25) for s in sa.spawn(150)], chunksize=2),
                      ex.map(job_points, [(s, x0, 6, 25) for s in sa2.spawn(150)], chunksize=2)))
            Bres.append(ex.map(job_oob, sb.spawn(150), chunksize=2))
            # q ごとの比較は同じ乱数の流れ（共通の学習用の標本）を使う
            kids = sc.spawn(200)
            C.append({q: ex.map(job_points, [(np.random.SeedSequence(s.entropy, spawn_key=s.spawn_key), x0, q, 30)
                                             for s in kids], chunksize=2) for q in (1, 2, 4, 6)})
            Dres.append(ex.map(job_depth, sd.spawn(150), chunksize=2))
            E.append(ex.map(job_imp, se_.spawn(100), chunksize=2))
        A = [(np.array(list(a)), np.array(list(b))) for a, b in A]
        Bres = [np.array(list(r)) for r in Bres]
        C = [{q: np.array(list(v)) for q, v in d.items()} for d in C]
        Dres = [np.array(list(r)) for r in Dres]
        E = [[np.array(v) for v in zip(*list(r))] for r in E]

    print("=== A 分散の式 ===")
    for label, sel in [("seed0", [0]), ("seed1", [1]), ("seed2", [2]), ("all", [0, 1, 2])]:
        est = [decomposition(A[s][0]) for s in sel]
        zG = np.concatenate([e[0] for e in est])
        w = np.concatenate([e[1] for e in est])
        for B in (1, 5, 25):
            direct = [var_with_se(A[s][1][:, :B].mean(1)) for s in sel]
            dv = np.mean([d[0] for d in direct])
            dse = sqrt(sum(d[1] ** 2 for d in direct)) / len(sel)
            zp = zG + w / B
            pred, pse = zp.mean(), se(zp)
            if label == "all":
                print(f"  B={B:2d}: direct {dv:.4f} ({dse:.4f})  predicted {pred:.4f} ({pse:.4f})")
            check(f"A {label} B={B}", abs(dv - pred) <= 4 * sqrt(dse ** 2 + pse ** 2))
        if label == "all":
            print(f"  Var G={zG.mean():.4f} ({se(zG):.4f})  E Var(g|D)={w.mean():.4f}  rho={zG.mean()/(zG.mean()+w.mean()):.3f}")

    print("=== B OOB ===")
    B_, n = 25, N
    pin = (1 - 1 / n) ** n
    pk = np.array([comb(B_, k) * pin ** k * (1 - pin) ** (B_ - k) for k in range(B_ + 1)])
    Einv = sum(pk[k] / k for k in range(1, B_ + 1)) / (1 - pk[0])
    print(f"  E[1/K|K>=1]={Einv:.4f}  1/E K={1/(B_*pin):.4f}")
    for label, R in [("seed0", Bres[0]), ("seed1", Bres[1]), ("seed2", Bres[2]), ("all", np.vstack(Bres))]:
        oob, e25, e9, Rh, Vh = R.T
        d25, d9, dp = oob - e25, oob - e9, oob - (Rh + Vh * Einv)
        if label == "all":
            print(f"  OOB {oob.mean():.4f} ({se(oob):.4f})  test25 {e25.mean():.4f}  test9 {e9.mean():.4f}")
            print(f"  OOB-test25 {d25.mean():.4f} ({se(d25):.4f})  OOB-test9 {d9.mean():.4f} ({se(d9):.4f})  "
                  f"OOB-pred {dp.mean():.4f} ({se(dp):.4f})  R {Rh.mean():.3f} V {Vh.mean():.3f}")
        check(f"B {label} OOB>test25", d25.mean() > 2 * se(d25))
        check(f"B {label} OOB~pred", abs(dp.mean()) <= 4 * se(dp) + 0.03)

    print("=== C 候補の数 ===")
    stats = {}
    for q in (1, 2, 4, 6):
        T = np.concatenate([C[s][q] for s in range(3)])
        zG, w = decomposition(T)
        G = T.mean(1)
        bias2 = np.mean((G.mean(0) - m_true(x0)) ** 2 - (zG.mean() + w.mean() / 30) / len(T))
        vg, vG = zG.mean() + w.mean(), zG.mean()
        stats[q] = (zG, w)
        print(f"  q={q}: Var g {vg:.3f}  Var G {vG:.3f} ({se(zG):.3f})  rho {vG/vg:.3f}  bias2 {bias2:.3f}  "
              f"MSE(inf)-sd2 {bias2+vG:.3f}  MSE(1)-sd2 {bias2+vg:.3f}")
    mse = {}
    for q in (1, 2, 4, 6):
        T = np.concatenate([C[s][q] for s in range(3)])
        zG, w = stats[q]
        # 組ごとの (G - m)^2 - (乱数の分散)/30。平均は上の bias2 + Var G に一致する
        mse[q] = ((T.mean(1) - m_true(x0)) ** 2).mean(1) - w / 30
        tot = zG + w
        r = zG.mean() / tot.mean()
        print(f"  q={q}: se(rho) {se((zG - r * tot) / tot.mean()):.4f}  "
              f"MSE(inf)-sd2 {mse[q].mean():.4f} ({se(mse[q]):.4f})  sets {len(T)}")
    d24 = mse[2] - mse[4]
    print(f"  MSE(inf) q=2 - q=4: {d24.mean():.4f} ({se(d24):.4f})")
    for label, sel in [("seed0", [0]), ("seed1", [1]), ("seed2", [2]), ("all", [0, 1, 2])]:
        def rho(q):
            zG, w = decomposition(np.concatenate([C[s][q] for s in sel]))
            tot = zG + w
            r = zG.mean() / tot.mean()
            return r, (zG - r * tot) / tot.mean()
        r1, i1 = rho(1)
        r6, i6 = rho(6)
        check(f"C {label} rho(q=1) < rho(q=6)", r6 - r1 > 4 * se(i6 - i1))
        print(f"    {label}: rho1={r1:.3f} rho6={r6:.3f} se(diff)={se(i6-i1):.4f}")

    print("=== D 木の数と深さ ===")
    D = np.concatenate(Dres)
    for i, name in enumerate(("depth2", "depth4", "full")):
        print("  " + name + " " + " ".join(f"B{B}:{D[:, i, k].mean():.3f}" for k, B in enumerate(BS))
              + f"  (se at B100 {se(D[:, i, -1]):.3f})")
    for label, R in [("seed0", Dres[0]), ("seed1", Dres[1]), ("seed2", Dres[2]), ("all", D)]:
        diff = R[:, 2, -1] - R[:, 1, -1]
        d1 = R[:, 2, 0] - R[:, 2, -1]
        if label == "all":
            print(f"  full-depth4 at B100: {diff.mean():.4f} ({se(diff):.4f})")
        check(f"D {label} full > depth4 at B=100", diff.mean() > 4 * se(diff))
        check(f"D {label} full B100 < B1", d1.mean() > 4 * se(d1))

    print("=== E 重要度 ===")
    for label, sel in [("seed0", [0]), ("seed1", [1]), ("seed2", [2]), ("all", [0, 1, 2])]:
        share = np.concatenate([E[s][0] for s in sel])
        perm = np.concatenate([E[s][1] for s in sel])
        gains = np.concatenate([E[s][2] for s in sel])
        d = share[:, 2] - share[:, 0]
        if label == "all":
            print("  MDI share " + " ".join(f"{share[:, j].mean():.3f}({se(share[:, j]):.3f})" for j in range(3)))
            print("  perm      " + " ".join(f"{perm[:, j].mean():.4f}({se(perm[:, j]):.4f})" for j in range(3)))
            print("  root gain fixed, best x1, x2, x3 " +
                  " ".join(f"{gains[:, j].mean():.3f}({se(gains[:, j]):.3f})" for j in range(4)))
        check(f"E {label} MDI continuous > binary", d.mean() > 4 * se(d))
        check(f"E {label} permutation ~ 0", bool(np.all(np.abs(perm.mean(0)) <= 4 * se(perm))))
        check(f"E {label} fixed split gain ~ 1", abs(gains[:, 0].mean() - 1) <= 4 * se(gains[:, 0]))

    # 図
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for i, (lab, st) in enumerate([("depth 2", "o-"), ("depth 4", "s--"), ("fully grown", "^:")]):
        ax.errorbar(BS, D[:, i].mean(0), yerr=2 * se(D[:, i]), fmt=st, label=lab, capsize=2, markersize=4)
    ax.axhline(4.0, color="gray", lw=0.8)
    ax.text(1.0, 4.08, "noise variance 4", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xticks(BS)
    ax.set_xticklabels([str(b) for b in BS])
    ax.set_xlabel("number of trees B")
    ax.set_ylabel("test mean squared error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figs" / "ch10_depth.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print("saved", out.name)

    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    print("numpy", np.__version__, "python", sys.version.split()[0])
    sys.exit(main())
