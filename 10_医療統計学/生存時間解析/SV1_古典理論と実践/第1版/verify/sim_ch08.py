"""SV1 第8章：時間を粗く丸めたときの、同時刻（タイ）の処理の比較（乱数を使う実験）。

目的：連続な比例ハザードモデルのデータの時間を粗く丸めていき、タイの処理ごとに、
      (1) 対数ハザード比の推定値が、数値計算で求めた極限のとおりにずれるか、
      (2) β=0 のスコア検定の棄却割合が、極限の分布から予想したとおりに変わるか、を見る。

設定（結果を見る前に固定した。時間の単位は年）
  2群、各群500人。群0のハザードは log2（中央値1年）。打ち切りは2年での一斉の終了だけ。
  時間は幅 Δ の区間の右端へ切り上げる。Δ = 1/52, 1/12, 1/4, 1/2, 1。
  実験1：群1のハザードは群0の2倍（β0=log2）。反復 4000 回。
    処理：ブレスロー、エフロン、連続の正確法（順序の平均）、離散の正確法（条件付き尤度）。
    同じ標本を5通りに丸めるので、Δ と処理の間では共通の乱数を使っている。
    丸めないデータの部分尤度の推定値との差をとり、有限標本の偏りの大部分を打ち消す。
  実験2：β0=0。反復 20000 回。β=0 のスコア検定（両側5%）の棄却割合。
    処理：ブレスロー、エフロン、ログランク（＝離散の正確法のスコア検定）。
  シード 20261228。SeedSequence.spawn で、実験と分割ごとに独立な乱数列を使う。

比べる理論値
  実験1：n→∞ の極限のスコア方程式（本文の命題「ブレスロー近似の偏り」の証明の式と、同じ考えでエフロン、
         離散の正確法について立てた式）の根。連続の正確法は、丸めた順序の情報の正しい尤度なので β0 とする。
  実験2：スコア検定の統計量は c×χ²_1 に近づく。c は、時点の重み w_j=n_j d_j の極限（両群の割合は等しい）で
         ブレスロー Σ D_j(1-h_j)/Σ D_j、エフロン Σ D_j f_j²(1-h_j)/Σ D_j、ログランク 1。
         h_j はハザード、D_j はイベントの割合の極限、f_j=-log(1-h_j)/h_j。

合否の基準（結果を見る前に固定した）
  (i)   丸めないデータの推定値の平均が、log2 と 3 MCSE + 0.005 以内で合う。
  (ii)  実験1のどの Δ とどの処理でも、|平均の差 - (極限 - log2)| <= 3 MCSE + 0.005。
        0.005 は、有限標本（1000人）の偏りの差として見込んだ幅。
  (iii) 実験2のどの Δ と処理でも、|棄却割合 - 極限からの予想| <= 3 MCSE + 0.002。
        0.002 は、正規近似の誤差として見込んだ幅。
  (iv)  丸めない推定値の平均の MCSE が log2 の 2% 以下。
  どれかが破れたら非0で終わる。

追加の確認（実験2の結果を見た後に加えた）
  ログランクの棄却割合が、予想の 5% より約 3 MCSE 低かった。偶然かどうかを確かめるため、別のシード 20261229、
  反復 200000 回、幅 1/4 と 1 を先に決めて、ログランクだけをくり返した。基準は、5% との差が 3 MCSE + 0.002 以内。

追加の確認の2回め（独立検証の指摘を受けて加えた）
  実験2で予想との差が 3 MCSE を超えたのは、ログランクの幅 1/52 と 1/12、エフロンの幅 1/12 の三つだった
  （(iii) の幅 0.002 を足した基準には入っている）。1回めの追加の確認は、この三つを含んでいなかった。
  別のシード 20261230、反復 200000 回、幅 1/52 と 1/12、ログランクとエフロンを先に決めて、1回だけくり返した。
  基準は、設計書の共通規約に合わせて、予想との差が 3 MCSE 以内（幅を足さない）。

出力：標準出力の表、数値 sim_ch08_result.json、図 ../figs/ch08_ties.pdf。
使い方: python sim_ch08.py
"""
import json
import pathlib
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import norm

SEED, NG, TAU, LAM = 20261228, 500, 2.0, log(2)
R1, R2, CHUNK1, CHUNK2 = 4000, 20000, 100, 500
SEED3, R3 = 20261229, 200000  # 追加の確認
SEED4, WIDTHS4 = 20261230, ("1/52", "1/12")  # 追加の確認の2回め（反復は R3 回）
WIDTHS = {"1/52": 104, "1/12": 24, "1/4": 8, "1/2": 4, "1": 2}  # 幅: 2年までの区間の数
METHODS = ("breslow", "efron", "order", "discrete")
Z975 = norm.ppf(0.975)
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch08_ties.pdf"
GX, GW = np.polynomial.legendre.leggauss(160)
GX, GW = (GX + 1) / 2, GW / 2


def counts(t1, t0, m):
    """(標本, 時点) ごとの n1, n0, d1, d0"""
    out = []
    for t in (t1, t0):
        k = np.ceil(t * m / TAU).astype(int)  # 区間の番号 1..m、m+1 以上は打ち切り
        k = np.minimum(k, m + 1)
        d = np.stack([(k == j).sum(1) for j in range(1, m + 1)], 1)
        n = t.shape[1] - np.concatenate([np.zeros((len(t), 1), int), np.cumsum(d, 1)[:, :-1]], 1)
        out += [n, d]
    n1, d1, n0, d0 = out
    return n1.astype(float), n0.astype(float), d1.astype(float), d0.astype(float)


# ---------------- 各処理のスコア（β の関数）と情報量
def s_breslow(b, n1, n0, d1, d0):
    p = n1 / (n1 + n0 * np.exp(-b)[:, None])
    d = d1 + d0
    return (d1 - d * p).sum(1), (d * p * (1 - p)).sum(1)


def s_efron(b, n1, n0, d1, d0):
    d = d1 + d0
    k = np.arange(int(d.max()))[None, None]
    f = np.where(k < d[..., None], k / np.maximum(d, 1)[..., None], 0)
    a, c = n1[..., None] - f * d1[..., None], n0[..., None] - f * d0[..., None]
    p = np.where(k < d[..., None], a / np.maximum(a + c * np.exp(-b)[:, None, None], 1e-300), 0)
    return d1.sum(1) - p.sum((1, 2)), (p * (1 - p)).sum((1, 2))


def s_discrete(b, n1, n0, d1, d0):
    d = d1 + d0
    x = np.arange(int(np.minimum(d, n1).max()) + 1)[None, None]
    N1, N0, D = n1[..., None], n0[..., None], d[..., None]
    good = (x <= N1) & (x <= D) & (D - x <= N0)
    g = lambda v: gammaln(np.maximum(v, 0) + 1)
    lw = np.where(good, -g(x) - g(N1 - x) - g(D - x) - g(N0 - D + x) + x * b[:, None, None], -np.inf)
    w = np.exp(lw - lw.max(2, keepdims=True))
    w /= w.sum(2, keepdims=True)
    mean = (w * x).sum(2)
    return (d1 - mean).sum(1), ((w * x * x).sum(2) - mean ** 2).sum(1)


def s_order(b, n1, n0, d1, d0):
    """順序の平均：∏(1-x^{r_i}) の重み付き積分のβ微分。x=v^{1/S} と置き換えた形"""
    th = np.exp(b)[:, None, None]
    x, lx = GX[None, None], np.log(GX)[None, None]
    a, c = d1[..., None], d0[..., None]
    m1 = (n1 - d1)[..., None]
    S = th * m1 + (n0 - d0)[..., None]
    y = np.exp(th * lx)
    ok = S[..., 0] > 0
    S = np.where(S > 0, S, 1)
    lf = a * np.log1p(-y) + c * np.log1p(-x) + np.log(S) + (S - 1) * lx + np.log(GW)[None, None]
    w = np.exp(lf - lf.max(2, keepdims=True))
    w /= w.sum(2, keepdims=True)
    q = -a * y * lx / (1 - y)
    d_ = th * (q + m1 / S + m1 * lx)
    dd = d_ + th ** 2 * (-a * y * lx ** 2 / (1 - y) ** 2 - (m1 / S) ** 2)
    e1 = (w * d_).sum(2)
    e2 = (w * dd).sum(2) + (w * d_ ** 2).sum(2) - e1 ** 2
    return np.where(ok, e1, 0).sum(1), -np.where(ok, e2, 0).sum(1)


SCORE = {"breslow": s_breslow, "efron": s_efron, "order": s_order, "discrete": s_discrete}


def solve(f, start):
    b = start.copy()
    for _ in range(30):
        u, i = f(b)
        step = np.clip(u / i, -1, 1)
        b = b + step
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("ニュートン・ラフソン法が収束しない")


def exact_times(t1, t0):
    """丸めないデータ：イベントの順に n1, n0, d1, d0（各時点1件）"""
    t = np.concatenate([t1, t0], 1)
    g = np.concatenate([np.ones_like(t1), np.zeros_like(t0)], 1)
    o = np.argsort(t, 1)
    t, g = np.take_along_axis(t, o, 1), np.take_along_axis(g, o, 1)
    ev = t <= TAU
    n1 = np.cumsum(g[:, ::-1], 1)[:, ::-1]
    n = t.shape[1] - np.arange(t.shape[1])[None]
    return n1, n - n1, np.where(ev, g, 0), np.where(ev, 1 - g, 0)


def exp1(ss):
    rng = np.random.default_rng(ss)
    t0 = rng.exponential(1 / LAM, (CHUNK1, NG))
    t1 = rng.exponential(1 / (2 * LAM), (CHUNK1, NG))
    full = exact_times(t1, t0)
    zero = np.zeros(CHUNK1)
    out = [solve(lambda b: s_breslow(b, *full), zero)]
    for m in WIDTHS.values():
        c = counts(t1, t0, m)
        out += [solve(lambda b, k=k: SCORE[k](b, *c), out[0]) for k in METHODS]  # 丸めない推定値から始める
    return np.stack(out)


def exp2(ss):
    rng = np.random.default_rng(ss)
    t0 = rng.exponential(1 / LAM, (CHUNK2, NG))
    t1 = rng.exponential(1 / LAM, (CHUNK2, NG))
    z = np.zeros(CHUNK2)
    out = []
    for m in WIDTHS.values():
        n1, n0, d1, d0 = c = counts(t1, t0, m)
        ub, ib = s_breslow(z, *c)
        ue, ie = s_efron(z, *c)
        n, d = n1 + n0, d1 + d0
        v = (n1 * n0 * d * (n - d) / (n ** 2 * np.maximum(n - 1, 1))).sum(1)
        out += [(ub ** 2 / ib > Z975 ** 2).sum(), (ue ** 2 / ie > Z975 ** 2).sum(), (ub ** 2 / v > Z975 ** 2).sum()]
    return np.array(out)


def exp3(ss):
    """追加の確認：β0=0 のログランク検定だけ"""
    rng = np.random.default_rng(ss)
    t = rng.exponential(1 / LAM, (2, CHUNK2, NG))
    out = []
    for m in (WIDTHS["1/4"], WIDTHS["1"]):
        n1, n0, d1, d0 = counts(t[0], t[1], m)
        n, d = n1 + n0, d1 + d0
        u = (d1 - n1 * d / n).sum(1)
        out.append((u ** 2 / (n1 * n0 * d * (n - d) / (n ** 2 * (n - 1))).sum(1) > Z975 ** 2).sum())
    return np.array(out)


def exp4(ss):
    """追加の確認の2回め：β0=0 のログランク検定とエフロンのスコア検定"""
    rng = np.random.default_rng(ss)
    t = rng.exponential(1 / LAM, (2, CHUNK2, NG))
    out = []
    for w in WIDTHS4:
        n1, n0, d1, d0 = c = counts(t[0], t[1], WIDTHS[w])
        n, d = n1 + n0, d1 + d0
        u = (d1 - n1 * d / n).sum(1)
        ue, ie = s_efron(np.zeros(CHUNK2), *c)
        out += [(u ** 2 / (n1 * n0 * d * (n - d) / (n ** 2 * (n - 1))).sum(1) > Z975 ** 2).sum(), (ue ** 2 / ie > Z975 ** 2).sum()]
    return np.array(out)


# ---------------- 極限
def limits(m, theta=2.0):
    j = np.arange(m)
    w = TAU / m
    a1, a0 = 0.5 * np.exp(-LAM * theta * w * j), 0.5 * np.exp(-LAM * w * j)
    h1, h0 = 1 - np.exp(-LAM * theta * w), 1 - np.exp(-LAM * w)
    e1, e0 = a1 * h1, a0 * h0
    D = e1 + e0

    def br(b):
        t = np.exp(b)
        return (e1 - D * a1 * t / (a1 * t + a0)).sum()

    def ef(b):
        t = np.exp(b)
        return sum(e1[i] - D[i] * quad(lambda u: t * (a1[i] - u * e1[i]) / (t * (a1[i] - u * e1[i]) + a0[i] - u * e0[i]), 0, 1)[0]
                   for i in range(m))

    def di(b):
        t, s = np.exp(b), 0.0
        for i in range(m):  # 大きな表での条件付き平均：オッズ比が t になる x
            lo, hi = max(0, D[i] - a0[i]), min(a1[i], D[i])
            x = brentq(lambda x: x * (a0[i] - D[i] + x) - t * (a1[i] - x) * (D[i] - x), lo, hi)
            s += e1[i] - x
        return s

    return {"breslow": brentq(br, 0, 2), "efron": brentq(ef, 0, 2), "order": log(theta), "discrete": brentq(di, 0, 3)}


def null_factor(m):
    w = TAU / m
    h = 1 - np.exp(-LAM * w)  # どの時点でも同じ
    f = -log(1 - h) / h
    return {"breslow": 1 - h, "efron": f * f * (1 - h), "logrank": 1.0}


def main():
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / SciPy {scipy.__version__} / シード {SEED}")
    s1, s2 = np.random.SeedSequence(SEED).spawn(2)
    with ProcessPoolExecutor() as ex:
        f1 = ex.map(exp1, s1.spawn(R1 // CHUNK1))
        f2 = ex.map(exp2, s2.spawn(R2 // CHUNK2))
        b = np.concatenate(list(f1), axis=1)
        rej = sum(f2) / R2
        extra = sum(ex.map(exp3, np.random.SeedSequence(SEED3).spawn(R3 // CHUNK2))) / R3
        extra2 = sum(ex.map(exp4, np.random.SeedSequence(SEED4).spawn(R3 // CHUNK2))) / R3
    failed = []
    full = b[0]
    mc = full.std(ddof=1) / sqrt(R1)
    print(f"丸めない推定値：平均 {full.mean():.4f}（MCSE {mc:.4f}）、標準偏差 {full.std(ddof=1):.4f}、真の値 {LAM:.4f}")
    if abs(full.mean() - LAM) > 3 * mc + 0.005:
        failed.append("(i)")
    if mc > 0.02 * LAM:
        failed.append("(iv)")
    res = {"full": {"mean": full.mean(), "mcse": mc, "sd": full.std(ddof=1)}, "beta": {}, "null": {}}
    print("実験1 幅 処理 平均 極限 差の平均 差の予想 MCSE")
    for i, (name, m) in enumerate(WIDTHS.items()):
        lim = limits(m)
        for k, meth in enumerate(METHODS):
            x = b[1 + i * 4 + k]
            dif = x - full
            se = dif.std(ddof=1) / sqrt(R1)
            bad = abs(dif.mean() - (lim[meth] - LAM)) > 3 * se + 0.005
            res["beta"][f"{name}|{meth}"] = {"mean": x.mean(), "limit": lim[meth], "diff": dif.mean(), "mcse_diff": se,
                                               "sd": x.std(ddof=1)}
            print(f"{name:5s} {meth:9s} {x.mean():.4f} {lim[meth]:.4f} {dif.mean():+.4f} {lim[meth] - LAM:+.4f} {se:.5f}"
                  + ("  NG" if bad else ""))
            if bad:
                failed.append(f"(ii) {name} {meth}")
    print("実験2 幅 処理 棄却割合(%) 予想(%)")
    for i, (name, m) in enumerate(WIDTHS.items()):
        for k, (meth, c) in enumerate(null_factor(m).items()):
            p, q = rej[3 * i + k], 2 * norm.sf(Z975 / sqrt(c))
            bad = abs(p - q) > 3 * sqrt(q * (1 - q) / R2) + 0.002
            res["null"][f"{name}|{meth}"] = {"reject": p, "predicted": q}
            print(f"{name:5s} {meth:9s} {100 * p:.2f} {100 * q:.2f}" + ("  NG" if bad else ""))
            if bad:
                failed.append(f"(iii) {name} {meth}")
    print("追加の確認（ログランク、別のシード、20万回）")
    res["null_extra"] = {}
    for name, p in zip(("1/4", "1"), extra):
        bad = abs(p - 0.05) > 3 * sqrt(0.05 * 0.95 / R3) + 0.002
        res["null_extra"][name] = p
        print(f"{name:5s} {100 * p:.3f}" + ("  NG" if bad else ""))
        if bad:
            failed.append(f"追加 {name}")
    print("追加の確認の2回め（別のシード、20万回） 幅 処理 棄却割合(%) 予想(%) 差/MCSE")
    res["null_extra2"] = {}
    for i, name in enumerate(WIDTHS4):
        for k, meth in enumerate(("logrank", "efron")):
            p, q = extra2[2 * i + k], 2 * norm.sf(Z975 / sqrt(null_factor(WIDTHS[name])[meth]))
            z = (p - q) / sqrt(q * (1 - q) / R3)
            res["null_extra2"][f"{name}|{meth}"] = {"reject": p, "predicted": q}
            print(f"{name:5s} {meth:9s} {100 * p:.3f} {100 * q:.3f} {z:+.2f}" + ("  NG" if abs(z) > 3 else ""))
            if abs(z) > 3:
                failed.append(f"追加2 {name} {meth}")
    (HERE / "sim_ch08_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    draw(res)
    if failed:
        sys.exit("基準を満たさない：" + "、".join(failed))
    print("基準 (i)〜(iv) と追加の確認の基準を満たした")


def draw(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    exe = shutil.which("kpsewhich")
    font = subprocess.run([exe, "HaranoAjiGothic-Regular.otf"], capture_output=True, text=True).stdout.strip() if exe else ""
    if not font:
        sys.exit("図の日本語に使う HaranoAjiGothic-Regular.otf（TeX Live に付属）が見つからない")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "Harano Aji Gothic", "font.size": 8, "pdf.fonttype": 3})
    fig, (a, c) = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(5)
    lab = ["1週", "1か月", "3か月", "半年", "1年"]
    sty = {"discrete": ("#5B3A8C", "D", "離散の正確法"), "order": ("#2E6B30", "s", "連続の正確法"),
           "efron": ("#1F4E79", "o", "エフロン"), "breslow": ("#A12A2A", "^", "ブレスロー")}
    for k, (col, mk, nm) in sty.items():
        lim = [res["beta"][f"{w}|{k}"]["limit"] for w in WIDTHS]
        adj = [LAM + res["beta"][f"{w}|{k}"]["diff"] for w in WIDTHS]
        a.plot(x, lim, color=col, lw=1)
        a.plot(x, adj, mk, color=col, ms=4, label=nm, mfc="white" if k == "order" else col)
    a.axhline(LAM, color="black", lw=0.7, ls=":")
    a.set_ylabel(r"$\hat\beta$ の平均")
    a.legend(frameon=False, fontsize=7, loc="upper left")
    a.set_ylim(0.38, 1.16)
    sty2 = {"logrank": ("#5B3A8C", "D", "ログランク"), "efron": ("#1F4E79", "o", "エフロン"), "breslow": ("#A12A2A", "^", "ブレスロー")}
    for k, (col, mk, nm) in sty2.items():
        c.plot(x, [100 * res["null"][f"{w}|{k}"]["predicted"] for w in WIDTHS], color=col, lw=1)
        c.plot(x, [100 * res["null"][f"{w}|{k}"]["reject"] for w in WIDTHS], mk, color=col, ms=4, label=nm)
    c.axhline(5, color="black", lw=0.7, ls=":")
    c.set_ylim(0, 6.5)
    c.set_ylabel("棄却割合（%）")
    c.legend(frameon=False, fontsize=7, loc="lower left")
    for q in (a, c):
        q.set_xticks(x, lab)
        q.set_xlabel("丸めの幅")
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
