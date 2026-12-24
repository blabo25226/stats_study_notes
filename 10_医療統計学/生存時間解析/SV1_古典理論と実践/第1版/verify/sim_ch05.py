"""SV1 第5章：比例ハザード性が破れたときの、2群比較の検定の検出力（乱数を使う実験）。

目的：帰無仮説のもとで有意水準が守られるかと、差の形によって検出力の順位がどう変わるかを見る。

設定（結果を見る前に固定した。時間の単位は年）
  各群150人。群0のハザードは log2（中央値1年）。打ち切りは T と独立で、特に断らなければ両群とも C~U(1,4)。
  群1のハザードは、群0のハザードに次のハザード比を掛けたもの。
    帰無a : 1（打ち切りは両群同じ）
    帰無b : 1（群1の打ち切りだけ C~U(0,3)。両群で違う）
    比例  : 0.7
    遅発  : 1年まで 1、その後 0.5
    早期  : 0.5年まで 0.4、その後 1
    交差  : 0.75年まで 0.5、その後 r。r はログランク統計量の行き先（本文の命題の μ(ω)、ω=1）が 0 になるように
            数値計算で決める。
  検定（どれも両側5%）：ログランク、G^{1,0}、G^{0,1}、MaxCombo（この三つの |Z| の最大値）、RMST の差（τ=3年）。
    重みは併合したカプラン・マイヤー推定量の左極限で作る。
    MaxCombo の p 値は、V の共分散行列をもつ2次元正規分布から計算する（U_{00}=U_{10}+U_{01} なので2次元で足りる）。
    RMST の差の分散はグリーンウッド型。τ の前に観察が打ち切りで終わる標本では、曲線を最後の値のまま延ばす。
  反復数 R=20000（各条件）。MCSE は 5% の近くで 0.15 ポイント、最大でも 0.36 ポイント。
  シード 20261226。条件ごとに SeedSequence.spawn で独立な乱数列を使う（条件の間で共通乱数は使わない）。

合否の基準（結果を見る前に固定した）
  (i)  帰無a・帰無bで、5つの検定の棄却割合がすべて 4.1%〜5.9%（設計書の 5±0.9%）に入る。
       この幅は反復 5000 回での 3 MCSE として決めたもの。20000 回での 3 MCSE は ±0.46 ポイントなので、
       こちらに入るかどうかも表示する（合否には使わない）。
  (ii) 比例の場合、ログランク検定の検出力が、シェーンフェルドの式
       Φ(|log 0.7| sqrt(平均イベント数/4) - 1.96) + Φ(-|log 0.7| sqrt(平均イベント数/4) - 1.96)
       と 2 ポイント以内で合う（式は近似なので、MCSE の3倍 0.9 ポイントに近似の誤差を見込んだ）。
  どちらかが破れたら非0で終わる。
予想（合否には使わない）：遅発では G^{0,1}、早期では G^{1,0} がログランクより高い。交差ではログランクが5%近くまで落ちる。

追加の確認（査読の指摘を受けて後から加えた。査読で報告された値を見た後に基準を決めたので、
本文の主張が崩れていないかの点検にあたる。上の実験とは別のシードを使い、上の数値には影響しない）
  (A) 独立打ち切りを外す反例（本文 反例5.8）：群1は (率0.1、脱落なし) と (率0.4、率0.3 で脱落) が半数ずつ、
      群0は T の分布が同じで脱落なし。各群 150・1000・5000 人、2000 回。
      基準：U/sqrt(V) の平均が負で、人数とともに下がる。5000 人の棄却割合が 99% を超える。
  (B) 交差の反例（本文 反例5.13）：各群 2000・200000 人、200000 回。
      基準：棄却割合が、極限の値 2{1-Φ(1.96/sqrt(644/615))}=5.55% と 3 MCSE（0.15 ポイント）以内で合う。
  (C) (K4) を外す例（本文 定理5.7の後）：打ち切りなし、H0、w_j=1+n^{-1/4}sign(x_j)。総人数 200・2000 人、400 回。
      基準：U_w/sqrt(V_w) の平均が人数とともに上がり、2000 人の棄却割合が 95% を超える。

出力：標準出力の表、図 ../figs/ch05_power.pdf、数値 sim_ch05_result.json（本文の表と照合するのに使う）。
使い方: python sim_ch05.py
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
from scipy.stats import norm

SEED, R, NG, TAU, LAM = 20261226, 20000, 150, 3.0, log(2)
Z975 = norm.ppf(0.975)
TESTS = ("logrank", "G10", "G01", "MaxCombo", "RMST")
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch05_power.pdf"


def surv1(t, cut, h1, h2):
    """群1の生存関数。ハザード比は cut まで h1、その後 h2"""
    return np.exp(-LAM * (h1 * np.minimum(t, cut) + h2 * np.maximum(t - cut, 0)))


def cens(t):
    """P(C>=t)、C~U(1,4)"""
    return min(1.0, max(0.0, (4 - t) / 3))


def drift(cut, h1, h2, w=lambda s: 1.0):
    """本文の命題の μ(ω)：∫ ω a1 a0/(a1+a0) (λ1-λ0) dt（両群同数、両群 C~U(1,4)）"""
    def f(t):
        s0, s1 = np.exp(-LAM * t), surv1(t, cut, h1, h2)
        lam1 = LAM * (h1 if t < cut else h2)
        return w((s0 + s1) / 2) * 0.5 * cens(t) * s1 * s0 / (s1 + s0) * (lam1 - LAM)
    return sum(quad(f, a, b)[0] for a, b in zip([0, *sorted({cut, 1.0})], [*sorted({cut, 1.0}), 4]))


R_CROSS = brentq(lambda r: drift(0.75, 0.5, r), 1, 6)
SCEN = {  # 名前: (cut, h1, h2, 群1の打ち切りの範囲)
    "null_a": (1.0, 1.0, 1.0, (1, 4)), "null_b": (1.0, 1.0, 1.0, (0, 3)), "PH": (1.0, 0.7, 0.7, (1, 4)),
    "late": (1.0, 1.0, 0.5, (1, 4)), "early": (0.5, 0.4, 1.0, (1, 4)), "cross": (0.75, 0.5, R_CROSS, (1, 4))}
TH = (np.arange(180) + 0.5) * np.pi / 180  # 対称性より [0,π) で足りる


def rmst(x, d):
    """各行を1標本とみて RMST(τ) とその分散の推定値、τ の前に打ち切りで終わったかを返す"""
    order = np.argsort(x, axis=1)
    x, d = np.take_along_axis(x, order, 1), np.take_along_axis(d, order, 1)
    n = x.shape[1]
    risk = (n - np.arange(n)).astype(float)
    use = d & (x <= TAU)
    s = np.cumprod(np.where(use, 1 - 1 / risk, 1.0), axis=1)
    xt = np.minimum(x, TAU)
    nxt = np.concatenate([xt[:, 1:], np.full((len(x), 1), TAU)], axis=1)
    piece = s * (nxt - xt)
    area = np.cumsum(piece[:, ::-1], axis=1)[:, ::-1]  # ∫_{x_i}^τ S^
    with np.errstate(divide="ignore"):
        gw = np.where(risk > 1, 1 / (risk * np.maximum(risk - 1, 1)), 0.0)
    return xt[:, 0] + area[:, 0], np.where(use, area ** 2 * gw, 0).sum(1), (x[:, -1] < TAU) & ~d[:, -1]


def logrank_family(x1, d1, x0, d0):
    """(U10,U01) と、その共分散行列の3成分。同時刻は確率0"""
    x = np.concatenate([x1, x0], 1)
    d = np.concatenate([d1, d0], 1)
    g = np.concatenate([np.ones_like(d1), np.zeros_like(d0)], 1)
    order = np.argsort(x, axis=1)
    d, g = np.take_along_axis(d, order, 1), np.take_along_axis(g, order, 1)
    n = x.shape[1]
    risk = (n - np.arange(n)).astype(float)
    r1 = np.cumsum(g[:, ::-1], axis=1)[:, ::-1].astype(float)
    p = r1 / risk
    s = np.cumprod(np.where(d, 1 - 1 / risk, 1.0), axis=1)
    sl = np.concatenate([np.ones((len(x), 1)), s[:, :-1]], axis=1)  # 左極限
    o = np.where(d, g - p, 0.0)
    v = np.where(d, p * (1 - p), 0.0)
    a, b = sl, 1 - sl
    return ((a * o).sum(1), (b * o).sum(1), (a * a * v).sum(1), (a * b * v).sum(1), (b * b * v).sum(1), d.sum(1))


def maxcombo_p(m, v10, c, v01):
    """max(|Z00|,|Z10|,|Z01|)=m の両側 p 値。2次元標準正規を極座標で積分する"""
    l11 = np.sqrt(v10)
    l21 = c / l11
    l22 = np.sqrt(np.maximum(v01 - l21 ** 2, 1e-15))
    v00 = v10 + 2 * c + v01
    ct, st = np.cos(TH)[None], np.sin(TH)[None]
    z10 = np.abs(np.repeat(ct, len(m), 0))
    z01 = np.abs(l21[:, None] * ct + l22[:, None] * st) / np.sqrt(v01)[:, None]
    z00 = np.abs((l11 + l21)[:, None] * ct + l22[:, None] * st) / np.sqrt(v00)[:, None]
    h = np.maximum(np.maximum(z10, z01), z00)
    return np.exp(-(m[:, None] ** 2) / (2 * h ** 2)).mean(1)


def run(job):
    name, ss, reps = job
    cut, h1, h2, (lo, hi) = SCEN[name]
    rng = np.random.default_rng(ss)
    rej, ev, ext, zsum, done = np.zeros(5), 0, 0, np.zeros(3), 0
    while done < reps:
        m = min(2500, reps - done)
        t0 = rng.exponential(1 / LAM, (m, NG))
        e = rng.exponential(1 / LAM, (m, NG))
        t1 = np.where(e <= h1 * cut, e / h1, cut + (e - h1 * cut) / h2)
        c0, c1 = rng.uniform(1, 4, (m, NG)), rng.uniform(lo, hi, (m, NG))
        x1, d1, x0, d0 = np.minimum(t1, c1), t1 <= c1, np.minimum(t0, c0), t0 <= c0
        u10, u01, v10, cov, v01, k = logrank_family(x1, d1, x0, d0)
        z = np.stack([(u10 + u01) / np.sqrt(v10 + 2 * cov + v01), u10 / np.sqrt(v10), u01 / np.sqrt(v01)])
        a1, s1, e1 = rmst(x1, d1)
        a0, s0, e0 = rmst(x0, d0)
        zr = (a1 - a0) / np.sqrt(s1 + s0)
        rej[:3] += (np.abs(z) > Z975).sum(1)
        rej[3] += (maxcombo_p(np.abs(z).max(0), v10, cov, v01) < 0.05).sum()
        rej[4] += (np.abs(zr) > Z975).sum()
        ev += k.sum()
        ext += (e1 | e0).sum()
        zsum += z.sum(1)
        done += m
    return name, (rej / reps).tolist(), ev / reps, ext / reps, (zsum / reps).tolist()


def biased(rng, m, ng):
    """(A) の U/sqrt(V)。m 標本"""
    def life():
        bad = rng.random((m, ng)) < 0.5
        return bad, rng.exponential(1, (m, ng)) / np.where(bad, 0.4, 0.1)
    bad, t1 = life()
    c1 = np.where(bad, rng.exponential(1 / 0.3, (m, ng)), np.inf)
    _, t0 = life()
    u10, u01, v10, cov, v01, _ = logrank_family(np.minimum(t1, c1), t1 <= c1, t0, np.ones_like(t0, bool))
    return (u10 + u01) / np.sqrt(v10 + 2 * cov + v01)


def crossing(rng, m, ng):
    """(B) の U/sqrt(V)。2時点、打ち切りなし（ハザードは群1が 1/4, 2/3、群0が 1/2, 1/4）"""
    r1 = r0 = np.full(m, ng)
    u = v = 0.0
    for l1, l0 in ((1 / 4, 1 / 2), (2 / 3, 1 / 4)):
        d1, d0 = rng.binomial(r1, l1), rng.binomial(r0, l0)
        n, d = r1 + r0, d1 + d0
        u = u + d1 - r1 * d / n
        v = v + (r1 / n) * (r0 / n) * d * (n - d) / (n - 1)
        r1, r0 = r1 - d1, r0 - d0
    return u / np.sqrt(v)


def peeking(rng, m, n):
    """(C) の U_w/sqrt(V_w)。両群同数、打ち切りなしなので、死亡の順の群の並びだけで決まる"""
    g = rng.permuted(np.tile(np.r_[np.ones(n // 2), np.zeros(n // 2)], (m, 1)), axis=1)
    p = np.cumsum(g[:, ::-1], axis=1)[:, ::-1] / (n - np.arange(n))
    x = g - p
    w = 1 + n ** -0.25 * np.sign(x)
    return (w * x).sum(1) / np.sqrt((w ** 2 * p * (1 - p)).sum(1))


def extra():
    """追加の確認 (A)〜(C)。結果と、満たさなかった基準を返す"""
    sa, sb, sc = (np.random.default_rng(q) for q in np.random.SeedSequence([SEED, 5]).spawn(3))
    summ = lambda z: {"meanZ": float(z.mean()), "reject": float((np.abs(z) > Z975).mean())}
    a = {k: summ(np.concatenate([biased(sa, 100, k) for _ in range(20)])) for k in (150, 1000, 5000)}
    b = {k: summ(crossing(sb, 200000, k)) for k in (2000, 200000)}
    c = {k: summ(peeking(sc, 400, k)) for k in (200, 2000)}
    lim = 2 * norm.sf(Z975 / sqrt(644 / 615))
    for name, r in (("A 反例5.8", a), ("B 反例5.13", b), ("C (K4)を外す", c)):
        for k, q in r.items():
            print(f"{name}  人数 {k}: 平均Z {q['meanZ']:+.2f}、棄却割合 {100 * q['reject']:.2f}%")
    print(f"B の極限の棄却確率 {100 * lim:.2f}%")
    bad = []
    if not (0 > a[150]["meanZ"] > a[1000]["meanZ"] > a[5000]["meanZ"] and a[5000]["reject"] > 0.99):
        bad.append("(A)")
    if any(abs(q["reject"] - lim) > 3 * sqrt(lim * (1 - lim) / 200000) for q in b.values()):
        bad.append("(B)")
    if not (0 < c[200]["meanZ"] < c[2000]["meanZ"] and c[2000]["reject"] > 0.95):
        bad.append("(C)")
    return {"biased": a, "crossing": b, "crossing_limit": lim, "peeking": c}, bad


def main():
    print(f"Python {platform.python_version()} / NumPy {np.__version__} / SciPy {scipy.__version__} / シード {SEED} / 反復 {R}")
    print(f"交差の後半のハザード比 r={R_CROSS:.4f}")
    jobs = [(k, ss, R) for k, ss in zip(SCEN, np.random.SeedSequence(SEED).spawn(len(SCEN)))]
    with ProcessPoolExecutor() as ex:
        res = {r[0]: r[1:] for r in ex.map(run, jobs)}
    failed = []
    print("条件     " + " ".join(f"{t:>8s}" for t in TESTS) + "  平均イベント数  延長  平均Z(LR,G10,G01)")
    for k, (p, ev, ext, z) in res.items():
        print(f"{k:8s} " + " ".join(f"{100 * q:8.2f}" for q in p) + f"  {ev:8.1f}  {ext:.4f}  " + " ".join(f"{q:+.2f}" for q in z))
        if k.startswith("null") and not all(0.041 <= q <= 0.059 for q in p):
            failed.append(f"(i) {k}")
    mu = abs(log(0.7)) * sqrt(res["PH"][1] / 4)
    sch = norm.cdf(mu - Z975) + norm.cdf(-mu - Z975)
    print(f"シェーンフェルドの式 {100 * sch:.2f}%、実験 {100 * res['PH'][0][0]:.2f}%")
    if abs(sch - res["PH"][0][0]) > 0.02:
        failed.append("(ii)")
    worst = max(abs(q - 0.05) for k in ("null_a", "null_b") for q in res[k][0])
    print(f"帰無仮説での 5% からのずれの最大 {100 * worst:.2f} ポイント"
          f"（3 MCSE = {300 * sqrt(0.05 * 0.95 / R):.2f} ポイント）")
    more, bad = extra()
    failed += bad
    (HERE / "sim_ch05_result.json").write_text(json.dumps(
        {"r_cross": R_CROSS, "schoenfeld": sch,
         "scenarios": {k: {"reject": p, "events": ev, "extended": ext, "meanZ": z} for k, (p, ev, ext, z) in res.items()},
         "extra": more},
        indent=1), encoding="utf-8")
    draw(res)
    if failed:
        sys.exit("基準を満たさない：" + "、".join(failed))
    print("基準 (i)(ii) と追加の確認 (A)〜(C) を満たした")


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
    names = {"PH": "比例", "late": "遅発", "early": "早期", "cross": "交差"}
    fig, ax = plt.subplots(2, 4, figsize=(6.5, 3.3), sharey="row", gridspec_kw={"height_ratios": [1, 0.95]})
    t = np.linspace(0, 4, 400)
    col = ("#1F4E79", "#2E6B30", "#B35C00", "#5B3A8C", "#555555")
    lab = ("LR", r"$G^{1,0}$", r"$G^{0,1}$", "Max", "RMST")
    for j, (k, title) in enumerate(names.items()):
        cut, h1, h2, _ = SCEN[k]
        a, b = ax[0, j], ax[1, j]
        a.plot(t, np.exp(-LAM * t), color="#A12A2A", lw=1.3, ls="--")
        a.plot(t, surv1(t, cut, h1, h2), color="#1F4E79", lw=1.5)
        a.set_title(title, fontsize=9)
        a.set_ylim(0, 1.02)
        a.set_xlim(0, 4)
        a.set_xticks(range(5))
        a.set_xlabel("年", labelpad=1)
        for i, q in enumerate(res[k][0]):
            b.bar(i, q, color=col[i], width=0.72)
            b.text(i, q + 0.015, f"{100 * q:.0f}", ha="center", fontsize=7)
        b.axhline(0.05, color="black", lw=0.7, ls=":")
        b.set_ylim(0, 1)
        b.set_xticks(range(5), lab, fontsize=6.4)
        for q in (a, b):
            for side in ("top", "right"):
                q.spines[side].set_visible(False)
    ax[0, 0].set_ylabel("生存確率")
    ax[1, 0].set_ylabel("検出力")
    fig.tight_layout(pad=0.4, w_pad=0.7)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
