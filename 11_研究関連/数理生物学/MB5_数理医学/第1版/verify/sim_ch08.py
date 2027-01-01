"""第8章「機構モデルと臨床統計の接続」の数値実験と図の生成。

目的:
  大きさの模型 y(t)/y0 = (1-p)exp(-dt) + p exp(gt) に個人差と測定誤差を入れた人工のデータで、
  (i)   検査の間隔を変えたときの、悪化の時刻の記録値の中央値のずれ、
  (ii)  経過の分布が同じで検査の間隔だけが違う2群を、ログランク検定が棄却する割合、
  (iii) 負の対照（間隔も同じ2群）で、棄却の割合が名目の水準に合うこと、
  (iv)  確認の規則（次の検査でも基準を超えたら悪化）が、まだ悪化していない時点を
        悪化と記録する割合をどれだけ減らすか
  を調べる。母数はすべて説明用の値で、実データではない。

設定（実行前に固定）:
  時間の単位は週。各人の母数は logit p = logit(0.2)+0.4 Z1, d = 0.15 exp(0.3 Z2),
  g = 0.028 exp(0.3 Z3)（Z は独立な標準正規）。基準の割合 kappa = 0.2。追跡は H = 96 週。
  真の悪化の時刻 tau は、真の曲線の最小値の 1.2 倍に初めて達する時刻（二分法で求める）。
  対数の大きさの測定誤差は、独立な N(0, 0.08^2)。
  乱数は numpy.random.SeedSequence(20270803).spawn(3) の独立な3本（シード 0,1,2）。
  1群 200 人、1シードあたりの試行は M = 1000 回。ログランク検定は両側 5%（|Z|>1.959964、
  同順位は超幾何分布の分散）。

実行前に固定した合格の基準（結果を見た後に変えない）:
  C1（誤差なし、判定は真の値）: 全員で tau <= T_D < tau + D（D=4,12）。また、記録値の下側中央値
     median(T_12) - median(T_4) が [0, 12) にある。
  C2（誤差なし、判定は検査で見た値の最小を使う）: 全員で、記録値 T'_D >= T_D。
  C3: D=4 の群と D=12 の群のログランク検定の棄却の割合 r が、r - 0.05 > 4*SE
     （SE = sqrt(r(1-r)/M)）。
  C4: D=4 対 4、D=12 対 12 のそれぞれで、|r - 0.05| <= 3*sqrt(0.05*0.95/M)。
  C5（測定誤差あり）: D=4,12 のそれぞれで、「真にはまだ悪化していない検査時刻に悪化と記録する」
     人の割合が、確認の規則ありの方が小さく、対応のある差が 4*SE を超える。
失敗条件: C1〜C5 のどれかがどれかのシードで偽なら、不合格として出力に残し、非0で終了する。

基準ではない記述: D=2,4,6,12 の記録値の中央値、C2 の規則で T'_D >= tau + D となる人の割合、
確認の規則による記録の遅れ。

使い方:
    PYTHONIOENCODING=utf-8 python sim_ch08.py
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
P0, D0, G0, KAPPA = 0.2, 0.15, 0.028, 0.2
H, SIGMA, NPG, M = 96, 0.08, 200, 1000
SEED, ZCRIT = 20270803, 1.959964
C = np.log1p(KAPPA)


def size(t, p, d, g):
    return (1 - p) * np.exp(-d * t) + p * np.exp(g * t)


def true_tau(p, d, g):
    """真の最小点と、最小値の (1+KAPPA) 倍に初めて達する時刻（ベクトル化した二分法）。"""
    tstar = np.maximum(0.0, np.log(d * (1 - p) / (g * p)) / (d + g))
    target = (1 + KAPPA) * size(tstar, p, d, g)
    lo = tstar.copy()
    hi = np.log(target / p) / g + 1e-9  # p exp(g hi) >= target だから上からの評価
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = size(mid, p, d, g) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def draw(rng, n):
    z = rng.standard_normal((3, n))
    p = 1 / (1 + np.exp(-(np.log(P0 / (1 - P0)) + 0.4 * z[0])))
    return p, D0 * np.exp(0.3 * z[1]), G0 * np.exp(0.3 * z[2])


def first_index(flag):
    """各行で最初に True となる列番号+1。なければ列数+1（追跡内に記録なし）。"""
    any_ = flag.any(axis=1)
    return np.where(any_, flag.argmax(axis=1) + 1, flag.shape[1] + 1)


def logrank_reject(k1, k0, dt):
    """k = 記録時刻/4（整数）。H を超える値は H で打ち切り。k1,k0 の形は (M, NPG)。"""
    nb = H // 4
    m = k1.shape[0]

    def counts(k):
        k = np.minimum(k * dt // 4, nb + 1)
        idx = (np.arange(m)[:, None] * (nb + 2) + k).ravel()
        return np.bincount(idx, minlength=m * (nb + 2)).reshape(m, nb + 2)[:, 1:nb + 1]

    def run(a, b):
        d1, d0 = counts_cache[a], counts_cache[b]
        n1 = NPG - (np.cumsum(d1, axis=1) - d1)
        n0 = NPG - (np.cumsum(d0, axis=1) - d0)
        n, d = n1 + n0, d1 + d0
        with np.errstate(invalid="ignore", divide="ignore"):
            e1 = np.where(n > 0, d * n1 / n, 0.0)
            v = np.where(n > 1, d * n1 * n0 * (n - d) / (n.astype(float) ** 2 * (n - 1)), 0.0)
        u = (d1 - e1).sum(axis=1)
        var = v.sum(axis=1)
        return np.abs(u) > ZCRIT * np.sqrt(var)

    counts_cache = {0: counts(k1), 1: counts(k0)}
    return run(0, 1)


def records(tau, dt):
    """誤差なしで真の値で判定するときの記録番号（時刻は番号*dt）。"""
    return np.ceil(tau / dt).astype(int)


def measured(p, d, g, dt, noise):
    """検査で見た値で判定する。noise は (n, K+2) の誤差（誤差なしなら 0）。"""
    k = H // dt
    t = dt * np.arange(k + 2)
    z = np.log(size(t[None, :], p[:, None], d[:, None], g[:, None])) + noise
    low = np.minimum.accumulate(z, axis=1)
    over = z[:, 1:k + 1] >= low[:, 1:k + 1] + C
    nxt = z[:, 2:k + 2] >= low[:, 1:k + 1] + C
    return first_index(over), first_index(over & nxt)


def lower_median(x):
    return np.sort(x)[(x.size - 1) // 2]


def one_seed(ss):
    rng = np.random.default_rng(ss)
    n = M * NPG
    # 2群（独立な人）。同じ分布
    pars = [draw(rng, n), draw(rng, n)]
    taus = [true_tau(*q) for q in pars]
    out = {}
    p, d, g = pars[0]
    tau = taus[0]
    T = {dt: records(tau, dt) * dt for dt in (2, 4, 6, 12)}
    out["median_tau"] = float(lower_median(tau))
    out["median_T"] = {dt: int(lower_median(T[dt])) for dt in T}
    out["C1_bounds"] = bool(all(np.all((T[dt] >= tau) & (T[dt] < tau + dt)) for dt in (4, 12)))
    diff = out["median_T"][12] - out["median_T"][4]
    out["C1_diff"] = int(diff)
    out["C1"] = bool(out["C1_bounds"] and 0 <= diff < 12)
    out["C2"], out["C2_late_frac"], out["C2_median"] = True, {}, {}
    for dt in (4, 12):
        plain, _ = measured(p, d, g, dt, 0.0)
        seen = plain <= H // dt
        tp = plain * dt
        ok = np.all(tp[seen] >= T[dt][seen])
        out["C2"] = bool(out["C2"] and ok)
        out["C2_late_frac"][dt] = float(np.mean(tp >= tau + dt))
        out["C2_median"][dt] = int(lower_median(tp))
    # ログランク検定
    def grp(i, dt):
        return records(taus[i], dt).reshape(M, NPG)

    def rate(dt1, dt0):
        k1 = grp(0, dt1) * dt1 // 4
        k0 = grp(1, dt0) * dt0 // 4
        return float(np.mean(logrank_reject(k1, k0, 4)))

    r = rate(4, 12)
    out["reject_4_12"] = r
    out["C3"] = bool(r - 0.05 > 4 * np.sqrt(r * (1 - r) / M))
    out["reject_same"] = {4: rate(4, 4), 12: rate(12, 12)}
    tol = 3 * np.sqrt(0.05 * 0.95 / M)
    out["C4"] = bool(all(abs(v - 0.05) <= tol for v in out["reject_same"].values()))
    # 確認の規則（測定誤差あり）
    out["false"], out["C5"], out["median_rule"] = {}, True, {}
    for dt in (4, 12):
        k = H // dt
        noise = SIGMA * rng.standard_normal((n, k + 2))
        plain, conf = measured(p, d, g, dt, noise)
        f1 = (plain <= k) & (plain * dt < tau)
        f2 = (conf <= k) & (conf * dt < tau)
        delta = f1.astype(float) - f2.astype(float)
        se = delta.std(ddof=1) / np.sqrt(n)
        out["false"][dt] = [float(f1.mean()), float(f2.mean()), float(se)]
        out["C5"] = bool(out["C5"] and delta.mean() > 4 * se)
        out["median_rule"][dt] = [int(lower_median(plain * dt)), int(lower_median(conf * dt))]
    return out


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    for fname in ("Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"):
        if any(f.name == fname for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fname
            break
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 9
    FIGS.mkdir(exist_ok=True)
    one = lambda x: np.array([x])
    tau = true_tau(one(P0), one(D0), one(G0))[0]
    t = np.linspace(0, 48, 500)
    y = size(t, P0, D0, G0)
    ts = np.log(D0 * (1 - P0) / (G0 * P0)) / (D0 + G0)
    low = size(ts, P0, D0, G0)
    # 図1: 同じ曲線を4週ごとと12週ごとに測る
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for a, dt, mk in zip(ax, (4, 12), ("o", "s")):
        tj = np.arange(0, 49, dt)
        a.plot(t, y, color="0.6", lw=1)
        a.plot(tj, size(tj, P0, D0, G0), mk, color="#1F4E79", ms=4)
        a.axhline((1 + KAPPA) * low, color="#A12A2A", ls="--", lw=0.8)
        rec = int(np.ceil(tau / dt) * dt)
        a.axvline(rec, color="#1F4E79", lw=0.8, ls=":")
        a.set_title(f"{dt}週ごとの検査：記録は{rec}週")
        a.set_xlabel("時間（週）")
        a.set_ylim(0, 1.2)
    ax[0].set_ylabel("大きさ／治療開始時")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch08_opening.pdf")
    plt.close(fig)
    # 図2: 曲線と基準の線、悪化の時刻と d
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(t, y, color="#1F4E79", label="大きさ")
    ax[0].plot(t, (1 - P0) * np.exp(-D0 * t), color="0.55", ls=":", label="縮む部分")
    ax[0].plot(t, P0 * np.exp(G0 * t), color="0.55", ls="-.", label="増える部分")
    ax[0].axhline((1 + KAPPA) * low, color="#A12A2A", ls="--", label="最小値の1.2倍")
    ax[0].axhline(1 + KAPPA, color="#B35C00", ls=(0, (1, 1)), label="開始時の1.2倍")
    ax[0].plot([ts], [low], "ko", ms=4)
    ax[0].set_ylim(0, 1.4)
    ax[0].set_xlabel("時間（週）")
    ax[0].set_ylabel("大きさ／治療開始時")
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
    ds = np.linspace(0.0005, 0.4, 400)
    ones = np.ones_like(ds)
    tn = true_tau(P0 * ones, ds, G0 * ones)
    lo, hi = np.zeros_like(ds), np.full_like(ds, np.log(1.2 / P0) / G0 + 1)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = size(mid, P0, ds, G0) < 1 + KAPPA
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    ax[1].plot(ds, tn, color="#A12A2A", label="最小値が基準")
    ax[1].plot(ds, lo, color="#B35C00", ls="--", label="開始時が基準")
    ax[1].axhline(np.log1p(KAPPA) / G0, color="0.5", ls=":", label=r"$\log 1.2/g$")
    ax[1].set_xlabel(r"縮む速さ $d$（1/週）")
    ax[1].set_ylabel("悪化の時刻（週）")
    ax[1].set_ylim(0, 85)
    ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch08_curve.pdf")
    plt.close(fig)
    # 図3: 実験の結果（シード0の分布と、確認の規則）
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(3)[0])
    tau_s = true_tau(*draw(rng, M * NPG))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    grid = np.linspace(0, H, 961)
    srt = np.sort(tau_s)
    ax[0].plot(grid, 1 - np.searchsorted(srt, grid, side="right") / srt.size,
               color="0.4", lw=1, label="真の時刻")
    for dt, col, ls in ((4, "#1F4E79", "-"), (12, "#A12A2A", "--")):
        rec = np.sort(records(tau_s, dt) * dt)
        ax[0].step(grid, 1 - np.searchsorted(rec, grid, side="right") / rec.size,
                   where="post", color=col, ls=ls, lw=1, label=f"{dt}週ごとの記録")
    ax[0].axhline(0.5, color="0.7", lw=0.6)
    ax[0].set_xlabel("時間（週）")
    ax[0].set_ylabel("悪化していない割合")
    ax[0].legend(fontsize=7.5, loc="upper right")
    x = np.arange(2)
    for j, (lab, col) in enumerate((("1回で判定", "#A12A2A"), ("確認の規則", "#1F4E79"))):
        vals = [np.mean([r["false"][dt][j] for r in res]) for dt in (4, 12)]
        ax[1].bar(x + (j - 0.5) * 0.35, vals, 0.35, color=col, label=lab)
    ax[1].set_xticks(x, ["4週ごと", "12週ごと"])
    ax[1].set_ylabel("早すぎる悪化の記録の割合")
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.35)
    ax[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ch08_result.pdf")
    plt.close(fig)


def main():
    seqs = np.random.SeedSequence(SEED).spawn(3)
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(one_seed, seqs))
    lines = [f"numpy {np.__version__}, Python {sys.version.split()[0]}",
             f"SeedSequence({SEED}).spawn(3), M={M}, n per group={NPG}"]
    ok = True
    for i, r in enumerate(res):
        lines.append(f"seed {i}: " + json.dumps(r, ensure_ascii=False))
        for c in ("C1", "C2", "C3", "C4", "C5"):
            ok = ok and r[c]
            lines.append(f"  {c}: {'pass' if r[c] else 'FAIL'}")
    lines.append("ALL PASS" if ok else "FAILED")
    text = "\n".join(lines) + "\n"
    (HERE / "sim_ch08_output.txt").write_text(text, encoding="utf-8")
    (HERE / "sim_ch08_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)
    figures(res)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
