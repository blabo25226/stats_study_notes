"""第10章の乱数実験。

実行: python verify/sim_ch10.py   （第1版 フォルダで。図は figs/ch10_sim.pdf、結果は verify/sim_ch10_result.json）

合否の基準とシードは、実行の前にこのファイルに固定した（結果を見た後に変えない）。
シード 20261226。実験ごと・かたまりごとに SeedSequence.spawn で独立な流れを作る。
比べる刻み幅は、いちばん細かい増分を足し合わせて作る（同じブラウン運動の道。共通乱数）。
離散化の誤差は理論値の式か参照解との差、統計誤差は標準誤差で分けて扱う。

E1  dX = X/2 dt + sqrt(1+X^2) dW, X0=0, T=1。厳密解 X_t = sinh(W_t)。終端の2乗平均平方根の誤差。
    h=2^-3..2^-8, M=200000。基準: 両対数の傾きがオイラー・丸山法で 0.5±0.1、ミルシュタイン法で 1.0±0.1。
E2  dX1=dW1, dX2=X1 dW2, X0=0, T=1。参照は h_f=2^-10 の「面積を省いた近似」Z_f。
    粗い h=2^-3..2^-7, M=200000。理論値 E(Z_f - trap_h)^2=(h-h_f)/4、E(Z_f - euler_h)^2=h/2-h_f/4。
    基準: 各点で |推定-理論| <= 3.5 SE かつ SE <= 5% × 理論値。
E3  dX=-3X dt+2X dW のオイラー・丸山法、X0=1。h=0.1 と 0.25、n=4 歩、M=10^6。
    理論値 E Y_n^2 = R(h)^n, R(h)=(1-3h)^2+4h。基準: |推定-理論| <= 3.3 SE かつ SE <= 2% × 理論値。
    長い時間（t=2,5,10,20）の標本平均は観察だけで、基準を置かない。
E4  dX = X dW（伊藤型）にホイン法。h=1/16, T=1, M=10^6。理論値 E Y_N=(1+h/2)^N。
    基準: |推定-理論| <= 3.5 SE かつ SE <= 1% × 理論値。
E5  dX=-X^3 dt+dW。(a) X0=3, T=1, h=1/2,1/4,1/8,1/16, M=100000。
    基準: オイラー・丸山法の発散の割合（|Y|>10^6 か非有限）が h=1/2 で 0.99 以上、h<=1/8 で 0。
    2つの tamed 法と陰解法は、すべての h で発散 0。
    (b) X0=1, T=1, 参照は h=2^-12 のドリフト陰的法。h=2^-4..2^-9, M=20000, 終端の2乗平均平方根の誤差の傾き。
    基準: tamed(√h 型) 0.5±0.15、tamed(h 型) 1.0±0.2。
E6  CIR: kappa=1, theta=0.2, nu=0.6, X0=0.05, T=1, h=2^-3..2^-7, M=200000。
    基準: オイラー・丸山法で途中に負の値が出る道の割合が、すべての h で正。平方根の変数の陰解法の V は常に正。
    平均の偏りは観察だけ。
傾きの標準誤差は、道を10組に分けて組ごとに回帰した傾きから求める。
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20261226
HERE = pathlib.Path(__file__).resolve().parent
NB = 10  # 組の数


def rngs(exp_id, n):
    ss = np.random.SeedSequence(SEED).spawn(8)[exp_id]
    return [np.random.default_rng(s) for s in ss.spawn(n)]


def coarsen(dw, factor):
    m, n = dw.shape
    return dw.reshape(m, n // factor, factor).sum(axis=2)


def slope(hs, vals):
    return float(np.polyfit(np.log(hs), np.log(vals), 1)[0])


def slope_stats(hs, sq_by_batch):
    """sq_by_batch: (組, 刻み) の2乗誤差の平均。全体の傾きと組ごとの傾きの標準誤差。"""
    total = np.sqrt(sq_by_batch.mean(axis=0))
    s = slope(hs, total)
    per = [slope(hs, np.sqrt(row)) for row in sq_by_batch]
    return s, float(np.std(per, ddof=1) / np.sqrt(len(per))), total.tolist()


# ---------- E1 ----------
E1_L = list(range(3, 9))


def e1_block(args):
    rng, m = args
    fine = 2 ** 8
    dw = rng.standard_normal((m, fine)) * np.sqrt(1.0 / fine)
    exact = np.sinh(dw.sum(axis=1))
    res = []
    for k in E1_L:
        n = 2 ** k
        h = 1.0 / n
        d = coarsen(dw, fine // n)
        ye = np.zeros(m)
        ym = np.zeros(m)
        for i in range(n):
            x = d[:, i]
            ye = ye + 0.5 * ye * h + np.sqrt(1 + ye * ye) * x
            ym = ym + 0.5 * ym * h + np.sqrt(1 + ym * ym) * x + 0.5 * ym * (x * x - h)
        res.append((np.mean((exact - ye) ** 2), np.mean((exact - ym) ** 2)))
    return np.array(res)


# ---------- E2 ----------
E2_L = list(range(3, 8))
E2_F = 10


def e2_block(args):
    rng, m = args
    fine = 2 ** E2_F
    hf = 1.0 / fine
    d1 = rng.standard_normal((m, fine)) * np.sqrt(hf)
    d2 = rng.standard_normal((m, fine)) * np.sqrt(hf)

    def trap(a, b):
        left = np.cumsum(a, axis=1) - a
        return np.sum(left * b, axis=1) + 0.5 * np.sum(a * b, axis=1), np.sum(left * b, axis=1)

    zf, _ = trap(d1, d2)
    out = []
    for k in E2_L:
        n = 2 ** k
        a = coarsen(d1, fine // n)
        b = coarsen(d2, fine // n)
        zc, eu = trap(a, b)
        t = (zf - zc) ** 2
        u = (zf - eu) ** 2
        out.append((t.sum(), (t ** 2).sum(), u.sum(), (u ** 2).sum()))
    return np.array(out), m


# ---------- E3 ----------
def e3_block(args):
    rng, m = args
    out = {}
    for h in (0.1, 0.25):
        y = np.ones(m)
        for _ in range(4):
            y = y * (1 - 3 * h + 2 * np.sqrt(h) * rng.standard_normal(m))
        v = y * y
        out[str(h)] = (v.sum(), (v * v).sum())
    return out, m


def e3_long(rng, m=200000):
    out = {}
    for h in (0.1, 0.25):
        y = np.ones(m)
        n_done = 0
        rows = []
        for t in (2, 5, 10, 20):
            n = int(round(t / h))
            for _ in range(n - n_done):
                y = y * (1 - 3 * h + 2 * np.sqrt(h) * rng.standard_normal(m))
            n_done = n
            R = (1 - 3 * h) ** 2 + 4 * h
            rows.append(dict(t=t, n=n, theory=R ** n, mean=float(np.mean(y * y)),
                             median_abs=float(np.median(np.abs(y)))))
        out[str(h)] = rows
    return out


# ---------- E4 ----------
def e4_block(args):
    rng, m = args
    h = 1.0 / 16
    y = np.ones(m)
    for _ in range(16):
        d = np.sqrt(h) * rng.standard_normal(m)
        yt = y + y * d
        y = y + 0.5 * (y + yt) * d
    return y.sum(), (y * y).sum(), m


# ---------- E5 ----------
def implicit_step(c, h):
    """y + h y^3 = c の実数解（単調なので1つ）。カルダノの公式の双曲線関数の形。"""
    p = 1.0 / h
    s = np.sqrt(p / 3.0)
    return 2 * s * np.sinh(np.arcsinh(1.5 * c * np.sqrt(3.0 / p)) / 3.0)


def step(kind, y, h, dw):
    if kind == "euler":
        return y - y ** 3 * h + dw
    if kind == "tamed_sqrt":
        b = -y ** 3
        return y + b / (1 + np.sqrt(h) * np.abs(b)) * h + dw
    if kind == "tamed_h":
        b = -y ** 3
        return y + b / (1 + h * np.abs(b)) * h + dw
    return implicit_step(y + dw, h)


KINDS = ["euler", "tamed_sqrt", "tamed_h", "implicit"]


def e5a(rng, m=100000):
    fine = 2 ** 10
    dw = rng.standard_normal((m, fine)) * np.sqrt(1.0 / fine)
    out = []
    ref = np.full(m, 3.0)
    for i in range(fine):
        ref = step("implicit", ref, 1.0 / fine, dw[:, i])
    for n in (2, 4, 8, 16):
        h = 1.0 / n
        d = coarsen(dw, fine // n)
        row = dict(h=h)
        for kind in KINDS:
            y = np.full(m, 3.0)
            bad = np.zeros(m, dtype=bool)
            with np.errstate(over="ignore", invalid="ignore"):
                for i in range(n):
                    y = step(kind, y, h, d[:, i])
                    bad |= ~(np.abs(y) <= 1e6)
                    y = np.where(bad, 0.0, y)
            row[kind] = dict(frac=float(bad.mean()),
                             m2=float(np.mean(y[~bad] ** 2)) if (~bad).any() else None)
        out.append(row)
    return out, float(np.mean(ref ** 2)), float(np.std(ref ** 2, ddof=1) / np.sqrt(m))


E5_L = list(range(4, 10))


def e5b_block(args):
    rng, m = args
    fine = 2 ** 12
    dw = rng.standard_normal((m, fine)) * np.sqrt(1.0 / fine)
    ref = np.ones(m)
    for i in range(fine):
        ref = step("implicit", ref, 1.0 / fine, dw[:, i])
    out = []
    for k in E5_L:
        n = 2 ** k
        h = 1.0 / n
        d = coarsen(dw, fine // n)
        row = []
        for kind in ("tamed_sqrt", "tamed_h"):
            y = np.ones(m)
            for i in range(n):
                y = step(kind, y, h, d[:, i])
            row.append(np.mean((ref - y) ** 2))
        out.append(row)
    return np.array(out)


# ---------- E6 ----------
def e6(rng, m=200000):
    kappa, theta, nu, x0 = 1.0, 0.2, 0.6, 0.05
    fine = 2 ** 7
    dw = rng.standard_normal((m, fine)) * np.sqrt(1.0 / fine)
    exact_mean = theta + (x0 - theta) * np.exp(-kappa)
    rows = []
    for k in range(3, 8):
        n = 2 ** k
        h = 1.0 / n
        d = coarsen(dw, fine // n)
        y = np.full(m, x0)
        neg = np.zeros(m, dtype=bool)
        tr = np.full(m, x0)  # 完全切り落とし
        v = np.full(m, np.sqrt(x0))
        vmin = np.inf
        al, be = (4 * kappa * theta - nu ** 2) / 8, kappa / 2
        for i in range(n):
            x = d[:, i]
            yn = y + kappa * (theta - y) * h + nu * np.sqrt(np.where(neg, 0, np.maximum(y, 0))) * x
            neg |= yn < 0
            y = yn
            p = np.maximum(tr, 0)
            tr = tr + kappa * (theta - p) * h + nu * np.sqrt(p) * x
            c = v + 0.5 * nu * x
            v = (c + np.sqrt(c * c + 4 * (1 + be * h) * al * h)) / (2 * (1 + be * h))
            vmin = min(vmin, float(v.min()))
        x2 = v * v
        ft = np.maximum(tr, 0)
        rows.append(dict(h=h, neg_frac=float(neg.mean()), vmin=vmin,
                         bias_implicit=float(x2.mean() - exact_mean),
                         se_implicit=float(x2.std(ddof=1) / np.sqrt(m)),
                         bias_trunc=float(ft.mean() - exact_mean),
                         se_trunc=float(ft.std(ddof=1) / np.sqrt(m))))
    return rows, float(exact_mean)


def run_blocks(pool, fn, exp_id, total, block):
    nblk = total // block
    return list(pool.map(fn, [(g, block) for g in rngs(exp_id, nblk)]))


def main():
    res = {"seed": SEED, "numpy": np.__version__, "python": sys.version.split()[0]}
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    with ProcessPoolExecutor(max_workers=4) as pool:
        # E1: 10組 × 20000
        a = np.array(run_blocks(pool, e1_block, 0, 200000, 20000))
        hs = [2.0 ** -k for k in E1_L]
        for j, (nm, target) in enumerate((("euler", 0.5), ("milstein", 1.0))):
            s, se, tot = slope_stats(hs, a[:, :, j])
            res["E1_" + nm] = dict(slope=s, se=se, rmse=tot)
            check(f"E1 {nm} slope {s:.3f}", abs(s - target) <= 0.1)

        # E2
        out = run_blocks(pool, e2_block, 1, 200000, 10000)
        tot = sum(o[0] for o in out)
        m = sum(o[1] for o in out)
        hf = 2.0 ** -E2_F
        rows = []
        for i, k in enumerate(E2_L):
            h = 2.0 ** -k
            row = dict(h=h)
            for nm, col, th in (("trap", 0, (h - hf) / 4), ("euler", 2, h / 2 - hf / 4)):
                mean = tot[i, col] / m
                se = float(np.sqrt((tot[i, col + 1] / m - mean ** 2) / m))
                row[nm] = dict(mean=float(mean), se=se, theory=th, z=float((mean - th) / se))
                check(f"E2 {nm} h={h} z={(mean-th)/se:.2f}", abs(mean - th) <= 3.5 * se and se <= 0.05 * th)
            rows.append(row)
        res["E2"] = rows

        # E3
        out = run_blocks(pool, e3_block, 2, 10 ** 6, 100000)
        rows = {}
        for h in (0.1, 0.25):
            s1 = sum(o[0][str(h)][0] for o in out)
            s2 = sum(o[0][str(h)][1] for o in out)
            m = sum(o[1] for o in out)
            mean = s1 / m
            se = float(np.sqrt((s2 / m - mean ** 2) / m))
            th = ((1 - 3 * h) ** 2 + 4 * h) ** 4
            rows[str(h)] = dict(mean=float(mean), se=se, theory=th, z=float((mean - th) / se))
            check(f"E3 h={h} z={(mean-th)/se:.2f} rel_se={se/th:.4f}", abs(mean - th) <= 3.3 * se and se <= 0.02 * th)
        res["E3"] = rows
        res["E3_long"] = e3_long(rngs(3, 1)[0])

        # E4
        out = run_blocks(pool, e4_block, 4, 10 ** 6, 100000)
        s1 = sum(o[0] for o in out)
        s2 = sum(o[1] for o in out)
        m = sum(o[2] for o in out)
        mean = s1 / m
        se = float(np.sqrt((s2 / m - mean ** 2) / m))
        th = (1 + 1 / 32) ** 16
        res["E4"] = dict(mean=float(mean), se=se, theory=th, z=float((mean - th) / se))
        check(f"E4 z={(mean-th)/se:.2f}", abs(mean - th) <= 3.5 * se and se <= 0.01 * th)

        # E5
        rows, refm2, refse = e5a(rngs(5, 1)[0])
        res["E5a"] = dict(rows=rows, ref_m2=refm2, ref_se=refse)
        check("E5a euler h=1/2 frac>=0.99", rows[0]["euler"]["frac"] >= 0.99)
        check("E5a euler h<=1/8 frac=0", all(r["euler"]["frac"] == 0 for r in rows if r["h"] <= 0.125))
        check("E5a tamed/implicit no divergence",
              all(r[k]["frac"] == 0 for r in rows for k in KINDS[1:]))
        a = np.array(run_blocks(pool, e5b_block, 6, 20000, 2000))
        hs = [2.0 ** -k for k in E5_L]
        for j, (nm, target, tol) in enumerate((("tamed_sqrt", 0.5, 0.15), ("tamed_h", 1.0, 0.2))):
            s, se, tot = slope_stats(hs, a[:, :, j])
            res["E5b_" + nm] = dict(slope=s, se=se, rmse=tot)
            check(f"E5b {nm} slope {s:.3f}", abs(s - target) <= tol)

    rows, em = e6(rngs(7, 1)[0])
    res["E6"] = dict(rows=rows, exact_mean=em)
    check("E6 euler negative fraction >0", all(r["neg_frac"] > 0 for r in rows))
    check("E6 implicit V>0", all(r["vmin"] > 0 for r in rows))

    res["checks"] = checks
    (HERE / "sim_ch10_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    make_figure(res)
    for n, ok in checks:
        print("OK " if ok else "NG ", n)
    print(f"{sum(ok for _, ok in checks)}/{len(checks)} passed")


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Yu Gothic", "font.size": 8.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
    hs = np.array([2.0 ** -k for k in E1_L])
    ax[0].loglog(hs, res["E1_euler"]["rmse"], "o-", label="オイラー・丸山法 (E1)")
    ax[0].loglog(hs, res["E1_milstein"]["rmse"], "s-", label="ミルシュタイン法 (E1)")
    h2 = np.array([2.0 ** -k for k in E2_L])
    ax[0].loglog(h2, [np.sqrt(r["trap"]["theory"] + 2.0 ** -E2_F / 4) for r in res["E2"]], "k--", label="面積を省く下限 √(h/4)")
    ax[0].loglog(h2, [np.sqrt(r["trap"]["mean"] + 2.0 ** -E2_F / 4) for r in res["E2"]], "^", color="k", label="同じ量の推定 (E2)")
    ax[0].set_xlabel("刻み幅 h")
    ax[0].set_ylabel("2乗平均平方根の誤差")
    ax[0].legend(fontsize=7)
    for h, mk, col in ((0.1, "o", "C0"), (0.25, "s", "C3")):
        rows = res["E3_long"][str(h)]
        t = [r["t"] for r in rows]
        ax[1].semilogy(t, [r["theory"] for r in rows], "-", color=col, label=f"理論値 h={h}")
        ax[1].semilogy(t, [r["mean"] for r in rows], mk, color=col, label=f"標本平均 h={h}")
    ax[1].set_xlabel("時刻 t")
    ax[1].set_ylabel("Y の2次モーメント")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE.parent / "figs" / "ch10_sim.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
