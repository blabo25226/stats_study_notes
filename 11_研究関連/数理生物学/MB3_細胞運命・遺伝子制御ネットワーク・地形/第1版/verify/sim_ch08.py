"""MB3 第8章の数値実験：同じ定常分布をもつ流れの違う2つの系。

系: dX = (-I + omega*G) X dt + sqrt(2) dW,  G = [[0,-1],[1,0]],  omega = +1 と -1。
定常分布はどちらも N(0, I)（定理: 同じ定常分布をもつ系の族）。X_0 = 0 から時刻 T=5 まで
オイラー・丸山法で進め、時刻 T の点を1回の測定、時刻 T と T+Delta (Delta=0.5) の組を
同じ細胞の2回の測定とする。刻み h = 0.01 と 0.005。細胞数 n = 50, 200, 800。反復 R = 400。
種は 3 個 (SeedSequence から系・刻みごとに独立な流れを作る)。

実行前に固定した判定（有意水準 0.01）:
 (A) 1回の測定の検定（角度4区分 x 半径2区分（境界 r^2 = 2 log 2）の 2x8 表の chi^2 検定、
     自由度 7、臨界値 18.475）の棄却の割合 <= 0.01 + 3*sqrt(0.01*0.99/400) = 0.02492。
 (B) 2回の測定の検定（D = X1(t)X2(t+Delta) - X2(t)X1(t+Delta) の平均の差の z 検定、
     臨界値 2.5758）の棄却の割合 >= 0.9。
 (C) 対照: 雑音の分散を 1.5 倍にした系 (omega=+1) を、n=800 の1回の測定の検定が 0.9 以上の割合で棄却。
 (D) D の平均（n=800 の全反復をまとめたもの）が、刻み h のオイラー法の厳密値
     E D = 2 v_h r^m sin(m phi)（r e^{i phi} = 1-h+i omega h, m = Delta/h, v_h = 2h/(1-r^2)）
     から 3.5 標準誤差以内、かつ 標準誤差 <= 0.02 |E D|。
 (E) (A)-(D) が h = 0.01 と 0.005 の両方で成り立つ。
失敗条件: どれか1つでも満たされなければ非0で終了し、そのまま記録する（種を変えて通さない）。

用法: python sim_ch08.py   （結果の表を標準出力に、図を ../figs/ch08_sim.pdf に書く）
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = [20261226, 8080, 314159]
HS = [0.01, 0.005]
NS = [50, 200, 800]
R = 400
T, DELTA = 5.0, 0.5
CHI_CRIT, Z_CRIT = 18.475, 2.5758
A_LIMIT = 0.01 + 3 * math.sqrt(0.01 * 0.99 / R)


def simulate(omega, h, noise_var, total, rng):
    """X_T と X_{T+Delta} を返す（float32 の (total,2)）。noise_var は雑音の分散の倍率。"""
    x = np.zeros((2, total), dtype=np.float32)
    nT, nD = round(T / h), round(DELTA / h)
    sd = np.float32(math.sqrt(2 * h * noise_var))
    hh = np.float32(h)
    om = np.float32(omega)
    xT = None
    z = np.empty((2, total), dtype=np.float32)
    for k in range(nT + nD):
        rng.standard_normal(out=z, dtype=np.float32)
        d0 = -x[0] - om * x[1]
        d1 = om * x[0] - x[1]
        x[0] += hh * d0 + sd * z[0]
        x[1] += hh * d1 + sd * z[1]
        if k == nT - 1:
            xT = x.copy()
    return xT.T, x.T.copy()


def counts(x):
    """(R, n, 2) -> (R, 8) の度数。"""
    ang = ((x[..., 1] > 0).astype(np.int8) * 2 + (x[..., 0] > 0))
    rad = (x[..., 0] ** 2 + x[..., 1] ** 2) > 2 * math.log(2)
    cat = ang + 4 * rad
    return np.stack([(cat == c).sum(axis=1) for c in range(8)], axis=1).astype(float)


def chi2_reject(a, b):
    ca, cb = counts(a), counts(b)
    tot = ca + cb
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = np.where(tot > 0, (ca - cb) ** 2 / np.where(tot > 0, tot, 1), 0).sum(axis=1)
    return float(np.mean(stat > CHI_CRIT))  # 2標本の大きさが等しいときの chi^2 統計量


def dstat(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def run(args):
    seed, h = args
    ss = np.random.SeedSequence([seed, round(1 / h)]).spawn(3)
    total = R * max(NS)
    data = {}
    for key, (om, nv), s in zip(["plus", "minus", "ctrl"], [(1, 1.0), (-1, 1.0), (1, 1.5)], ss):
        xT, xD = simulate(om, h, nv, total, np.random.default_rng(s))
        data[key] = (xT.reshape(R, max(NS), 2), xD.reshape(R, max(NS), 2))
    out = {"seed": seed, "h": h, "A": {}, "B": {}}
    for n in NS:
        a, b = data["plus"], data["minus"]
        out["A"][n] = chi2_reject(a[0][:, :n], b[0][:, :n])
        da = dstat(a[0][:, :n], a[1][:, :n]).astype(float)
        db = dstat(b[0][:, :n], b[1][:, :n]).astype(float)
        z = (da.mean(1) - db.mean(1)) / np.sqrt(da.var(1, ddof=1) / n + db.var(1, ddof=1) / n)
        out["B"][n] = float(np.mean(np.abs(z) > Z_CRIT))
    out["C"] = chi2_reject(data["plus"][0], data["ctrl"][0])
    D = []
    for key, om in (("plus", 1), ("minus", -1)):
        d = dstat(*data[key]).astype(float).ravel()
        r = math.hypot(1 - h, om * h)
        phi = math.atan2(om * h, 1 - h)
        m = round(DELTA / h)
        v = 2 * h / (1 - r * r)
        theory = 2 * v * r ** m * math.sin(m * phi)
        se = d.std(ddof=1) / math.sqrt(d.size)
        D.append((om, float(d.mean()), theory, float(se)))
    out["D"] = D
    if seed == SEEDS[0] and h == HS[0]:
        out["fig"] = tuple((data[k][0][0].copy(), data[k][1][0].copy()) for k in ("plus", "minus"))
    return out


def make_figure(fig_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Yu Gothic", "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.4))
    for j, (x, y) in enumerate(fig_data):
        lab = r"$\omega=+1$" if j == 0 else r"$\omega=-1$"
        ax = axes[j]
        ax.scatter(x[:, 0], x[:, 1], s=4, color="black")
        ax.set_title(f"1回の測定 {lab}", fontsize=11)
        ax = axes[2 + j]
        edges = np.linspace(-2.5, 2.5, 6)
        for a in range(5):
            for b in range(5):
                m = ((x[:, 0] >= edges[a]) & (x[:, 0] < edges[a + 1])
                     & (x[:, 1] >= edges[b]) & (x[:, 1] < edges[b + 1]))
                if m.sum() >= 5:
                    c = x[m].mean(0)
                    v = (y[m] - x[m]).mean(0)
                    ax.annotate("", xy=c + v, xytext=c,
                                arrowprops=dict(arrowstyle="->", color="#A12A2A", lw=1.2))
        ax.set_title(f"平均の移動 {lab}", fontsize=11)
    for ax in axes:
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$", fontsize=11)
        ax.set_ylabel(r"$x_2$", fontsize=11)
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    path = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch08_sim.pdf"
    fig.savefig(path)
    print("figure:", path.name)


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__)
    jobs = [(s, h) for s in SEEDS for h in HS]
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(run, jobs))
    ok = True
    for r in results:
        print(f"seed={r['seed']} h={r['h']}")
        for n in NS:
            a, b = r["A"][n], r["B"][n]
            mc_a = math.sqrt(a * (1 - a) / R)
            mc_b = math.sqrt(b * (1 - b) / R)
            print(f"  n={n}: snapshot reject {a:.4f} (mc se {mc_a:.4f}) "
                  f"paired reject {b:.4f} (mc se {mc_b:.4f})")
            ok &= a <= A_LIMIT and b >= 0.9
        print(f"  control reject (n=800) {r['C']:.4f}")
        ok &= r["C"] >= 0.9
        for om, mean, th, se in r["D"]:
            zz = (mean - th) / se
            print(f"  omega={om:+d} mean D={mean:.5f} theory(EM)={th:.5f} se={se:.5f} z={zz:.2f} "
                  f"continuous={2 * math.exp(-DELTA) * math.sin(om * DELTA):.5f}")
            ok &= abs(zz) <= 3.5 and se <= 0.02 * abs(th)
        if "fig" in r:
            make_figure(r["fig"])
    print("A limit", round(A_LIMIT, 5), "ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
