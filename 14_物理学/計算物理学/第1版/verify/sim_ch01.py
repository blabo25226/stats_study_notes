"""第1章の数値実験（乱数は使わない。決定論的な計算）。

合格の基準と失敗の条件（実行の前に書き、結果を見た後で変えない）
----------------------------------------------------------------------
実験A: f=sin, x=1 の前進差分と中心差分。h = 10^{-j/20}（j=20..340）。
  厳密値 cos(1) との差を E(h) とする。丸めの単位 u = 2^{-53}。
  A1 見積もりの刻み h*（前進: 2*sqrt(u/M2), M2=sin 1。中心: (3u/M3)^{1/3}, M3=cos 1）と、
     log10 E の移動中央値（21点 = 1桁の幅、h>=1e-15 の範囲）が最小になる h との比が 10 倍以内。
  A2 打ち切り誤差の側の傾き（log E 対 log h の最小二乗）:
     前進は h∈[1e-5,1e-2] で 1±0.05、中心は h∈[1e-3,1e-1] で 2±0.05。
  A3 丸め誤差の側の傾き: 前進は h∈[1e-14,1e-10] で -1±0.2、中心は h∈[1e-14,1e-8] で -1±0.2。
実験B: -u''=f, u(0)=u(1)=0, u=sin(pi x) の中心差分。N=16,32,64,128,256。
  B1 節点の最大誤差の実測次数が、隣り合うすべての組で 2±0.1。
  B2 リチャードソン外挿 (4U_{h/2}-U_h)/3（粗い節点で比べる）の実測次数が、すべての組で 4±0.2。
  B3（負の対照）対角の係数 2 を 2.01 に変えると、最も細かい組の実測次数が 1 未満。
失敗の条件: 上のどれか1つでも満たさないとき、非0で終わる。
"""
import math
import pathlib
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
U = 2.0 ** -53
results = []


def judge(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")


def slope(h, e, lo, hi):
    m = (h >= lo * 0.999) & (h <= hi * 1.001) & (e > 0)
    return np.polyfit(np.log(h[m]), np.log(e[m]), 1)[0]


def experiment_a():
    h = 10.0 ** (-np.arange(20, 341) / 20)
    exact = math.cos(1.0)
    fwd = np.abs((np.sin(1.0 + h) - np.sin(1.0)) / h - exact)
    cen = np.abs((np.sin(1.0 + h) - np.sin(1.0 - h)) / (2 * h) - exact)
    hstar = {"forward": 2 * math.sqrt(U / math.sin(1.0)),
             "central": (3 * U / math.cos(1.0)) ** (1 / 3)}
    for name, e in (("forward", fwd), ("central", cen)):
        keep = h >= 1e-15 * 0.999
        hk, le = h[keep], np.log10(np.maximum(e[keep], 1e-300))
        med = np.array([np.median(le[max(0, i - 10):i + 11]) for i in range(len(le))])
        hbest = hk[np.argmin(med)]
        judge(f"A1 {name}", abs(math.log10(hbest / hstar[name])) <= 1,
              f"h*={hstar[name]:.2e}, 実験={hbest:.2e}, 比={hbest / hstar[name]:.2f}")
    for name, e, lo, hi, want, tol in (
            ("A2 forward", fwd, 1e-5, 1e-2, 1, 0.05), ("A2 central", cen, 1e-3, 1e-1, 2, 0.05),
            ("A3 forward", fwd, 1e-14, 1e-10, -1, 0.2), ("A3 central", cen, 1e-14, 1e-8, -1, 0.2)):
        s = slope(h, e, lo, hi)
        judge(name, abs(s - want) <= tol, f"傾き={s:.3f}（基準 {want}±{tol}）")

    plt.rcParams.update({"font.family": "Yu Gothic", "pdf.fonttype": 42, "font.size": 9,
                         "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    pos = lambda e: np.where(e > 0, e, np.nan)
    ax.loglog(h, pos(fwd), ".", ms=2.5, color="#1F4E79", label="前進差分")
    ax.loglog(h, pos(cen), ".", ms=2.5, color="#B35C00", label="中心差分")
    hh = np.logspace(-15, -1, 200)
    ax.loglog(hh, math.sin(1) * hh / 2 + 2 * U / hh, "-", lw=0.8, color="#1F4E79",
              label="上界の式（前進）")
    ax.loglog(hh, math.cos(1) * hh ** 2 / 6 + U / hh, "--", lw=0.8, color="#B35C00",
              label="上界の式（中心）")
    ax.set_xlabel("刻み $h$")
    ax.set_ylabel("誤差の絶対値")
    ax.set_ylim(1e-13, 10)
    ax.set_xlim(2e-1, 5e-18)  # 右へ行くほど h が小さい
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(True, which="major", lw=0.3)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch01_v.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # 実測の次数の図（合否の判定には使わない）
    k = np.arange(1, 41)
    hk = 2.0 ** -k.astype(float)

    def err(hv, central):
        if central:
            d = (np.sin(1.0 + hv) - np.sin(1.0 - hv)) / (2 * hv)
        else:
            d = (np.sin(1.0 + hv) - np.sin(1.0)) / hv
        return np.abs(d - exact)

    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    for central, marker, col, lab in ((False, "o", "#1F4E79", "前進差分"),
                                      (True, "s", "#B35C00", "中心差分")):
        e1, e2 = err(hk, central), err(hk / 2, central)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.log2(e1 / e2)
        ax.semilogx(hk, p, marker, ms=3, ls="-", lw=0.6, color=col, label=lab)
    for y in (1, 2, -1):
        ax.axhline(y, color="gray", lw=0.5, ls=":")
    ax.set_xlim(1, 5e-13)
    ax.set_ylim(-3, 4)
    ax.set_xlabel("刻み $h=2^{-k}$")
    ax.set_ylabel("実測の次数 $\\hat p$")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "ch01_order.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def solve(n, diag=2.0):
    h = 1.0 / n
    x = np.arange(1, n) * h
    a = (np.diag(np.full(n - 1, diag)) - np.eye(n - 1, k=1) - np.eye(n - 1, k=-1)) / h ** 2
    return x, np.linalg.solve(a, math.pi ** 2 * np.sin(math.pi * x))


def experiment_b():
    ns = [16, 32, 64, 128, 256]
    sols = {n: solve(n) for n in ns}
    err = [np.max(np.abs(sols[n][1] - np.sin(math.pi * sols[n][0]))) for n in ns]
    p = [math.log2(err[i] / err[i + 1]) for i in range(len(ns) - 1)]
    print("B 最大誤差:", " ".join(f"{e:.3e}" for e in err))
    judge("B1", all(abs(q - 2) <= 0.1 for q in p), "次数 " + " ".join(f"{q:.4f}" for q in p))
    rich = []
    for n in ns[:-1]:
        x, uc = sols[n]
        uf = sols[2 * n][1][1::2]
        rich.append(np.max(np.abs((4 * uf - uc) / 3 - np.sin(math.pi * x))))
    p = [math.log2(rich[i] / rich[i + 1]) for i in range(len(rich) - 1)]
    print("B 外挿の誤差:", " ".join(f"{e:.3e}" for e in rich))
    judge("B2", all(abs(q - 4) <= 0.2 for q in p), "次数 " + " ".join(f"{q:.4f}" for q in p))
    bad = []
    for n in ns:
        x, uu = solve(n, diag=2.01)
        bad.append(np.max(np.abs(uu - np.sin(math.pi * x))))
    p = [math.log2(bad[i] / bad[i + 1]) for i in range(len(ns) - 1)]
    print("B 誤りを入れた誤差:", " ".join(f"{e:.3e}" for e in bad))
    judge("B3", p[-1] < 1, "次数 " + " ".join(f"{q:.3f}" for q in p))


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, numpy {np.__version__}, "
          f"matplotlib {matplotlib.__version__}, {platform.system()} {platform.machine()}")
    experiment_a()
    experiment_b()
    print(f"{sum(results)}/{len(results)} 合格")
    sys.exit(0 if all(results) else 1)
