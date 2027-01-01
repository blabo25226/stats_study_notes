"""第5章の数値実験：R^2 の球対称な放物・楕円型ケラー・シーゲル模型を円板上で解く。

乱数は使わない（決定論的な計算）。合否の基準は実行の前に以下のとおり固定した。結果を見て変えない。

模型   rho_t = (1/r)(r rho_r)_r - (chi/r)(r rho c_r)_r,  c_r(r) = -m(r)/(2 pi r),
       m(r) = 円板 |x|<r の中の質量。chi = 1。円の外周 r = R で流束 0。
初期値 rho0 = M/(2 pi) exp(-r^2/2)（セルの平均値を厳密に与える）。
解法   同心円の有限体積法（面の流束を中心差分）。m は前の時刻の値を使う半陰解法。
理論値 d m2/dt = 4M(1 - chi M/(8 pi)) - 4 pi R^2 rho(R,t)（円板では外周の項が残る）。
基準条件 R = 8, セル数 N = 400, 時間刻み dt = 2e-4。
  劣臨界 M = 4 pi（臨界値 8 pi の半分）、終了時刻 T = 0.5。
  優臨界 M = 16 pi（臨界値の2倍）、終了時刻 T = 0.1（上界 T* = 0.5 の 0.2 倍）。
m2 の傾きは、[0, T] を等分した 11 時刻の m2 の最小2乗直線の傾き。

合格の基準（すべて満たせば合格。1つでも外れたら、その項目は不合格と書く）
 (i)   両条件で |傾き / (4M(1-chi M/(8 pi))) - 1| <= 0.01。
       この比較の前提として、11 時刻すべてで 4 pi R^2 rho(R) <= 0.001 |理論の傾き|。
 (ii)  両条件で |全質量 / 初期の全質量 - 1| <= 1e-10、かつ min rho >= -1e-12 max rho。
 (iii) 中心のセルの密度が、優臨界では T で初期の 1.5 倍以上、劣臨界では T で初期の 0.9 倍以下。
 (iv)  N = 800, dt = 5e-5 にしても、傾きの変化が |理論の傾き| の 0.005 以下。
 (v)   失敗する範囲（事前の予想）：R = 2.5, N = 125, M = 4 pi, T = 0.5 では外周の項が大きく、
       (i) の傾きの基準を満たさない（ずれが 1% を超える）。ただし
       |(傾き + 11 時刻の 4 pi R^2 rho(R) の台形平均) / 理論の傾き - 1| <= 0.02 にはなる。
爆発の時刻そのものは基準にしない（格子では分解できない）。

使い方: python sim_ch05.py   （不合格があれば終了コード 1）
"""
import pathlib
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import solve_banded

CHI = 1.0
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"


def run(M, T, R=8.0, N=400, dt=2e-4, samples=11, snaps=()):
    r = np.linspace(0.0, R, N + 1)          # 面の半径
    A = np.pi * (r[1:] ** 2 - r[:-1] ** 2)  # セルの面積
    rc = 0.5 * (r[1:] + r[:-1])
    w2 = 0.5 * np.pi * (r[1:] ** 4 - r[:-1] ** 4)  # セル上の |x|^2 の積分
    rho = M / A * (np.exp(-r[:-1] ** 2 / 2) - np.exp(-r[1:] ** 2 / 2))
    mass0 = np.sum(rho * A)
    d = 2 * np.pi * r[1:-1] / np.diff(rc)   # 内側の面の拡散の係数
    nsteps = int(round(T / dt))
    every = nsteps // (samples - 1)
    ts, m2s, bterm, center, out = [], [], [], [], {}
    mass_err, min_ratio = 0.0, 0.0
    ab = np.zeros((3, N))
    for n in range(nsteps + 1):
        t = n * dt
        if n % every == 0:
            ts.append(t)
            m2s.append(np.sum(rho * w2))
            # 外周の値は最後の2セルから 2 次の外挿（流束0では rho_r = chi rho c_r）
            rhoR = rho[-1] + 0.5 * (rho[-1] - rho[-2])
            bterm.append(4 * np.pi * R ** 2 * max(rhoR, 0.0))
            center.append(rho[0])
        for s in snaps:
            if abs(t - s) < dt / 2:
                out[s] = (rc.copy(), rho.copy())
        mass_err = max(mass_err, abs(np.sum(rho * A) / mass0 - 1))
        min_ratio = min(min_ratio, rho.min() / rho.max())
        if n == nsteps:
            break
        m = np.cumsum(rho * A)[:-1]         # 内側の面の内側の質量
        # 外向きの流束 F = a*rho_in + b*rho_out（面ごと）
        a = d - 0.5 * CHI * m
        b = -d - 0.5 * CHI * m
        diag = A / dt
        diag[:-1] += a                      # 内側のセルから出る
        diag[1:] -= b                       # 外側のセルへ入る
        ab[0, 1:] = b                       # 上の対角
        ab[1, :] = diag
        ab[2, :-1] = -a                     # 下の対角
        rho = solve_banded((1, 1), ab, A / dt * rho)
    ts, m2s, bterm, center = map(np.array, (ts, m2s, bterm, center))
    slope = np.polyfit(ts, m2s, 1)[0]
    theory = 4 * M * (1 - CHI * M / (8 * np.pi))
    return dict(ts=ts, m2=m2s, bterm=bterm, center=center, slope=slope, theory=theory,
                mass_err=mass_err, min_ratio=min_ratio, snaps=out)


def figures(sub, sup):
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42,
                         "font.size": 9, "axes.unicode_minus": False})
    FIGS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for a, res, title in ((ax[0], sup, "(a) M = 16π（臨界の2倍）"),
                          (ax[1], sub, "(b) M = 4π（臨界の半分）")):
        for (s, (rc, rho)), ls in zip(sorted(res["snaps"].items()), ["-", "--", "-."]):
            a.plot(rc, rho, ls, label=f"t = {s:g}", lw=1.3)
        a.set_xlim(0, 3)
        a.set_ylim(bottom=0)
        a.set_xlabel("中心からの距離 r")
        a.set_title(title, fontsize=9)
        a.legend(frameon=False, loc="upper right")
    ax[0].set_ylabel("細胞の密度 ρ")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_profiles.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for a, res, title in ((ax[0], sup, "(a) M = 16π"), (ax[1], sub, "(b) M = 4π")):
        t = res["ts"]
        a.plot(t, res["m2"][0] + res["theory"] * t, "-", color="0.6", lw=2.5, label="恒等式の直線")
        a.plot(t, res["m2"], "o", color="C0", ms=4, label="数値解")
        a.set_xlabel("時刻 t")
        a.set_title(title, fontsize=9)
        a.legend(frameon=False, loc="best")
    ax[0].set_ylabel("2次モーメント $m_2$")
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_m2.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    k = np.linspace(0, 2.6, 400)
    for rb, ls in ((0.5, ":"), (2.0, "--"), (5.0, "-")):
        ax.plot(k, k ** 2 * (rb / (1 + k ** 2) - 1), ls, label=rf"$\chi\bar\rho$ = {rb:g}")
    kn = np.arange(1, 5) * np.pi / 5          # L = 5 の区間に入る波数
    ax.plot(kn, kn ** 2 * (5 / (1 + kn ** 2) - 1), "ko", ms=4, label=r"区間 $L=5$ の波数（$\chi\bar\rho=5$）")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlim(0, 2.6)
    ax.set_ylim(-3, 2.4)
    ax.set_xlabel("波数 k")
    ax.set_ylabel("成長率 λ(k)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ch05_lambda.pdf")
    plt.close(fig)


def main():
    print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__,
          "matplotlib", matplotlib.__version__)
    sub = run(4 * np.pi, 0.5, snaps=(0.0, 0.2, 0.5))
    sup = run(16 * np.pi, 0.1, snaps=(0.0, 0.05, 0.1))
    ok = {}
    for name, res, M in (("sub", sub, 4 * np.pi), ("sup", sup, 16 * np.pi)):
        fine = run(M, res["ts"][-1], N=800, dt=5e-5)
        rel = res["slope"] / res["theory"] - 1
        bt = res["bterm"].max() / abs(res["theory"])
        change = abs(fine["slope"] - res["slope"]) / abs(res["theory"])
        ratio = res["center"][-1] / res["center"][0]
        print(f"{name}: theory={res['theory']:.6f} slope={res['slope']:.6f} rel={rel:.3e} "
              f"fine={fine['slope']:.6f} change={change:.3e} boundary={bt:.3e}")
        print(f"{name}: mass_err={res['mass_err']:.2e} min_ratio={res['min_ratio']:.2e} "
              f"center0={res['center'][0]:.4f} centerT={res['center'][-1]:.4f} ratio={ratio:.4f} "
              f"fine_centerT={fine['center'][-1]:.4f} m2_0={res['m2'][0]:.5f} m2_T={res['m2'][-1]:.5f}")
        ok[name + " (i)"] = abs(rel) <= 0.01 and bt <= 0.001
        ok[name + " (ii)"] = res["mass_err"] <= 1e-10 and res["min_ratio"] >= -1e-12
        ok[name + " (iii)"] = ratio >= 1.5 if name == "sup" else ratio <= 0.9
        ok[name + " (iv)"] = change <= 0.005
    bad = run(4 * np.pi, 0.5, R=2.5, N=125)
    rel = bad["slope"] / bad["theory"] - 1
    mean_b = np.trapezoid(bad["bterm"], bad["ts"]) if hasattr(np, "trapezoid") else np.trapz(bad["bterm"], bad["ts"])
    mean_b /= bad["ts"][-1]
    rel_b = (bad["slope"] + mean_b) / bad["theory"] - 1
    print(f"small disk: slope={bad['slope']:.6f} rel={rel:.3e} mean_boundary={mean_b:.4f} rel_with_boundary={rel_b:.3e}")
    ok["(v)"] = abs(rel) > 0.01 and abs(rel_b) <= 0.02
    figures(sub, sup)
    for k, v in ok.items():
        print(k, "PASS" if v else "FAIL")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
