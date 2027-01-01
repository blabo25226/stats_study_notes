"""第3章の数値実験と、ハザードの図。

実験1：リセットつきブラウン運動（D=1, x_r=1）の到達時刻。
  理論値 E tau_r = (exp(sqrt r)-1)/r（本文の式）。
  1回の試みは E ~ Exp(r) と tau = 1/(2 Z^2)（Z は標準正規）を作り、
  tau < E なら成功、そうでなければ E を足してやり直す。刻みの誤差はない。
  r = 0.25, 1, r*（= 2.5396）, 6, 15。1系列・1つの r につき 200000 本。
実験2：粘着の点質量。[0,1] の格子の歩き（内部は±h、1 では 1-h へ、0 では確率 mu*h で h へ）。
  1歩の時間 h^2。mu=1、h = 0.1, 0.05, 0.025。x=1/2 から出て時刻 T=4 まで。
  独立な 200000 本を、地点ごとの本数の二項分割で動かす（同じ分布になる）。
  比較する理論値は有限の h の定常値 1/(1+2mu-mu*h)。
乱数：SeedSequence(20270103) から分けた3系列。
合格の基準（実行前に固定）：
  各比較で |推定-理論| <= 3.5 SE かつ SE <= 0.02*理論値。
  負の対照「平均は r について単調に減る」は、各系列で
  推定(15) - 推定(r*) > 3.5 * 合成SE なら棄却。棄却されなければ不合格。
この基準は結果を見て変えない。不一致があれば非0で終了する。
"""
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20270103
RS = [0.25, 1.0, 2.5396, 6.0, 15.0]
HS = [0.1, 0.05, 0.025]
NPATH = 200_000
NCHAIN = 200_000
MU = 1.0
TEND = 4.0
Z = 3.5


def hit_times(r, rng):
    total = np.zeros(NPATH)
    alive = np.arange(NPATH)
    while alive.size:
        e = rng.exponential(1.0 / r, alive.size)
        tau = 1.0 / (2.0 * rng.standard_normal(alive.size) ** 2)
        ok = tau < e
        total[alive] += np.where(ok, tau, e)
        alive = alive[~ok]
    return total


def sticky_mass(h, rng):
    n = int(round(1 / h))
    count = np.zeros(n + 1, dtype=np.int64)
    count[n // 2] = NCHAIN
    q_leave = MU * h
    for _ in range(int(round(TEND / h**2))):
        new = np.zeros_like(count)
        inner = count[1:n]
        up = rng.binomial(inner, 0.5)
        new[2:] += up
        new[: n - 1] += inner - up
        new[n - 1] += count[n]
        leave = rng.binomial(count[0], q_leave)
        new[1] += leave
        new[0] += count[0] - leave
        count = new
    return count[0] / NCHAIN


def one_series(ss):
    rng = np.random.default_rng(ss)
    times = []
    for r in RS:
        t = hit_times(r, rng)
        times.append((t.mean(), t.std(ddof=1) / math.sqrt(NPATH)))
    mass = [sticky_mass(h, rng) for h in HS]
    return times, mass


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mpmath as mp

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False
    ts = np.concatenate([np.linspace(0.02, 1, 60), np.linspace(1.1, 10, 100)])
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    base = [math.exp(-1 / (4 * t)) / (2 * math.sqrt(math.pi * t**3)) / math.erf(1 / (2 * math.sqrt(t))) for t in ts]
    ax.plot(ts, base, color="0.35", ls="--", label="リセットなし")
    for r, col, lab in ((1.0, "C0", "r = 1"), (2.5396, "C3", "r = 2.54（平均が最小）")):
        Qt = lambda s, r=r: (lambda q0: q0 / (1 - r * q0))((1 - mp.exp(-mp.sqrt(r + s))) / (r + s))
        lam = []
        for t in ts:
            Q = mp.invertlaplace(Qt, t, method="talbot")
            dens = mp.invertlaplace(lambda s: 1 - s * Qt(s), t, method="talbot")
            lam.append(float(dens / Q))
        a = 1.0
        lo, hi = 1e-9, r
        for _ in range(100):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if r * (1 - math.exp(-a * math.sqrt(m))) - m > 0 else (lo, m)
        kappa = r - lo
        assert abs(lam[-1] - kappa) < 0.01, (lam[-1], kappa)
        ax.plot(ts, lam, color=col, label=lab)
        ax.axhline(kappa, color=col, ls=":", lw=1)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("時刻 t")
    ax.set_ylabel("ハザード")
    ax.legend(fontsize=8, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})


def main():
    here = pathlib.Path(__file__).resolve().parent
    figure(here.parent / "figs" / "ch03_hazard.pdf")
    children = np.random.SeedSequence(SEED).spawn(3)
    with ProcessPoolExecutor(3) as ex:
        results = list(ex.map(one_series, children))
    lines = [f"seed={SEED}, series=3, paths={NPATH}, chains={NCHAIN}, numpy={np.__version__}"]
    fails = 0
    for i, r in enumerate(RS):
        th = (math.exp(math.sqrt(r)) - 1) / r
        for k, (times, _) in enumerate(results):
            m, se = times[i]
            ok = abs(m - th) <= Z * se and se <= 0.02 * th
            fails += not ok
            lines.append(f"mean r={r} series={k} est={m:.5f} se={se:.5f} theory={th:.5f} z={(m - th) / se:+.2f} {'ok' if ok else 'FAIL'}")
    for k, (times, _) in enumerate(results):
        (m1, s1), (m2, s2) = times[2], times[4]
        zz = (m2 - m1) / math.hypot(s1, s2)
        rej = zz > Z
        fails += not rej
        lines.append(f"negative control series={k} (m(15)-m(r*))/se={zz:.1f} {'rejected' if rej else 'NOT REJECTED'}")
    for j, h in enumerate(HS):
        th = 1 / (1 + 2 * MU - MU * h)
        se = math.sqrt(th * (1 - th) / NCHAIN)
        for k, (_, mass) in enumerate(results):
            ok = abs(mass[j] - th) <= Z * se and se <= 0.02 * th
            fails += not ok
            lines.append(f"sticky h={h} series={k} est={mass[j]:.5f} se={se:.5f} theory={th:.5f} limit={1 / (1 + 2 * MU):.5f} z={(mass[j] - th) / se:+.2f} {'ok' if ok else 'FAIL'}")
    lines.append(f"failures={fails}")
    text = "\n".join(lines) + "\n"
    (here / "sim_ch03_out.txt").write_text(text, encoding="utf-8")
    print(text)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
