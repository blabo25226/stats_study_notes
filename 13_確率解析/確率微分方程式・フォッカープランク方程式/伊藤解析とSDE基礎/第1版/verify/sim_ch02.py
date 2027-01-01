"""第2章の数値実験：単純過程の等長性と、E[1/|e1+W_t|] の減少。

事前に固定した設定（結果を見る前に書いた。変えない）
  目的: (1) 単純過程 H=f(W_{t_{i-1}}) の等長性（刻み 1/128、f=x, x^2, cos x）。離散の和で
        E[I^2]=E[sum f^2 dt] が正確に成り立つので、離散化の偏りはない。理論値は
        f=x: sum t_{i-1} dt、f=x^2: sum 3 t_{i-1}^2 dt、f=cos: sum (1+exp(-2 t_{i-1}))/2 dt。
        対照として右端の値 f(x)=x（適合していない）。E[I^2]=1.5(1+1/n)、E[sum W_{t_i}^2 dt]=0.5(1+1/n)。
        (2) E[1/|e1+W_t|]=erf(1/sqrt(2t))。W_t~N(0,t I_3) を直接作るので離散化の偏りはない。
  シード: 20261226（SeedSequence.spawn）。(1) 道 400000 本（40 ブロック）。(2) 各時刻 1000000 点（20 ブロック）。
  比較（k=17 個）: (1) f ごとに左辺、右辺、対ごとの差（理論 0）の 9 個、対照の 2 個。(2) t=0.25,0.5,1,2,4,8 の 6 個。
  合否: |推定-理論| <= z*SE（z は両側 0.005/k）かつ SE <= 0.02*|理論|（差の比較は SE <= 0.02*対応する理論値）。
  失敗条件: どれか1つでも外れたら非0で終了する。シードを変えてやり直さない。
  仮定を外す実験は対照（右端の値）。適合性がないと E[I^2] は右辺の約 3 倍になる。
"""
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.special import erf
from scipy.stats import norm

SEED = 20261226
N, M1, B1 = 128, 400_000, 40
M2, B2 = 1_000_000, 20
TS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
FS = {"x": lambda x: x, "x^2": lambda x: x * x, "cos": np.cos}


def moments(a):
    return np.array([a.size, a.sum(), (a * a).sum()])


def block_iso(ss):
    rng = np.random.default_rng(ss)
    m, dt = M1 // B1, 1.0 / N
    d = rng.standard_normal((m, N)) * math.sqrt(dt)
    w = np.cumsum(d, axis=1)
    left = np.concatenate([np.zeros((m, 1)), w[:, :-1]], axis=1)
    out = {}
    for name, f in FS.items():
        h = f(left)
        lhs = np.sum(h * d, axis=1) ** 2
        rhs = np.sum(h * h, axis=1) * dt
        out[name] = (moments(lhs), moments(rhs), moments(lhs - rhs))
    out["right"] = (moments(np.sum(w * d, axis=1) ** 2), moments(np.sum(w * w, axis=1) * dt))
    return out


def block_bessel(ss):
    rng = np.random.default_rng(ss)
    m = M2 // B2
    res = []
    for t in TS:
        z = rng.standard_normal((m, 3)) * math.sqrt(t)
        z[:, 0] += 1.0
        res.append(moments(1.0 / np.sqrt(np.sum(z * z, axis=1))))
    return res


def stat(mo):
    n, s1, s2 = mo
    mean = s1 / n
    return mean, math.sqrt(max(s2 / n - mean * mean, 0.0) / (n - 1))


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "seed", SEED)
    ss1, ss2 = np.random.SeedSequence(SEED).spawn(2)
    with ProcessPoolExecutor() as ex:
        iso = list(ex.map(block_iso, ss1.spawn(B1)))
        bes = list(ex.map(block_bessel, ss2.spawn(B2)))
    left_t = np.arange(N) / N
    theory = {"x": np.sum(left_t) / N, "x^2": 3 * np.sum(left_t**2) / N,
              "cos": np.sum((1 + np.exp(-2 * left_t)) / 2) / N}
    rows = []  # (label, mean, se, theory, scale)
    for name in FS:
        sums = [sum(b[name][j] for b in iso) for j in range(3)]
        for j, lab in enumerate(["lhs", "rhs", "diff"]):
            m, se = stat(sums[j])
            th = theory[name] if j < 2 else 0.0
            rows.append((f"iso {name} {lab}", m, se, th, theory[name]))
    ctl = [1.5 * (1 + 1 / N), 0.5 * (1 + 1 / N)]
    for j, lab in enumerate(["lhs", "rhs"]):
        m, se = stat(sum(b["right"][j] for b in iso))
        rows.append((f"right endpoint {lab}", m, se, ctl[j], ctl[j]))
    for i, t in enumerate(TS):
        m, se = stat(sum(b[i] for b in bes))
        th = float(erf(1 / math.sqrt(2 * t)))
        rows.append((f"inverse distance t={t}", m, se, th, th))
    k = len(rows)
    assert k == 17
    z = norm.ppf(1 - 0.005 / k / 2)
    ok = True
    for lab, m, se, th, scale in rows:
        good = abs(m - th) <= z * se and se <= 0.02 * abs(scale)
        ok &= good
        print(f"{lab:28s} est {m:.5f} se {se:.5f} theory {th:.5f} dev {(m - th) / se:+.2f}SE "
              f"95%CI [{m - 1.96 * se:.4f},{m + 1.96 * se:.4f}] {'ok' if good else 'NG'}")
    figure(rows, theory, ctl)
    print("z =", round(z, 3), "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


def figure(rows, theory, ctl):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "Yu Gothic"})
    d = {r[0]: r for r in rows}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    names = list(FS)
    for i, n in enumerate(names):
        r = d[f"iso {n} lhs"]
        a.errorbar(i, r[1], yerr=1.96 * r[2], fmt="o", color="#1F4E79", capsize=3)
        a.hlines(theory[n], i - 0.3, i + 0.3, color="black", lw=1)
    r = d["right endpoint lhs"]
    a.plot(3, r[1], "x", color="#A12A2A", ms=8)
    a.hlines(ctl[1], 2.7, 3.3, color="black", lw=1)
    a.set_xticks(range(4), ["f(x)=x", "x²", "cos x", "右端（対照）"])
    a.set_ylabel("E[I²]")
    a.set_ylim(0, 1.8)
    tt = np.linspace(0.2, 8.2, 200)
    b.plot(tt, erf(1 / np.sqrt(2 * tt)), color="black", lw=1, label="erf(1/√(2t))")
    for t in TS:
        r = d[f"inverse distance t={t}"]
        b.errorbar(t, r[1], yerr=1.96 * r[2], fmt="o", color="#1F4E79", capsize=3)
    b.set_xlabel("時刻 t")
    b.set_ylabel("E[1/|e₁+W_t|] の推定値")
    b.legend(frameon=False)
    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch02_sim.pdf"
    fig.savefig(out)


if __name__ == "__main__":
    main()
