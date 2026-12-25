"""第3章の数値実験：伊藤の公式の両辺を同じ道で離散化した差、E[W_1^4]、E[log S_1/S_0]。

事前に固定した設定（結果を見る前に書いた。変えない）
  目的: T=1、刻み h=2^-4..2^-10（2^-10 の道を間引く）で
        D_h = f(W_1)-f(0) - sum f'(W_left) dW - 1/2 sum f''(W_left) h を f=x^2, sin について計算する。
        理論: E[D_h^2]/h -> c = 1/2 int_0^1 E[f''(W_s)^2] ds。x^2 では E[D_h^2]=2h が厳密（c=2）、
        sin では c=(1+exp(-2))/8。加えて E[W_1^4]=3、オイラー型の逐次計算
        S_i=S_{i-1}(1+mu h+sigma dW)（mu=0.1, sigma=0.4, h=2^-10）の E[log S_1/S_0]=mu-sigma^2/2=0.02。
  シード: 20261227（SeedSequence.spawn で 40 ブロック）。道の数 M=200000。
  比較（k=4 個）: h=2^-10 の E[D_h^2]/h（x^2, sin）、E[W_1^4]、E[log S]。
  合否: (1) log E[D_h^2] の log h への回帰の傾きが 1±0.1（x^2, sin）。
        (2) |推定-理論| <= z*SE + bias、SE <= 0.02*|理論|。z は両側 0.005/k。
            bias は D_h の比較で 0.01*c（刻みの偏り O(h) の余裕）、E[W^4] と E[log S] で 0。
            ただし E[log S] は理論値 0.02 に対して SE<=0.02*理論が 20 万本では達成できないので、
            この比較の分解能の条件は SE <= 0.02*(mu-0 と理論の差 0.08) とする（2次の項を忘れた答えと区別できる精度）。
        (3) 対照: E[log S] の推定値は mu=0.1 から z*SE より大きく離れる（棄却される）。
        (4) 1+mu h+sigma dW <= 0 の道があれば失敗。
  失敗条件: どれか1つでも外れたら非0で終了する。シードを変えてやり直さない。
  仮定を外す実験（合否に含めない記録）: f=|x|（f'=sgn、f''=0）の E[D_h^2]。
"""
import json
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.stats import norm

SEED = 20261227
M, B = 200_000, 40
KMIN, KMAX = 4, 10
MU, SIG = 0.1, 0.4


def mom(a):
    return np.array([a.size, a.sum(), (a * a).sum()])


def block(ss):
    rng = np.random.default_rng(ss)
    m, n = M // B, 2**KMAX
    d = rng.standard_normal((m, n)) * math.sqrt(1.0 / n)
    w = np.concatenate([np.zeros((m, 1)), np.cumsum(d, axis=1)], axis=1)
    out = {}
    for k in range(KMIN, KMAX + 1):
        step = 2 ** (KMAX - k)
        wc = w[:, ::step]
        left, dw, h = wc[:, :-1], np.diff(wc, axis=1), 2.0**-k
        end = wc[:, -1]
        dsq = end**2 - np.sum(2 * left * dw, axis=1) - np.sum(np.full_like(left, 2.0), axis=1) * h / 2
        dsin = np.sin(end) - np.sum(np.cos(left) * dw, axis=1) + 0.5 * np.sum(np.sin(left), axis=1) * h
        dabs = np.abs(end) - np.sum(np.sign(left) * dw, axis=1)
        out[("x2", k)] = mom(dsq**2)
        out[("sin", k)] = mom(dsin**2)
        out[("abs", k)] = mom(dabs**2)
    out["w4"] = mom(w[:, -1] ** 4)
    fac = 1 + MU / n + SIG * d
    out["bad"] = int(np.sum(fac <= 0))
    out["logs"] = mom(np.sum(np.log(np.abs(fac)), axis=1))
    return out


def stat(mo):
    n, s1, s2 = mo
    mean = s1 / n
    return mean, math.sqrt(max(s2 / n - mean * mean, 0.0) / (n - 1))


def main():
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "seed", SEED)
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(block, np.random.SeedSequence(SEED).spawn(B)))
    tot = lambda key: sum(r[key] for r in res)
    hs = np.array([2.0**-k for k in range(KMIN, KMAX + 1)])
    table = {f: [stat(tot((f, k))) for k in range(KMIN, KMAX + 1)] for f in ("x2", "sin", "abs")}
    ok = True
    slopes = {}
    for f in ("x2", "sin", "abs"):
        ms = np.array([t[0] for t in table[f]])
        slopes[f] = float(np.polyfit(np.log(hs), np.log(ms), 1)[0])
        print(f, "E[D^2]:", " ".join(f"{v:.3e}" for v in ms), "slope", round(slopes[f], 4))
    for f in ("x2", "sin"):
        ok &= abs(slopes[f] - 1) <= 0.1
    h = hs[-1]
    k = 4
    z = norm.ppf(1 - 0.005 / k / 2)
    csin = (1 + math.exp(-2)) / 8
    th_log = MU - SIG**2 / 2
    rows = [
        ("x2 E[D^2]/h", table["x2"][-1][0] / h, table["x2"][-1][1] / h, 2.0, 0.01 * 2.0, 0.02 * 2.0),
        ("sin E[D^2]/h", table["sin"][-1][0] / h, table["sin"][-1][1] / h, csin, 0.01 * csin, 0.02 * csin),
        ("E[W_1^4]", *stat(tot("w4")), 3.0, 0.0, 0.06),
        ("E[log S]", *stat(tot("logs")), th_log, 0.0, 0.02 * 0.08),
    ]
    assert len(rows) == k
    for lab, m, se, th, bias, semax in rows:
        good = abs(m - th) <= z * se + bias and se <= semax
        ok &= good
        print(f"{lab:14s} est {m:.6f} se {se:.6f} theory {th:.6f} dev {(m - th) / se:+.2f}SE {'ok' if good else 'NG'}")
    m, se = rows[3][1], rows[3][2]
    rejected = abs(m - MU) > z * se
    ok &= rejected
    bad = sum(r["bad"] for r in res)
    ok &= bad == 0
    print("control mu rejected:", rejected, f"({(MU - m) / se:.1f}SE)", " nonpositive factors:", bad)
    absv = table["abs"][-1]
    print(f"abs E[D^2] at h=2^-10: {absv[0]:.4f} se {absv[1]:.4f}")
    result = {"slopes": slopes, "rows": [(r[0], float(r[1]), float(r[2]), float(r[3])) for r in rows],
              "abs_last": [float(absv[0]), float(absv[1])], "z": float(z), "pass": bool(ok)}
    (pathlib.Path(__file__).with_name("sim_ch03_result.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(hs, table, csin)
    print("z =", round(z, 3), "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


def figure(hs, table, csin):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "Yu Gothic"})
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for f, marker, color, label in (("x2", "o", "#1F4E79", "f = x²"), ("sin", "s", "#2E6B30", "f = sin x"),
                                    ("abs", "x", "#A12A2A", "f = |x|")):
        ax.plot(hs, [t[0] for t in table[f]], marker, color=color, label=label)
    ax.plot(hs, 2 * hs, color="#1F4E79", lw=1)
    ax.plot(hs, csin * hs, color="#2E6B30", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("刻み h")
    ax.set_ylabel(r"差の 2 乗平均 $E[D_h^2]$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch03_sim.pdf")


if __name__ == "__main__":
    main()
