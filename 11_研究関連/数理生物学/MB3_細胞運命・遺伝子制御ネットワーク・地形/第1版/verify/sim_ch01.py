"""第1章の数値実験：4つの記述（ブーリアン・ODE・PDMP・分子数の連鎖）の比較と誤差の次数。

以下の母数・シード・反復数・合否の基準は、実行の前に書いて固定した。

共通：相互抑制の2遺伝子。合成の速さ k=2、分解速度 delta=1、閾値 theta=1、ヒル係数 n=4。
  分子数の連鎖と PDMP では、遺伝子 i の 1→0 の率を kappa*(x_j/theta)^n、0→1 の率を kappa とする
  （x_j は相手の量。分子数の連鎖では N_j/K）。kappa を大きくすると ODE の速度に一致する。
  シードは 3 個（101, 202, 303）。SeedSequence で条件ごとに独立な流れを作る。

E1（定理：分子の偶然）1遺伝子、切り替え率は定数（1と1、kappa=1）、T=4、x0=0.5、N0=floor(K*x0)、
    K=10,40,160,640、1シードあたり 1000 本。量は E sup_{t<=T}|N_t/K - x_t|^2（x は同じ切り替えの道の PDMP）。
E2（定理：切り替えの偶然）同じ1遺伝子、kappa=4,16,64,256、1シードあたり 1000 本。量は E sup|x_t - xbar_t|^2。
E3 相互抑制、kappa=4、K=10,40,160、T=4、初期値 x=(2,0)、遺伝子は(1,0)、1シードあたり 400 本。
    量は E sup max_i |N_i/K - x_i|^2（x は同じ切り替えの道で解いた方程式の解。率が N/K によるので PDMP ではない）。
E4 相互抑制の PDMP と ODE、kappa=16,64,256、T=4、同じ初期値、1シードあたり 400 本。
    量は E sup max_i |x_i - xbar_i|^2。定理の範囲外（率が x による2遺伝子）で、数値の確認である。
E5 相互抑制、初期値は原点で遺伝子は両方オフ、T=20、K=20、kappa=4、1シードあたり 400 本。
    分子数の連鎖と PDMP について、終わりに |x1-x2|>1 の割合と、x1>x2 の割合を出す。

合否の基準：
  (1) E1, E3：3シードをまとめた平均の、log(量) の log(K) に対する最小二乗の傾きが [-1.15, -0.85]。
  (2) E2：同じく log(kappa) に対する傾きが [-1.15, -0.85]。
  (3) E4：傾きが [-1.25, -0.75]。
  (4) E1, E2：すべての水準で、量が定理の上界 C(T)/水準 を超えない。
  (5) E5：分子数の連鎖と PDMP のそれぞれで、x1>x2 の割合が 0.5 から 4 標準誤差以内（対称性）。
  各量のモンテカルロの相対標準誤差が 0.1 以下。
失敗条件の観察（合否に入れない）：E4 に kappa=1 を加え、傾きの外挿から外れることを記録する。

結果を見た後で足した比較（2026-12-31）：E4 の kappa=16 で、間引きの時計の率を2倍、RK4 の刻みを半分にして
同じ量を測り、差が合成標準誤差の4倍以内かを見る（E4r）。
"""
import json
import math
import pathlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
K0, DELTA, THETA, NHILL = 2.0, 1.0, 1.0, 4
SEEDS = (101, 202, 303)


def rhs(x):
    return K0 / (1.0 + x[::-1] ** NHILL) - DELTA * x


def ode_path(x0, T, h=1e-3):
    n = int(round(T / h))
    out = np.empty((n + 1, 2))
    out[0] = x0
    x = np.array(x0, float)
    for i in range(n):
        a = rhs(x); b = rhs(x + h / 2 * a); c = rhs(x + h / 2 * b); d = rhs(x + h * c)
        x = x + h / 6 * (a + 2 * b + 2 * c + d)
        out[i + 1] = x
    return np.linspace(0, T, n + 1), out


def chain(rng, paths, K, kappa, T, x0, g0, genes, feedback, record=False):
    """分子数の連鎖（Gillespie 法）と、同じ切り替えの道の PDMP を同時に進める。"""
    N = np.tile(np.floor(K * np.array(x0, float))[:, None], (1, paths))
    x = np.tile(np.array(x0, float)[:, None], (1, paths))
    G = np.tile(np.array(g0, float)[:, None], (1, paths))
    t = np.zeros(paths)
    sup = np.max(np.abs(N / K - x), axis=0)
    alive = np.ones(paths, bool)
    rec = []
    while alive.any():
        if feedback:
            off = kappa * (N[::-1] / K / THETA) ** NHILL
        else:
            off = np.full_like(N, kappa)
        rates = np.concatenate([K * K0 * G, DELTA * N, np.where(G > 0.5, off, kappa)], axis=0)
        cum = np.cumsum(rates, axis=0)
        tot = cum[-1]
        dt = rng.exponential(size=paths) / tot
        hit = alive & (t + dt < T)
        step = np.where(hit, dt, np.where(alive, T - t, 0.0))
        x = K0 * G / DELTA + (x - K0 * G / DELTA) * np.exp(-DELTA * step)
        sup = np.maximum(sup, np.max(np.abs(N / K - x), axis=0))
        t = t + step
        u = rng.random(paths) * tot
        ev = (cum <= u[None, :]).sum(axis=0)
        ev = np.where(hit, ev, -1)
        for i in range(genes):
            N[i] += (ev == i)
            N[i] -= (ev == genes + i)
            G[i] = np.where(ev == 2 * genes + i, 1.0 - G[i], G[i])
        sup = np.maximum(sup, np.max(np.abs(N / K - x), axis=0))
        alive = alive & hit
        if record:
            rec.append((t[0], *(N[:, 0] / K)))
    return sup, N / K, x, rec


def pdmp(rng, paths, kappa, T, x0, g0, genes, feedback, ref=None, record=False, refine=1):
    """PDMP。率が x による場合は、上界の時計と間引きで正確に作る。ref は (時刻, 値) の基準の道。"""
    x = np.tile(np.array(x0, float)[:, None], (1, paths))
    G = np.tile(np.array(g0, float)[:, None], (1, paths))
    t = np.zeros(paths)
    sup = np.zeros(paths)
    top = max(max(x0), K0 / DELTA)
    bound = kappa * (max(1.0, (top / THETA) ** NHILL) if feedback else 1.0)
    bound *= refine
    Lam = bound * genes
    alive = np.ones(paths, bool)
    rec = []
    while alive.any():
        dt = rng.exponential(size=paths) / Lam
        hit = alive & (t + dt < T)
        step = np.where(hit, dt, np.where(alive, T - t, 0.0))
        x = K0 * G / DELTA + (x - K0 * G / DELTA) * np.exp(-DELTA * step)
        t = t + step
        if ref is not None:
            for i in range(genes):
                sup = np.maximum(sup, np.abs(x[i] - np.interp(t, ref[0], ref[1][:, i])))
        which = rng.integers(genes, size=paths)
        u = rng.random(paths) * bound
        for i in range(genes):
            off = kappa * (x[1 - i] / THETA) ** NHILL if feedback else kappa
            rate = np.where(G[i] > 0.5, off, kappa)
            flip = hit & (which == i) & (u < rate)
            G[i] = np.where(flip, 1.0 - G[i], G[i])
        alive = alive & hit
        if record:
            rec.append((t[0], *x[:, 0]))
    return sup, x, rec


def task(args):
    name, level, seed, key = args
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(64)[key])
    T = 4.0
    if name == "E1":
        sup = chain(rng, 1000, level, 1.0, T, [0.5], [0.0], 1, False)[0]
        return name, level, seed, sup ** 2
    if name == "E2":
        tt = np.linspace(0, T, 4001)
        xbar = K0 / 2 + (0.5 - K0 / 2) * np.exp(-tt)
        sup = pdmp(rng, 1000, level, T, [0.5], [0.0], 1, False, ref=(tt, xbar[:, None]))[0]
        return name, level, seed, sup ** 2
    if name == "E3":
        sup = chain(rng, 400, level, 4.0, T, [2.0, 0.0], [1.0, 0.0], 2, True)[0]
        return name, level, seed, sup ** 2
    if name == "E4":
        ref = ode_path([2.0, 0.0], T)
        sup = pdmp(rng, 400, level, T, [2.0, 0.0], [1.0, 0.0], 2, True, ref=ref)[0]
        return name, level, seed, sup ** 2
    if name == "E4r":
        ref = ode_path([2.0, 0.0], T, h=5e-4)
        sup = pdmp(rng, 400, level, T, [2.0, 0.0], [1.0, 0.0], 2, True, ref=ref, refine=2)[0]
        return name, level, seed, sup ** 2
    if name == "E5c":
        v = chain(rng, 400, 20, 4.0, 20.0, [0.0, 0.0], [0.0, 0.0], 2, True)[1]
        return name, level, seed, v
    if name == "E5p":
        v = pdmp(rng, 400, 4.0, 20.0, [0.0, 0.0], [0.0, 0.0], 2, True)[1]
        return name, level, seed, v
    raise ValueError(name)


def slope(levels, vals):
    return float(np.polyfit(np.log(levels), np.log(vals), 1)[0])


def main():
    print("python", platform.python_version(), "numpy", np.__version__)
    plan = {"E1": [10, 40, 160, 640], "E2": [4, 16, 64, 256], "E3": [10, 40, 160],
            "E4": [1, 16, 64, 256], "E5c": [0], "E5p": [0], "E4r": [16]}
    jobs = []
    for a, (name, levels) in enumerate(plan.items()):
        for b, lv in enumerate(levels):
            for s in SEEDS:
                jobs.append((name, lv, s, a * 8 + b))
    jobs.sort(key=lambda j: -j[1])
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(task, jobs))
    data = {}
    for name, lv, s, v in res:
        data.setdefault((name, lv), {})[s] = v
    out, fails = {}, []
    # 理論の上界
    T, y0 = 4.0, 0.5
    C1 = 12 * (1 + 4 * K0 * T + 4 * DELTA * T * (y0 + 1 + K0 * T))
    C2 = 8 * K0 ** 2 * (4 * 1 * T + 1) / 2 ** 2
    for name in ("E1", "E2", "E3", "E4"):
        rows = []
        for lv in plan[name]:
            per = [float(np.mean(data[(name, lv)][s])) for s in SEEDS]
            allv = np.concatenate([data[(name, lv)][s] for s in SEEDS])
            m, se = float(allv.mean()), float(allv.std(ddof=1) / math.sqrt(len(allv)))
            rows.append((lv, m, se, per))
            if se / m > 0.1:
                fails.append(f"{name} {lv}: 相対標準誤差 {se / m:.3f}")
        use = [r for r in rows if not (name == "E4" and r[0] == 1)]
        sl = slope([r[0] for r in use], [r[1] for r in use])
        lo, hi = (-1.25, -0.75) if name == "E4" else (-1.15, -0.85)
        ok = lo <= sl <= hi
        if not ok:
            fails.append(f"{name}: 傾き {sl:.3f} が [{lo}, {hi}] の外")
        if name in ("E1", "E2"):
            C = C1 if name == "E1" else C2
            for lv, m, se, _ in rows:
                if m > C / lv:
                    fails.append(f"{name} {lv}: 上界超過")
        out[name] = {"rows": rows, "slope": sl, "pass_slope": ok}
        print(name, "slope %.3f" % sl, "pass" if ok else "FAIL")
        for lv, m, se, per in rows:
            print("   level %4d  mean %.5g  se %.2g  seeds %s" % (lv, m, se, " ".join("%.4g" % p for p in per)))
    print("bounds C1=%.4g C2=%.4g" % (C1, C2))
    for name in ("E5c", "E5p"):
        v = np.concatenate([data[(name, 0)][s] for s in SEEDS], axis=1)
        M = v.shape[1]
        frac_far = float(np.mean(np.abs(v[0] - v[1]) > 1))
        frac_1 = float(np.mean(v[0] > v[1]))
        ties = float(np.mean(v[0] == v[1]))
        frac_1 += ties / 2
        se = 0.5 / math.sqrt(M)
        ok = abs(frac_1 - 0.5) <= 4 * se
        if not ok:
            fails.append(f"{name}: x1>x2 の割合 {frac_1:.3f}")
        out[name] = {"M": M, "far": frac_far, "gene1": frac_1, "se": se}
        print(name, "M=%d |x1-x2|>1: %.4f, x1>x2: %.4f (se %.4f)" % (M, frac_far, frac_1, se))
    v = np.concatenate([data[("E4r", 16)][s] for s in SEEDS])
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    base = [r for r in out["E4"]["rows"] if r[0] == 16][0]
    z = abs(m - base[1]) / math.hypot(se, base[2])
    if z > 4:
        fails.append(f"E4r: 刻みによる差 {z:.1f} 標準誤差")
    out["E4r"] = {"mean": m, "se": se, "base": base[1], "z": z}
    print("E4r mean %.5g se %.2g base %.5g z %.2f" % (m, se, base[1], z))
    out["fails"] = fails
    (HERE / "sim_ch01_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(out)
    print("FAILS:", fails if fails else "none")
    return 1 if fails else 0


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rng = np.random.default_rng(np.random.SeedSequence(404).spawn(3)[0])
    T = 20.0
    tt, ox = ode_path([0.0, 0.0], T)
    ax[0].plot(tt, ox[:, 0] - ox[:, 1], "k", lw=1.8, label="ODE")
    r = pdmp(rng, 1, 4.0, T, [0.0, 0.0], [0.0, 0.0], 2, True, record=True)[2]
    r = np.array(r)
    ax[0].plot(r[:, 0], r[:, 1] - r[:, 2], lw=0.8, label=r"PDMP, $\kappa=4$")
    rng2 = np.random.default_rng(np.random.SeedSequence(404).spawn(3)[1])
    r = np.array(chain(rng2, 1, 20, 4.0, T, [0.0, 0.0], [0.0, 0.0], 2, True, record=True)[3])
    ax[0].plot(r[:, 0], r[:, 1] - r[:, 2], lw=0.6, alpha=0.8, label=r"molecules, $K=20$, $\kappa=4$")
    ax[0].set_xlabel("t"); ax[0].set_ylabel(r"$x_1-x_2$"); ax[0].legend(fontsize=8)
    mark = {"E1": ("o", "E1: molecules vs PDMP (level $K$)"), "E2": ("s", r"E2: PDMP vs average (level $\kappa$)"),
            "E3": ("^", "E3: toggle, level $K$"), "E4": ("d", r"E4: toggle, level $\kappa$")}
    for name, (m, lab) in mark.items():
        rows = out[name]["rows"]
        ax[1].errorbar([r[0] for r in rows], [r[1] for r in rows], yerr=[2 * r[2] for r in rows],
                       marker=m, ms=4, lw=1, label=lab)
    xs = np.array([4, 640])
    ax[1].plot(xs, 0.5 / xs, "k:", lw=1, label="slope $-1$")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel(r"$K$ or $\kappa$"); ax[1].set_ylabel("mean of sup squared error")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "ch01_sim.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
