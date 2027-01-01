"""第4章の数値実験。CIR過程で、間隔を固定した推定法を比べる。

目的: 厳密な遷移密度の最尤、オイラー擬似尤度、1次の推定関数（最小二乗と最適重み）の
κ の偏りと標準偏差を比べる。
母数の条件: オイラー・厳密最尤・最小二乗（切片つき回帰）は κ, m, γ をすべて推定に含むか m を未知とする。
重み x-m の推定関数は m が既知、最適重みは m と γ が既知。
重み x-m（m 既知）の列は、重みだけの効果を比べるために後から足した。合否の基準には入れない。

生成: 定常な初期値から、非心カイ二乗の厳密な遷移で生成する。
シード: 20261231（本文の表。実行前に固定）。追加シード 20261232 と 20261233。
設定: κ=0.8, m=1.0, γ=0.4、Δ=0.5、n=250、反復 120。追加で n=1000、反復 40。

合否の基準（実行前に固定。最初のシード・n=250 について）:
  (1) 3法とも、反復の 95% 以上で推定が成功する
  (2) 厳密最尤の κ の偏りの絶対値 < オイラーの κ の偏りの絶対値
  (3) 推定関数の κ の偏りの絶対値 < オイラーの κ の偏りの絶対値
  (4) オイラーの κ の偏りは負
追加の基準（実行前に固定）:
  (5) 追加の2シードでも (2)(3)(4) が成り立つ
  (6) 最適重みの κ の標準偏差は、最小二乗の標準偏差の 1.15 倍以下
  (7) n=1000 で、最尤と最小二乗の偏りの絶対値は n=250 より小さく、
      オイラーの偏りの絶対値は n=250 の偏りの絶対値の半分より大きい
失敗条件: 上のどれかが破れたら非0で終わる。
最初の表の基準と結果は変えない。
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize, root_scalar
from scipy.stats import ncx2

SEED = 20261231
SEEDS = (20261231, 20261232, 20261233)
KAP, MM, GAM = 0.8, 1.0, 0.4
DT, N, REPS = 0.5, 250, 120
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figs" / "ch04_cir.pdf"
OUT = HERE / "sim_ch04_result.json"


def simulate(rng, reps, n, dt, kap, m, gam):
    q = 2 * kap * m / gam**2
    x = rng.gamma(q, gam**2 / (2 * kap), size=reps)
    path = np.empty((reps, n + 1))
    path[:, 0] = x
    phi = np.exp(-kap * dt)
    c = gam**2 * (1 - phi) / (4 * kap)
    df = 4 * kap * m / gam**2
    for i in range(n):
        nc = path[:, i] * phi / c
        path[:, i + 1] = c * rng.noncentral_chisquare(df, nc)
    return path


def euler_est(path, dt):
    x, y = path[:, :-1], path[:, 1:]
    n = x.shape[1]
    s1 = (1 / x).sum(1)
    sx = x.sum(1)
    r1 = ((y - x) / x).sum(1)
    r2 = (y - x).sum(1)
    A11, A12, A21, A22 = s1, -n, n, -sx
    det = A11 * A22 - A12 * A21
    c1 = (A22 * (r1 / dt) - A12 * (r2 / dt)) / det
    c2 = (-A21 * (r1 / dt) + A11 * (r2 / dt)) / det
    return c2, c1 / np.maximum(c2, 1e-8)


def nll_exact(theta, path, dt):
    kap, m, gam = theta
    if kap <= 1e-4 or m <= 1e-4 or gam <= 1e-4:
        return 1e12
    x, y = path[:-1], path[1:]
    if np.any(y <= 0) or np.any(x <= 0):
        return 1e12
    phi = np.exp(-kap * dt)
    c = gam**2 * (1 - phi) / (4 * kap)
    df = 4 * kap * m / gam**2
    nc = x * phi / c
    dens = ncx2.pdf(y / c, df, nc) / c
    if np.any(dens <= 0) or not np.all(np.isfinite(dens)):
        return 1e12
    return -np.log(dens).sum()


def mle_exact(path, dt):
    z = minimize(nll_exact, x0=[0.7, 1.0, 0.4], args=(path, dt), method="Nelder-Mead",
                 options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-4})
    return z.x, z.success


def ef_est(path, dt):
    x, y = path[:, :-1], path[:, 1:]
    xm, ym = x.mean(1), y.mean(1)
    num = ((x - xm[:, None]) * (y - ym[:, None])).sum(1)
    den = ((x - xm[:, None]) ** 2).sum(1)
    phi = num / den
    mhat = (ym - phi * xm) / np.maximum(1 - phi, 1e-8)
    kap = -np.log(np.clip(phi, 1e-6, 1 - 1e-8)) / dt
    resid = y - (mhat[:, None] + phi[:, None] * (x - mhat[:, None]))
    # 1次の残差の2乗を条件付き分散 γ^2 A(x; κ, m) に合わせる
    A = (x * ((phi - phi**2) / kap)[:, None]
         + (mhat * (1 - phi) ** 2 / (2 * kap))[:, None])
    gam2 = (resid**2).sum(1) / A.sum(1)
    return kap, mhat, np.sqrt(np.maximum(gam2, 0))


def ef_weight(path, dt, m):
    """重み x-m。m は既知。"""
    x, y = path[:-1], path[1:]
    w = x - m
    den = np.sum(w * w)
    phi = np.sum(w * (y - m)) / den
    phi = float(np.clip(phi, 1e-6, 1 - 1e-8))
    return -np.log(phi) / dt


def cond_var(x, kap, m, gam, dt):
    phi = np.exp(-kap * dt)
    return x * gam**2 / kap * (phi - phi**2) + m * gam**2 / (2 * kap) * (1 - phi) ** 2


def ef_opt(path, dt, m, gam):
    """最適重み。m と γ は既知。κ について1次元の根。"""
    x, y = path[:-1], path[1:]

    def score(kap):
        if kap <= 1e-4:
            return 1e6
        phi = np.exp(-kap * dt)
        v = cond_var(x, kap, m, gam, dt)
        w = dt * phi * (x - m) / np.maximum(v, 1e-12)
        return np.sum(w * (y - m - phi * (x - m)))

    try:
        r = root_scalar(score, bracket=(0.05, 3.0))
        return float(r.root), bool(r.converged)
    except ValueError:
        return np.nan, False


def run_seed(seed, n, reps):
    rng = np.random.default_rng(seed)
    paths = simulate(rng, reps, n, DT, KAP, MM, GAM)
    kap_e, kap_m, kap_f, kap_o, kap_w = [], [], [], [], []
    ok = [0, 0, 0, 0, 0]
    for r in range(reps):
        p = paths[r]
        ke, _ = euler_est(p[None, :], DT)
        kap_e.append(float(ke[0]))
        ok[0] += int(np.isfinite(ke[0]))
        th, suc = mle_exact(p, DT)
        kap_m.append(float(th[0]))
        ok[1] += int(suc and np.isfinite(th[0]) and th[0] > 0)
        kf, _, _ = ef_est(p[None, :], DT)
        kap_f.append(float(kf[0]))
        ok[2] += int(np.isfinite(kf[0]))
        ko, suco = ef_opt(p, DT, MM, GAM)
        kap_o.append(float(ko))
        ok[3] += int(suco and np.isfinite(ko))
        kw = ef_weight(p, DT, MM)
        kap_w.append(float(kw))
        ok[4] += int(np.isfinite(kw))
    arrs = [np.asarray(a) for a in (kap_e, kap_m, kap_f, kap_o, kap_w)]

    def stats(a):
        return float(a.mean()), float(a.std(ddof=1)), float(a.mean() - KAP), float(
            a.std(ddof=1) / np.sqrt(len(a))
        )

    return [stats(a) for a in arrs], ok, arrs


def main():
    print("numpy", np.__version__, "seed", SEED)
    stats0, ok0, arrs0 = run_seed(SEED, N, REPS)
    se, sm, sf, so, sw = stats0
    print(f"Euler  mean={se[0]:.4f} sd={se[1]:.4f} bias={se[2]:.4f} se={se[3]:.4f} ok={ok0[0]}/{REPS}")
    print(f"MLE    mean={sm[0]:.4f} sd={sm[1]:.4f} bias={sm[2]:.4f} se={sm[3]:.4f} ok={ok0[1]}/{REPS}")
    print(f"EF     mean={sf[0]:.4f} sd={sf[1]:.4f} bias={sf[2]:.4f} se={sf[3]:.4f} ok={ok0[2]}/{REPS}")
    print(f"OPT    mean={so[0]:.4f} sd={so[1]:.4f} bias={so[2]:.4f} se={so[3]:.4f} ok={ok0[3]}/{REPS}")

    print(f"EF_m   mean={sw[0]:.4f} sd={sw[1]:.4f} bias={sw[2]:.4f} se={sw[3]:.4f} ok={ok0[4]}/{REPS}")
    print(f"Euler limit {(1 - np.exp(-KAP * DT)) / DT:.4f}")

    c1 = all(o >= 0.95 * REPS for o in ok0[:3])
    c2 = abs(sm[2]) < abs(se[2])
    c3 = abs(sf[2]) < abs(se[2])
    c4 = se[2] < 0
    # 本文の表の再現
    assert abs(se[0] - 0.6771) < 5e-4 and abs(sm[0] - 0.8295) < 5e-4 and abs(sf[0] - 0.8413) < 5e-4

    extra_ok = True
    extra = {}
    for sd in SEEDS[1:]:
        st, ok, _ = run_seed(sd, N, REPS)
        e, m, f, o, w = st
        good = (abs(m[2]) < abs(e[2])) and (abs(f[2]) < abs(e[2])) and (e[2] < 0)
        extra_ok &= good and all(v >= 0.95 * REPS for v in ok[:3])
        extra[str(sd)] = {"euler": e, "mle": m, "ef": f, "opt": o, "ef_m_known": w, "ok": ok, "pass": good}
        print(f"seed {sd} bias E/M/F/O/W {e[2]:.4f} {m[2]:.4f} {f[2]:.4f} {o[2]:.4f} {w[2]:.4f} pass={good}")

    c6 = so[1] <= 1.15 * sf[1]
    st4, ok4, _ = run_seed(SEED, 1000, 40)
    e4, m4, f4, o4, w4 = st4
    c7 = (abs(m4[2]) < abs(sm[2])) and (abs(f4[2]) < abs(sf[2])) and (abs(e4[2]) > 0.5 * abs(se[2]))
    print(f"n=1000 bias E/M/F/O/W {e4[2]:.4f} {m4[2]:.4f} {f4[2]:.4f} {o4[2]:.4f} {w4[2]:.4f}")
    print("pass", c1, c2, c3, c4, extra_ok, c6, c7)

    import subprocess
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = subprocess.run(["kpsewhich", "ipaexg.ttf"], capture_output=True, text=True, check=True).stdout.strip()
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.boxplot([arrs0[0], arrs0[1], arrs0[2], arrs0[4], arrs0[3]],
               labels=["オイラー", "厳密最尤", "回帰\n(m未知)", "重みx-m\n(m既知)", "最適重み\n(m,γ既知)"])
    ax.axhline(KAP, color="gray", lw=0.8)
    ax.set_ylabel(r"$\hat\kappa$")
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    rec = {
        "seed": SEED, "euler": se, "mle": sm, "ef": sf, "opt": so, "ef_m_known": sw,
        "ok": ok0, "extra": extra, "n1000": {"euler": e4, "mle": m4, "ef": f4, "opt": o4, "ef_m_known": w4},
        "pass": [bool(c1), bool(c2), bool(c3), bool(c4), bool(extra_ok), bool(c6), bool(c7)],
    }
    OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    if not (c1 and c2 and c3 and c4 and extra_ok and c6 and c7):
        sys.exit(1)


if __name__ == "__main__":
    main()
