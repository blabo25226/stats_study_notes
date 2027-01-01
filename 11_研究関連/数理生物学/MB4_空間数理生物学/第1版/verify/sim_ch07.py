"""第7章の数値実験（成長する区間の反応拡散）。

この先頭の「基準」は、最初の実行の前に書いて固定した。結果を見た後で変えない。

目的
  固定した座標 xi=x/L(t) の格子で、(i) 拡散と一様な指数成長の厳密解、(ii) 薄まりの項を
  落とした負の対照、(iii) シュナーケンベルク模型の山の数と準静的な範囲、(iv) 格子と刻みの
  細分化、を確かめる。

離散化
  セル中心の保存形の差分、両端は流束0。時間は、拡散と薄まりを陰的（後退オイラー）、
  反応を陽的にする：
    L1*u1/dt - (D/L1)*Lap_h u1 = L0*u0/dt + L1*f(u0,v0)
  （L0, L1 は刻みの初めと終わりの長さ）。f=0 なら sum(L*u)/N は丸め誤差を除いて保たれる。

乱数
  初めの小さな乱れだけに使う。numpy.random.default_rng、種は 1, 2, 3 に固定。

山の数 n_obs
  u - mean(u) の符号が変わる回数（cos(n*pi*xi) なら n）。std(u) >= 0.1 を「模様がある」とする。

合格の基準（結果を見る前に固定）
  (i)  D=0.05, rho=0.5, L0=1, u0=1+0.5cos(pi xi)+0.3cos(2 pi xi), T=8, N=200, dt=0.005
       a. 全体の量の相対変化の最大 <= 1e-10
       b. a_n(T)/a_0(T) (n=1,2) の厳密値との相対誤差 <= 1%
       c. N, dt を同時に半分の刻みにすると、b の誤差が両方のモードで 0.6 倍以下になる
  (ii) 同じ設定で薄まりの項を落とすと、M(T)/M(0) と L(T)/L0 の相対差 <= 1e-8
  (iii) a=0.1, b=0.9, D_u=1, D_v=10, L0=6 から L=48 まで指数成長。rho = 0.001 と 0.01、
       種 1,2,3。初期値は薄まりのある一様定常解 + 0.01*標準正規。N=256, dt=0.02。
       log L が等間隔の 200 時刻で記録する。
       合格：模様がある時刻のうち、k_-(rho) L/pi < n_obs < k_+(rho) L/pi をみたす割合が
       6本すべてで 0.9 以上（k_± は薄まりを入れたヤコビ行列から計算する）。
  (iv) (iii) の種1（rho 2通り）を N=512, dt=0.01 でやり直す（乱れは同じ場を使う）。
       合格：各 rho で、合否（割合 >= 0.9 か）が同じで、記録した n_obs の一致率が 0.9 以上。
  予想（合否にしない）：模様が現れた後の n_obs は、値が変わるたびに2倍になる（倍加の列）。

失敗の条件
  非有限値や u, v の負の値が出る。上の基準のどれかが不合格（不合格はそのまま記録する）。

実行： python sim_ch07.py   出力： ch07_sim_summary.json と ../figs/ch07_*.dat
"""
from __future__ import annotations

import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve_banded
from scipy.optimize import fsolve

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
A, B, DU, DV = 0.1, 0.9, 1.0, 10.0
L_START, L_END = 6.0, 48.0


def bands(n, diag_extra, coef):
    """(diag_extra)I - coef*Lap_h（ノイマン）の帯行列。Lap_h は n^2 倍の2階差分。"""
    off = coef * n * n
    ab = np.zeros((3, n))
    ab[0, 1:] = -off
    ab[2, :-1] = -off
    ab[1, :] = diag_extra + 2 * off
    ab[1, 0] -= off
    ab[1, -1] -= off
    return ab


def heat_run(n, dt, dilute=True):
    D, rho, T = 0.05, 0.5, 8.0
    xi = (np.arange(n) + 0.5) / n
    u = 1 + 0.5 * np.cos(np.pi * xi) + 0.3 * np.cos(2 * np.pi * xi)
    steps = round(T / dt)
    m0 = u.mean()
    drift = 0.0
    for s in range(steps):
        l0, l1 = np.exp(rho * s * dt), np.exp(rho * (s + 1) * dt)
        if dilute:
            u = solve_banded((1, 1), bands(n, l1 / dt, D / l1), l0 * u / dt)
            drift = max(drift, abs(l1 * u.mean() / m0 - 1))
        else:
            u = solve_banded((1, 1), bands(n, 1 / dt, D / l1**2), u / dt)
    coef = [2 * np.mean(u * np.cos(k * np.pi * xi)) / u.mean() for k in (1, 2)]
    tau = D * (1 - np.exp(-2 * rho * T)) / (2 * rho)
    exact = [a0 * np.exp(-(k * np.pi) ** 2 * tau) for k, a0 in ((1, 0.5), (2, 0.3))]
    err = [abs(c / e - 1) for c, e in zip(coef, exact)]
    growth = np.exp(rho * T)
    return dict(n=n, dt=dt, mass_drift=drift, ratio=coef, exact=exact, err=err,
                mass_factor=float(growth * u.mean() / m0), growth=float(growth))


def steady(rho):
    def eq(w):
        u, v = w
        return [A - u + u * u * v - rho * u, B - u * u * v - rho * v]
    u, v = fsolve(eq, [A + B, B / (A + B) ** 2], xtol=1e-13)
    return float(u), float(v)


def band(rho):
    u, v = steady(rho)
    fu, fv, gu, gv = -1 + 2 * u * v - rho, u * u, -2 * u * v, -u * u - rho
    s, det = DV * fu + DU * gv, fu * gv - fv * gu
    disc = np.sqrt(s * s - 4 * DU * DV * det)
    return float(np.sqrt((s - disc) / (2 * DU * DV))), float(np.sqrt((s + disc) / (2 * DU * DV)))


def turing_run(args):
    rho, seed, n, dt = args
    us, vs = steady(rho)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((2, 256))
    rep = n // 256
    u = us + 0.01 * np.repeat(noise[0], rep)
    v = vs + 0.01 * np.repeat(noise[1], rep)
    T = np.log(L_END / L_START) / rho
    steps = round(T / dt)
    dt = T / steps
    marks = {round(steps * j / 200): j for j in range(1, 201)}
    ms = n * n
    abu, abv = np.zeros((3, n)), np.zeros((3, n))
    rec, snaps = [], {}
    # 図のための記録時刻（74, 141 は結果を見た後で足した。合否の判定には使わない）。L = 6*8^(j/200)
    want = {j: None for j in (74, 141, 200)}
    l0 = L_START
    for s in range(1, steps + 1):
        l1 = L_START * np.exp(rho * s * dt)
        r = u * u * v
        rhs_u = l0 * u / dt + l1 * (A - u + r)
        rhs_v = l0 * v / dt + l1 * (B - r)
        for ab, d in ((abu, DU), (abv, DV)):
            off = d / l1 * ms
            ab[0, 1:] = -off
            ab[2, :-1] = -off
            ab[1, :] = l1 / dt + 2 * off
            ab[1, 0] -= off
            ab[1, -1] -= off
        u = solve_banded((1, 1), abu, rhs_u, check_finite=False)
        v = solve_banded((1, 1), abv, rhs_v, check_finite=False)
        l0 = l1
        if s in marks:
            j = marks[s]
            if not (np.isfinite(u).all() and np.isfinite(v).all() and u.min() >= 0 and v.min() >= 0):
                raise RuntimeError(f"非有限値か負の値 {args} step {s}")
            z = u - u.mean()
            nobs = int(np.count_nonzero(np.signbit(z[1:]) != np.signbit(z[:-1])))
            rec.append((float(l1), nobs, float(u.std())))
            if j in want:
                snaps[j] = (float(l1), u.tolist())
    km, kp = band(rho)
    formed = [(l, k) for l, k, sd in rec if sd >= 0.1]
    inside = [km * l / np.pi < k < kp * l / np.pi for l, k in formed]
    seq = []
    for _, k in formed:
        if not seq or seq[-1] != k:
            seq.append(k)
    return dict(rho=rho, seed=seed, n=n, dt=dt, formed=len(formed),
                frac=float(np.mean(inside)) if inside else 0.0, seq=seq,
                first_L=formed[0][0] if formed else None, rec=rec, snaps=snaps)


def main():
    out = dict(env=dict(python=platform.python_version(), numpy=np.__version__,
                        scipy=scipy.__version__))
    c, f = heat_run(200, 0.005), heat_run(400, 0.0025)
    neg = heat_run(200, 0.005, dilute=False)
    out["i"] = dict(coarse=c, fine=f,
                    pass_a=c["mass_drift"] <= 1e-10,
                    pass_b=max(c["err"]) <= 0.01,
                    pass_c=all(y <= 0.6 * x for x, y in zip(c["err"], f["err"])))
    diff = abs(neg["mass_factor"] / neg["growth"] - 1)
    out["ii"] = dict(mass_factor=neg["mass_factor"], growth=neg["growth"], diff=diff,
                     passed=diff <= 1e-8)
    jobs = [(rho, seed, 256, 0.02) for rho in (0.001, 0.01) for seed in (1, 2, 3)]
    jobs += [(rho, 1, 512, 0.01) for rho in (0.001, 0.01)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(turing_run, jobs))
    main6, fine = res[:6], res[6:]
    out["iii"] = dict(
        bands={str(r): band(r) for r in (0.001, 0.01)},
        steady={str(r): steady(r) for r in (0.001, 0.01)},
        runs=[{k: r[k] for k in ("rho", "seed", "formed", "frac", "seq", "first_L")} for r in main6],
        passed=all(r["frac"] >= 0.9 for r in main6),
        doubling=all(all(b == 2 * a for a, b in zip(r["seq"], r["seq"][1:])) for r in main6))
    ref = []
    for fr in fine:
        co = next(r for r in main6 if r["rho"] == fr["rho"] and r["seed"] == 1)
        agree = float(np.mean([a[1] == b[1] for a, b in zip(co["rec"], fr["rec"])]))
        ref.append(dict(rho=fr["rho"], frac=fr["frac"], seq=fr["seq"], agree=agree,
                        passed=(fr["frac"] >= 0.9) == (co["frac"] >= 0.9) and agree >= 0.9))
    out["iv"] = ref
    (HERE / "ch07_sim_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item()),
                                                 encoding="utf-8")
    FIGS.mkdir(exist_ok=True)
    for r in main6:
        tag = f"r{int(r['rho'] * 1000):02d}s{r['seed']}"
        np.savetxt(FIGS / f"ch07_n_{tag}.dat", [(l, k, sd) for l, k, sd in r["rec"]],
                   header="L n std", comments="", fmt="%.5f %d %.5f")
        if r["seed"] == 1:
            for j, (l, u) in r["snaps"].items():
                xi = (np.arange(len(u)) + 0.5) / len(u)
                np.savetxt(FIGS / f"ch07_u_{tag}_{j}.dat", np.c_[xi * l, u],
                           header=f"x u", comments="", fmt="%.4f %.5f")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item()))
    ok = (out["i"]["pass_a"] and out["i"]["pass_b"] and out["i"]["pass_c"] and out["ii"]["passed"]
          and out["iii"]["passed"] and all(x["passed"] for x in ref))
    print("ALL PASS" if ok else "SOME CRITERIA FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
