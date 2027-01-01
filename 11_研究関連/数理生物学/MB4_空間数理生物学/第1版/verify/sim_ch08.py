"""第8章の数値実験（乱数を使う）。numpy と scipy だけを使う。

合格の基準と失敗の条件（実行の前に固定した。結果を見て変えない）
--------------------------------------------------------------------
(i) 2個の分子の反応までの平均時間
    L=1, D=1, k=1。d=1,2,3 と M=4,8,16（h=1/M）の9通り。
    種は 101, 202, 303 の3個、1つの種で 4000 回。3つの種をまとめた標本平均と、
    本文の式 T_h = L^d/k + H_h の差が、まとめた標準誤差の4倍以内なら合格。
    9通りのうち1つでも外れたら (i) は不合格。
(ii) 負の対照と補正（d=3, L=1, D=1）
    (ii-a) 補正しない（k=1 のまま）とき、M=4 と M=16 の平均の差が、
           差の標準誤差の4倍より大きい（平均が h によること）。
    (ii-b) 目標 T*=2.5 に合わせて k_h = L^3/(T*-H_h) としたとき、M=4,8,16 の
           どれも、平均と T* の差が標準誤差の4倍以内。
    (ii-c) M=32 では H_h > T* なので補正できない。箱の中の反応を無限に速くしても
           （同じ箱に来たら必ず反応）、平均が T* を標準誤差の4倍より大きく上回る。
           種は3個、1つの種で 400 回。
    3つのうち1つでも外れたら (ii) は不合格。
(iii) 有限個の個体の前線の速さ
    1次元、r=0.25, D=1, 箱の幅 h=1, 時間刻み dt=0.1。各刻みで、各個体は
    確率 D dt/h^2 ずつ左右のとなりの箱へ移り、そのあと箱ごとに
    出生 Binomial(n, r dt)、死亡 Binomial(n, r dt min(1,n/N)) を起こす。
    N（箱1つあたりの飽和の個数）= 100, 1000, 10000, 100000。
    種は3個、1つの種で独立な系を8本。時刻 600 まで動かし、時刻 100 から 600 の
    「全体の個数/N」の増え方を速さとする（24本の平均と標準誤差）。
    合格の条件：
    (iii-a) どの N でも、2√(rD)=1 より標準誤差の4倍より大きく遅い。
    (iii-b) N を増やすと平均の速さが増え、となりどうしの差が
            差の標準誤差の4倍より大きい。
    (iii-c) N=1000 で dt=0.05 に変えた平均との差が 0.01 以内。
    c_N の近似式との一致は合格の条件にしない（差をそのまま記録する）。
失敗の扱い：不合格の項目は、不合格のまま本文に書く。基準と設定は変えない。

実行後の変更（1回目の結果を見た後。合格の基準と N・種・時間などの設定は変えていない）
--------------------------------------------------------------------
1回目は (iii-a)(iii-b) が不合格だった（記録は ch08_sim_log_run1.txt）。原因は
上の死亡の確率 r dt min(1,n/N) の打ち切りで、n>N の箱で出生と死亡がつり合い、
飽和した部分の密度が N を超えて増え続けていた（N=100 の一様な状態で約1.4N）。
これはロジスティック型の反応になっていないので、死亡の確率を r dt n/N に直して
同じ基準で走らせ直した。本文には1回目の不合格と、直した後の結果の両方を書く。
"""
from __future__ import annotations

import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
SEEDS = (101, 202, 303)


def hsum(d: int, M: int, D: float = 1.0, L: float = 1.0) -> float:
    h = L / M
    s = np.sin(np.pi * np.arange(M) / M) ** 2
    tot = s
    for _ in range(d - 1):
        tot = np.add.outer(tot, s)
    mu = 8 * D / h**2 * tot.ravel()
    return float(np.sum(1.0 / mu[1:]))


def neighbors(d: int, M: int) -> np.ndarray:
    idx = np.arange(M**d).reshape((M,) * d)
    return np.stack([np.roll(idx, s, axis=a).ravel() for a in range(d) for s in (1, -1)], axis=1)


def meet_times(args):
    """差の過程を直接法で動かし、反応までの時間を返す。k=None は箱の中で即時反応。"""
    d, M, k, seed, n = args
    D, L = 1.0, 1.0
    h = L / M
    lam = 4 * d * D / h**2            # 差が跳ぶ速さの合計
    kap = None if k is None else k / h**d
    rng = np.random.default_rng([seed, d, M, 0 if k is None else int(round(k * 1e6))])
    nb = neighbors(d, M)
    z = rng.integers(0, M**d, size=n)
    t = np.zeros(n)
    out = np.empty(n)
    ids = np.arange(n)
    while ids.size:
        at0 = z == 0
        if kap is None:
            done = at0
        else:
            rate = np.where(at0, lam + kap, lam)
            t += rng.exponential(size=ids.size) / rate
            done = at0 & (rng.random(ids.size) < kap / (lam + kap))
        if done.any():
            out[ids[done]] = t[done]
            keep = ~done
            ids, z, t = ids[keep], z[keep], t[keep]
        if kap is None and ids.size:
            t += rng.exponential(size=ids.size) / lam
        if ids.size:
            z = nb[z, rng.integers(0, 2 * d, size=ids.size)]
    return out


def front(args):
    N, seed, dt = args
    r, D, h, reps, W = 0.25, 1.0, 1.0, 8, 200
    T0, T1 = 100.0, 600.0
    p = D * dt / h**2
    rng = np.random.default_rng([seed, N, int(round(1 / dt))])
    n = np.zeros((reps, W), dtype=np.int64)
    n[:, :40] = N
    offset = np.zeros(reps)
    i0, i1 = int(round(T0 / dt)), int(round(T1 / dt))
    X0 = None
    for step in range(1, i1 + 1):
        right = rng.binomial(n, p)
        left = rng.binomial(n - right, p / (1 - p))
        left[:, 0] = 0                 # 左端は反射
        right[:, -1] = 0               # 右端も反射（前線は届かないように窓を送る）
        n = n - right - left
        n[:, 1:] += right[:, :-1]
        n[:, :-1] += left[:, 1:]
        birth = rng.binomial(n, r * dt)
        death = rng.binomial(n, r * dt * n / N)      # 確率が1を超えると例外になる
        n += birth - death
        if step % 20 == 0:
            X = offset + n.sum(axis=1) / N * h
            move = np.nonzero(X - offset > 80)[0]
            for a in move:
                offset[a] += n[a, :20].sum() / N * h
                n[a, :-20] = n[a, 20:]
                n[a, -20:] = 0
        if step == i0:
            X0 = offset + n.sum(axis=1) / N * h
    X1 = offset + n.sum(axis=1) / N * h
    assert n[:, -5:].sum() == 0, "前線が窓の右端に達した"
    return (X1 - X0) / (T1 - T0)


def mean_se(a: np.ndarray):
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(a.size))


def main():
    t_start = time.time()
    res: dict = {"env": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__}, "seeds": SEEDS}
    with ProcessPoolExecutor(max_workers=4) as ex:
        # (i)
        cfg = [(d, M) for d in (1, 2, 3) for M in (4, 8, 16)]
        jobs = [(d, M, 1.0, s, 4000) for d, M in cfg for s in SEEDS]
        out = list(ex.map(meet_times, jobs))
        res["i"] = []
        raw = {}
        for c, (d, M) in enumerate(cfg):
            a = np.concatenate(out[3 * c:3 * c + 3])
            raw[(d, M)] = a
            m, se = mean_se(a)
            T = 1.0 + hsum(d, M)
            res["i"].append({"d": d, "M": M, "mean": m, "se": se, "formula": T,
                             "z": (m - T) / se, "pass": abs(m - T) <= 4 * se})
        res["pass_i"] = all(x["pass"] for x in res["i"])
        # (ii)
        Tstar = 2.5
        a4, a16 = raw[(3, 4)], raw[(3, 16)]
        diff = a16.mean() - a4.mean()
        se_diff = float(np.hypot(mean_se(a4)[1], mean_se(a16)[1]))
        res["ii_a"] = {"diff": float(diff), "se": se_diff, "pass": bool(abs(diff) > 4 * se_diff)}
        jobs = []
        for M in (4, 8, 16):
            kh = 1.0 / (Tstar - hsum(3, M))
            jobs += [(3, M, kh, s, 4000) for s in SEEDS]
        out = list(ex.map(meet_times, jobs))
        res["ii_b"] = []
        for c, M in enumerate((4, 8, 16)):
            m, se = mean_se(np.concatenate(out[3 * c:3 * c + 3]))
            res["ii_b"].append({"M": M, "H": hsum(3, M), "kh": 1.0 / (Tstar - hsum(3, M)),
                                "mean": m, "se": se, "pass": abs(m - Tstar) <= 4 * se})
        H32 = hsum(3, 32)
        out = list(ex.map(meet_times, [(3, 32, None, s, 400) for s in SEEDS]))
        m, se = mean_se(np.concatenate(out))
        res["ii_c"] = {"H": H32, "mean": m, "se": se, "Tstar": Tstar,
                       "pass": bool(H32 > Tstar and m - Tstar > 4 * se)}
        res["pass_ii"] = bool(res["ii_a"]["pass"] and all(x["pass"] for x in res["ii_b"])
                              and res["ii_c"]["pass"])
        # (iii)
        Ns = (100, 1000, 10000, 100000)
        jobs = [(N, s, 0.1) for N in Ns for s in SEEDS] + [(1000, s, 0.05) for s in SEEDS]
        out = list(ex.map(front, jobs))
    res["iii"] = []
    for c, N in enumerate(Ns):
        a = np.concatenate(out[3 * c:3 * c + 3])
        m, se = mean_se(a)
        cN = 1.0 - np.pi**2 / (2 * np.log(N) ** 2)
        res["iii"].append({"N": N, "speed": m, "se": se, "cN_formula": float(cN),
                           "seed_means": [float(out[3 * c + j].mean()) for j in range(3)]})
    m2, se2 = mean_se(np.concatenate(out[12:15]))
    res["iii_dt005_N1000"] = {"speed": m2, "se": se2}
    sp = res["iii"]
    res["iii_a"] = all(1.0 - x["speed"] > 4 * x["se"] for x in sp)
    res["iii_b"] = all(sp[j + 1]["speed"] - sp[j]["speed"]
                       > 4 * np.hypot(sp[j]["se"], sp[j + 1]["se"]) for j in range(len(sp) - 1))
    res["iii_c"] = bool(abs(m2 - sp[1]["speed"]) <= 0.01)
    res["iii_b"] = bool(res["iii_b"])
    res["pass_iii"] = bool(res["iii_a"] and res["iii_b"] and res["iii_c"])
    res["seconds"] = time.time() - t_start
    text = json.dumps(res, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    (HERE / "ch08_sim_summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
