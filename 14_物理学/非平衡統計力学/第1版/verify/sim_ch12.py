"""第12章の数値実験：閉じている時間の分布と、輪のエントロピー生成率をギレスピーの方法で模擬する。

模型（率は s^-1、説明用の値）
  チャネル：C2 <-> C1 <-> O。C1->O は r1=200、C1->C2 は a/eps=100/eps、C2->C1 は b/eps=20/eps。
  閉の訪問は C1 から始まる（開は1状態なので、訪問は独立で同じ分布）。
  輪：順向き p=2、逆向き q=1。3状態の輪と4状態の輪。

実行の前に固定した条件（結果を見た後で変えない）
  種 12101, 12102, 12103（独立な3個）。
  訪問の数：eps=1 と 0.1 は 200000、eps=0.01 は 50000（種ごと）。
  生存の確率を測る時刻 t = 5, 20, 50, 100 ms。
  輪は、2000本の道を定常（一様）分布から出し、長さ 100 s。誤差は 100 本ずつ 20 組の値の標準誤差。

合格の基準（どれか1つでも外れれば不合格）
  (i)   eps=1：各種、各時刻で |G_sim - G_theory| <= 4 SE（SE = sqrt(G(1-G)/N)）。
  (ii)  負の対照：eps=1、各種で、標本平均を合わせた指数分布 exp(-t/平均) との差の最大が 0.2 以上。
  (iii) eps=1, 0.1, 0.01 の順に (ii) の差の最大が各種で単調に減り、eps=0.01 では 0.02 以下。
  (iv)  各種で、3状態の輪の生成率の推定が log2、4状態の輪の推定が log2、4状態で隣の2状態を
        まとめた見かけの値が (3/4) log2 から 4 SE 以内。見かけの推定 <= 本当の推定。
        2組（3状態の輪の {2,3}）にまとめた値が 1e-3 以下。（k_B を単位とする）

失敗の条件（起こりうる失敗）：訪問の数が少なく対照が見分けられない、1訪問の途中で打ち切って
長い滞在が欠ける、輪の観測時間が短く流れの推定が偏る。
"""
import json
import pathlib
import platform
import sys

import numpy as np

R1, A, B = 200.0, 100.0, 20.0
SEEDS = [12101, 12102, 12103]
TS = np.array([0.005, 0.020, 0.050, 0.100])
N_VISIT = {1.0: 200000, 0.1: 200000, 0.01: 50000}
P, Q = 2.0, 1.0
W, TMAX = 2000, 100.0


def g_theory(eps: float, t: np.ndarray) -> np.ndarray:
    s = np.array([[-(R1 + A / eps), A / eps], [B / eps, -B / eps]])
    val, vec = np.linalg.eig(s)
    coef = (np.array([1.0, 0.0]) @ vec) * np.linalg.solve(vec, np.ones(2))
    return np.real(np.exp(np.outer(t, val)) @ coef)


def dwell(rng: np.random.Generator, eps: float, n: int) -> np.ndarray:
    """C1 から始まる訪問を n 個、開に出るまで跳びを1つずつ引く。"""
    time = np.zeros(n)
    state = np.zeros(n, dtype=np.int8)  # 0=C1, 1=C2
    act = np.arange(n)
    rate1, rate2 = R1 + A / eps, B / eps
    while act.size:
        st = state[act]
        time[act] += rng.exponential(size=act.size) / np.where(st == 0, rate1, rate2)
        leave = (st == 0) & (rng.random(act.size) < R1 / rate1)
        state[act] = 1 - st
        act = act[~leave]
    return time


def ring(rng: np.random.Generator, n: int) -> np.ndarray:
    """n 状態の輪の道を W 本、時刻 TMAX まで。戻り値 counts[道, 出発, 行き先]。"""
    state = rng.integers(n, size=W)
    time = np.zeros(W)
    counts = np.zeros((W, n, n))
    act = np.arange(W)
    while act.size:
        time[act] += rng.exponential(size=act.size) / (P + Q)
        act = act[time[act] <= TMAX]
        step = np.where(rng.random(act.size) < P / (P + Q), 1, -1)
        new = (state[act] + step) % n
        np.add.at(counts, (act, state[act], new), 1.0)
        state[act] = new
    return counts


def sigma(flux: np.ndarray) -> float:
    """一方向の流れの行列から、組の対ごとの (f-b) log(f/b) の和（k_B 単位）。"""
    tot = 0.0
    for i in range(len(flux)):
        for j in range(i + 1, len(flux)):
            f, b = flux[i, j], flux[j, i]
            if f == 0 and b == 0:
                continue
            tot += (f - b) * np.log(f / b)
    return float(tot)


def lump(c: np.ndarray, blocks: list) -> np.ndarray:
    u = np.zeros((c.shape[0], len(blocks)))
    for k, blk in enumerate(blocks):
        u[blk, k] = 1.0
    m = u.T @ c @ u
    np.fill_diagonal(m, 0.0)
    return m


def batch_stat(counts: np.ndarray, blocks: list) -> tuple:
    est = sigma(lump(counts.sum(0), blocks) / (W * TMAX))
    parts = [sigma(lump(c.sum(0), blocks) / (len(c) * TMAX)) for c in np.split(counts, 20)]
    return est, float(np.std(parts, ddof=1) / np.sqrt(20))


def main() -> int:
    res = {"python": platform.python_version(), "numpy": np.__version__, "seeds": SEEDS, "runs": []}
    ok = {"i": True, "ii": True, "iii": True, "iv": True}
    log2 = float(np.log(2.0))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        run = {"seed": seed, "dwell": {}}
        diffs = []
        for eps, n in N_VISIT.items():
            d = dwell(rng, eps, n)
            g = np.array([(d > t).mean() for t in TS])
            th = g_theory(eps, TS)
            se = np.sqrt(th * (1 - th) / n)
            mean = float(d.mean())
            diff = float(np.max(np.abs(g - np.exp(-TS / mean))))
            diffs.append(diff)
            z = float(np.max(np.abs(g - th) / se))
            run["dwell"][str(eps)] = {"n": n, "G": g.tolist(), "theory": th.tolist(),
                                      "max_z": z, "mean_s": mean, "diff_single": diff}
            if eps == 1.0:
                ok["i"] &= z <= 4
                ok["ii"] &= diff >= 0.2
        ok["iii"] &= diffs[0] > diffs[1] > diffs[2] and diffs[2] <= 0.02
        c3, c4 = ring(rng, 3), ring(rng, 4)
        ring_res = {
            "true3": batch_stat(c3, [[0], [1], [2]]),
            "two_block": batch_stat(c3, [[0], [1, 2]]),
            "true4": batch_stat(c4, [[0], [1], [2], [3]]),
            "app4": batch_stat(c4, [[0, 1], [2], [3]]),
        }
        run["ring"] = ring_res
        for key, target in (("true3", log2), ("true4", log2), ("app4", 0.75 * log2)):
            est, se = ring_res[key]
            ok["iv"] &= abs(est - target) <= 4 * se
        ok["iv"] &= ring_res["app4"][0] <= ring_res["true4"][0]
        ok["iv"] &= ring_res["two_block"][0] <= ring_res["true3"][0]
        ok["iv"] &= ring_res["two_block"][0] <= 1e-3
        res["runs"].append(run)
    res["pass"] = {k: bool(v) for k, v in ok.items()}
    out = pathlib.Path(__file__).with_name("sim_ch12_result.json")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res["pass"])
    for run in res["runs"]:
        print(run["seed"], {e: (round(v["max_z"], 2), round(v["diff_single"], 4), round(v["mean_s"], 5))
                            for e, v in run["dwell"].items()})
        print("  ", {k: (round(v[0], 5), round(v[1], 5)) for k, v in run["ring"].items()})
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
