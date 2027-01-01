"""SV3 第5章の数値実験：集団ハザード比の3つの極限（と2点分布）、ケンドールの tau。

実行の前に固定した設定と合否の基準（結果を見てから変えない）
  2群（治療の条件つきハザード比 r = 0.5、基準ハザード 1）。フレイルティは群と独立で
      gamma : 平均1、分散1          ig    : 平均1、分散1 の逆ガウス
      ps    : L(s)=exp(-sqrt(s))（Z = 1/(2 N^2)）  two : {0.1, 1.9} が半々
  群ごとに n = 20000、反復 R = 200、シード 20261231（SeedSequence.spawn）。
  量は区間 [u,v] = [0,0.5], [1,2], [4,8] の累積ハザードの増分の比
      {H1(v)-H1(u)} / {H0(v)-H0(u)}、H = -log(生存割合)。理論値は -log L の閉じた式。
  合格の基準（1つでも外れれば終了コード1）
      C1: 12個すべての比で |平均 - 理論値| <= 3.53 MCSE（両側 0.005/12 の正規の点）
      C2: すべての比で MCSE <= 0.01 × 理論値
      C3: ガンマの比が区間の順に増える（理論値 0.550, 0.710, 0.869）
  失敗条件（独立の仮定を外す）: ガンマで治療群の Z だけを1.5倍にし、[0,0.5] の比が
      独立の場合の理論値 0.550 から 3.53 MCSE より大きく離れることを期待する。
  ケンドールの tau: ガンマ theta=2 と正安定 alpha=0.5（理論値はともに0.5）。2000組、200反復。
      |平均-0.5| <= 2.81 MCSE×(2個の補正で 3.02) を合格とする。
"""
import sys

import numpy as np
from scipy.stats import kendalltau

SEED, N, R, r = 20261231, 20000, 200, 0.5
WIN = [(0.0, 0.5), (1.0, 2.0), (4.0, 8.0)]


def draw(name, size, rng):
    if name == "gamma":
        return rng.gamma(1.0, 1.0, size)
    if name == "ig":
        return rng.wald(1.0, 1.0, size)
    if name == "ps":
        return 1.0 / (2.0 * rng.standard_normal(size) ** 2)
    return np.where(rng.random(size) < 0.5, 0.1, 1.9)


def logS(name, s):
    if name == "gamma":
        return -np.log1p(s)
    if name == "ig":
        return 1 - np.sqrt(1 + 2 * s)
    if name == "ps":
        return -np.sqrt(s)
    return np.log(0.5 * (np.exp(-0.1 * s) + np.exp(-1.9 * s)))


def theory(name, u, v):
    H = lambda s: -logS(name, s)
    return (H(r * v) - H(r * u)) / (H(v) - H(u))


def ratios(name, rng, mult=1.0):
    out = np.empty((R, len(WIN)))
    for i in range(R):
        H = []
        for hz, m in ((1.0, 1.0), (r, mult)):
            z = draw(name, N, rng) * m
            T = rng.exponential(1.0, N) / (z * hz)
            T.sort()
            pts = np.array([p for w in WIN for p in w])
            surv = 1 - np.searchsorted(T, pts, side="right") / N
            h = -np.log(surv)
            H.append(h[1::2] - h[0::2])
        out[i] = H[1] / H[0]
    return out


streams = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(7)]
ok = True
print("numpy", np.__version__, "python", sys.version.split()[0])
for k, name in enumerate(["gamma", "ig", "ps", "two"]):
    x = ratios(name, streams[k])
    mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(R)
    for j, (u, v) in enumerate(WIN):
        th = theory(name, u, v)
        c1, c2 = abs(mean[j] - th) <= 3.53 * se[j], se[j] <= 0.01 * th
        ok &= bool(c1 and c2)
        print(f"{name:5s} [{u},{v}] est={mean[j]:.4f} se={se[j]:.4f} theory={th:.4f} C1={c1} C2={c2}")
    if name == "gamma":
        c3 = bool(np.all(np.diff(mean) > 0))
        ok &= c3
        print("C3", c3)

x = ratios("gamma", streams[4], mult=1.5)
mean, se = x.mean(0)[0], x.std(0, ddof=1)[0] / np.sqrt(R)
print(f"failure case [0,0.5]: {mean:.4f} se={se:.4f} indep-theory={theory('gamma', 0, 0.5):.4f}",
      "differs:", bool(abs(mean - theory("gamma", 0, 0.5)) > 3.53 * se))


def tau_reps(kind, rng):
    out = np.empty(R)
    for i in range(R):
        if kind == "gamma":
            z = rng.gamma(0.5, 2.0, 2000)
        else:
            z = 1.0 / (2.0 * rng.standard_normal(2000) ** 2)
        T1, T2 = rng.exponential(1.0, 2000) / z, rng.exponential(1.0, 2000) / z
        out[i] = kendalltau(T1, T2).statistic
    return out


for k, kind in enumerate(["gamma", "ps"]):
    t = tau_reps(kind, streams[5 + k])
    m, se = t.mean(), t.std(ddof=1) / np.sqrt(R)
    c = abs(m - 0.5) <= 3.02 * se
    ok &= bool(c)
    print(f"tau {kind}: {m:.4f} se={se:.4f} pass={c}")

print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
