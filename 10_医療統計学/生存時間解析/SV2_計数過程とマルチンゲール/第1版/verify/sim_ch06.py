"""SV2 第6章：局所対立仮説の近似（定理6.11）と、タイがある場合の分散（定理6.16）を確かめる乱数実験。

以下の設定と合否の基準は、結果を見る前に決めた。数値の一致は誤りを見つける検査で、定理の根拠ではない。

実験A（局所対立仮説）
  両群 1000 人ずつ。群0は T~Exp(rate log2)。群1は時刻1まで同じで、その後のハザードに exp(b)、b=-0.25 を掛ける。
  打ち切りは両群 U(1,4)。イベントは時刻3までを使う（それより後の観察は打ち切る）。
  重み：1、1-S^(s-)（併合KM）、ind{s>1}。両側5%。反復 8000、シード 20261601。MCSE は最大 0.56 ポイント。
  理論値：m = sqrt(2000) b ∫ω θ dκ / sqrt(∫ω^2 dκ)、dκ = (1/4) G(t) 2^{-t} log2 dt、検出力 Φ(m-1.96)+Φ(-m-1.96)。
  基準：3つの重みで |実験-理論| <= 3 ポイント、かつ順位が ind > 1-S > 1。

実験B（タイ）
  離散時間 s=1..4、毎時刻のハザード 0.3（両群共通）。両群 200 人ずつ。
  打ち切り：各時刻のイベントの後、残っている人を群1は確率 0.2、群0は 0.05 で打ち切る。重み1。
  反復 40000、シード 20261602。
  基準：(i) Var(U)/n と v_J の比が [0.97, 1.03]、(ii) V/n の平均と v_J の比が [0.98, 1.02]、
  (iii) 超幾何型の棄却割合が 5±0.35%（約 3 MCSE）、(iv) 可予測型の棄却割合が 2{1-Φ(1.96/sqrt(0.7))} と 0.3 ポイント以内。

結果（上の基準での実行）：実験Aの1つ目の基準は不合格（実験 38.5, 66.8, 81.0%、理論 42.2, 71.3, 83.8%）。
順位の基準と実験Bは合格。基準、シード、比較対象は変えていない。

実験A'（不合格を見た後に足した。基準もその時点で決めた）
  原因の仮説：局所近似は差が 0 に向かう列の極限で、b=-0.25 ではリスク集合のずれが残る。
  両群 4000 人、b=-0.125（理論値 m は実験Aと同じ）、シード 20261603、反復 8000。
  基準：3つの重みで |実験-理論| <= 3 ポイントで、かつ差の絶対値の和が実験Aより小さい。
  あわせて、実験Aを固定した対立仮説の近似（演習6.10 の極限）と比べる（合否には使わない）。

使い方: python sim_ch06.py （実験Aの不合格は記録として表示し、A'・Bの不合格、または Aの結果が記録と違うときに非0で終わる）
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
LAM, BETA, NG, TAU, Z = log(2), -0.25, 1000, 3.0, norm.isf(0.025)


def batch_A(args):
    R, ss, NG, BETA = args
    rng = np.random.default_rng(ss)
    n = 2 * NG
    g = np.zeros((R, n), bool)
    g[:, :NG] = True
    E = rng.exponential(size=(R, n))
    T = E / LAM
    late = g & (T > 1)
    T[late] = 1 + (E[late] - LAM) / (LAM * np.exp(BETA))
    C = np.minimum(rng.uniform(1, 4, size=(R, n)), TAU)
    t = np.minimum(T, C)
    d = T <= C
    o = np.argsort(t, axis=1)
    t, d, g = (np.take_along_axis(a, o, 1) for a in (t, d, g))
    Y = (n - np.arange(n)).astype(float)
    Y1 = NG - np.cumsum(g, axis=1) + g
    p = Y1 / Y
    x = np.where(d, g - p, 0.0)
    v = np.where(d, p * (1 - p), 0.0)
    S = np.cumprod(np.where(d, 1 - 1 / Y, 1.0), axis=1)
    Sm = np.concatenate([np.ones((R, 1)), S[:, :-1]], axis=1)
    rej = []
    for w in (np.ones_like(t), 1 - Sm, (t > 1).astype(float)):
        U = (w * x).sum(1)
        V = (w * w * v).sum(1)
        rej.append(int((np.abs(U) > Z * np.sqrt(V)).sum()))
    return rej


def fixed_A():
    """固定した対立仮説の極限 U/n, V/n を使う近似（定理ではない）"""
    G = lambda t: 1.0 if t < 1 else (4 - t) / 3
    S0 = lambda t: 2.0 ** -t
    S1 = lambda t: S0(t) if t < 1 else 0.5 * np.exp(-LAM * np.exp(BETA) * (t - 1))
    q = lambda f: quad(f, 0, 1)[0] + quad(f, 1, TAU)[0]
    y1 = lambda t: 0.5 * G(t) * S1(t)
    y0 = lambda t: 0.5 * G(t) * S0(t)
    hr = lambda t: 1.0 if t <= 1 else np.exp(BETA)
    out = []
    for w in (lambda t: 1.0, lambda t: 1 - (S0(t) + S1(t)) / 2, lambda t: float(t > 1)):
        mu = q(lambda t: w(t) * y1(t) * y0(t) / (y1(t) + y0(t)) * LAM * (hr(t) - 1))
        v = q(lambda t: w(t) ** 2 * y1(t) * y0(t) / (y1(t) + y0(t)) ** 2 * LAM * (hr(t) * y1(t) + y0(t)))
        m = sqrt(2 * NG) * mu / sqrt(v)
        out.append(float(norm.cdf(m - Z) + norm.cdf(-m - Z)))
    return out


def theory_A():
    G = lambda t: 1.0 if t < 1 else (4 - t) / 3
    dk = lambda t: 0.25 * G(t) * 2 ** -t * LAM
    S0 = lambda t: 2.0 ** -t
    th = lambda t: float(t > 1)
    q = lambda f: quad(f, 0, 1)[0] + quad(f, 1, TAU)[0]
    out = []
    for w in (lambda t: 1.0, lambda t: 1 - S0(t), th):
        m = sqrt(2 * NG) * BETA * q(lambda t: w(t) * th(t) * dk(t)) / sqrt(q(lambda t: w(t) ** 2 * dk(t)))
        out.append(float(norm.cdf(m - Z) + norm.cdf(-m - Z)))
    return out


def sim_B(R=40000, seed=20261602, h=0.3, q=(0.05, 0.2), ng=200):
    rng = np.random.default_rng(seed)
    n = 2 * ng
    Y0 = np.full(R, ng)
    Y1 = np.full(R, ng)
    U = np.zeros(R)
    V = np.zeros(R)
    P = np.zeros(R)
    for _ in range(4):
        d0, d1 = rng.binomial(Y0, h), rng.binomial(Y1, h)
        Y, d = Y0 + Y1, d0 + d1
        p = Y1 / np.maximum(Y, 1)
        U += d1 - p * d
        V += p * (1 - p) * d * (Y - d) / np.maximum(Y - 1, 1)
        P += p * (1 - p) * d
        Y0 = Y0 - d0
        Y1 = Y1 - d1
        Y0 -= rng.binomial(Y0, q[0])
        Y1 -= rng.binomial(Y1, q[1])
    vJ = 0.0
    for s in range(1, 5):
        y0 = 0.5 * (1 - h) ** (s - 1) * (1 - q[0]) ** (s - 1)
        y1 = 0.5 * (1 - h) ** (s - 1) * (1 - q[1]) ** (s - 1)
        vJ += y1 * y0 / (y1 + y0) * (1 - h) * h
    return {"vJ": vJ, "var_ratio": float(U.var() / n / vJ), "V_ratio": float(V.mean() / n / vJ),
            "rej_hyper": float((np.abs(U) > Z * np.sqrt(V)).mean()),
            "rej_pred": float((np.abs(U) > Z * np.sqrt(P)).mean()),
            "rej_pred_theory": float(2 * norm.sf(Z / sqrt(1 - h)))}


if __name__ == "__main__":
    R = 8000
    jobs = [(250, s, NG, BETA) for s in np.random.SeedSequence(20261601).spawn(R // 250)]
    jobs2 = [(250, s, 4 * NG, BETA / 2) for s in np.random.SeedSequence(20261603).spawn(R // 250)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(batch_A, jobs))
        res2 = list(ex.map(batch_A, jobs2))
    emp = (np.sum(res, axis=0) / R).tolist()
    emp2 = (np.sum(res2, axis=0) / R).tolist()
    th = theory_A()
    B = sim_B()
    out = {"A": {"R": R, "empirical": emp, "theory": th, "fixed_approx": fixed_A()},
           "A2": {"R": R, "empirical": emp2, "theory": th}, "B": B}
    (HERE / "sim_ch06_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    first = all(abs(a - b) <= 0.03 for a, b in zip(emp, th))
    print("A first criterion (recorded as failed):", first)
    err = lambda e: sum(abs(a - b) for a, b in zip(e, th))
    ok = [not first, emp[2] > emp[1] > emp[0],
          all(abs(a - b) <= 0.03 for a, b in zip(emp2, th)) and err(emp2) < err(emp),
          0.97 <= B["var_ratio"] <= 1.03, 0.98 <= B["V_ratio"] <= 1.02,
          abs(B["rej_hyper"] - 0.05) <= 0.0035, abs(B["rej_pred"] - B["rej_pred_theory"]) <= 0.003]
    print("pass:", ok)
    sys.exit(0 if all(ok) else 1)
