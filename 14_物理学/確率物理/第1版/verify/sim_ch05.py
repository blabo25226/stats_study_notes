"""第5章の数値実験。

以下の目的、理論値、合否の基準、失敗条件は、実行して結果を見る前に書いた。

実験A（光の罠の較正）
  kappa=1e-6 N/m、gamma=9.42e-9 kg/s、k_BT=4.14e-21 J。位置を間隔 5 ms で
  厳密なガウス推移（AR(1)）から作る。長さ1sの区間200本の周期図を平均し、
  その「有限の区間の期待値」の式を当てはめて D と theta を推定する
  （kappa=k_BT theta/D、gamma=k_BT/D）。1組は記録100本、シードは 5101, 5102, 5103。
  A1: kappa の推定の平均が真値から 3 SE 以内で、SE/真値 <= 0.02。
  A2: gamma の推定の平均が真値から 3 SE 以内で、SE/真値 <= 0.02。
  A3: 分散から求める kappa（等分配）の平均が真値から 3 SE 以内。
  A4（失敗条件1）: 折り返しを無視してローレンツ型を当てはめると偏る。偏った先の
      予測値（雑音のない期待値に同じ当てはめをした値）から 3 SE 以内で、
      予測値が真値から 5% 以上ずれる。
  A5（失敗条件2）: 位置に標準偏差 10 nm の白色の読み取り誤差を足す。分散の方法は
      s^2/(s^2+(10nm)^2) 倍に偏る（予測値から 3 SE 以内）。誤差の平らな成分を
      入れた当てはめの kappa は真値から 3 SE 以内。
実験B（環の上の非平衡の定常状態。k_BT=gamma=1、U=2 cos x、F=1.5）
  omega=2 で、速度の揺れのスペクトル C(omega) と、応答の実部の 2 倍
  2 Re R(omega) を、軌道 4000 本（長さ 20 pi、刻み 0.004）で測る。応答は同じ
  雑音を使い +-0.2 cos(omega t) の力を足した差。理論値は ring_ch05.py の行列。
  B1: 2つとも理論値から 3 SE 以内で、SE/理論値 <= 0.03。
実験C（二重井戸で、応答を揺れの力との相関で測る。定理の平衡でない出発）
  dX=(X-X^3)dt+sqrt(2)dW、X_0=1。時刻 t=1 の E[X_t] の、一定の力に対する微分を、
  (a) 力 +-0.05 を足した差（同じ雑音）と、(b) 力のない軌道の E[X_t M_t]
  （M_t=W_t/sqrt(2)）で測る。軌道 2x10^5 本、刻み 0.002、シード3個。
  C1: (a) と (b) の差が 3 SE（差の SE）以内で、SE(b)/値 <= 0.02。
失敗条件: どれかが基準を満たさなければ非0で終わる。シードは変えない。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import optimize, signal

from ring_ch05 import Ring

SEEDS = [5101, 5102, 5103]
kT, gam, kap = 4.14e-21, 9.42e-9, 1.0e-6
th, D, s2 = kap / gam, kT / gam, kT / kap
DT, NS, MS, REC = 0.005, 200, 200, 100
K = np.arange(1, NS // 2)                 # 周波数 1..99 Hz
F = K / (NS * DT)
J = np.arange(-(NS - 1), NS)
COS = (1 - np.abs(J) / NS)[None, :] * np.cos(2 * np.pi * np.outer(K, J) / NS)
NOISE = 10e-9


def model_exact(p, floor=False):
    D_, th_ = np.exp(p[0]), np.exp(p[1])
    S = 2 * DT * (COS @ (D_ / th_ * np.exp(-th_ * DT * np.abs(J))))
    if floor:
        S = S + 2 * DT * np.exp(p[2])
    return S


def model_lorentz(p):
    D_, th_ = np.exp(p[0]), np.exp(p[1])
    return D_ / (np.pi**2 * ((th_ / (2 * np.pi)) ** 2 + F**2))


def fit(P, model, p0):
    def nll(p):
        S = model(p)
        return np.sum(np.log(S) + P / S)

    r = optimize.minimize(nll, p0, method="Nelder-Mead",
                          options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000, "maxfev": 4000})
    return r.x


def start(x2, floor=False):
    th0 = 2 * np.pi * 8.0
    p = [np.log(x2 * th0), np.log(th0)]
    if floor:
        p.append(np.log(x2 * 0.01))
    return np.array(p)


def exp_a(seed):
    rng = np.random.default_rng(seed)
    a = np.exp(-th * DT)
    N = NS * MS
    res = {k: [] for k in ("kap", "gam", "eq", "naive", "eq_n", "floor")}
    for i in range(REC):
        e = rng.standard_normal(N) * np.sqrt(s2 * (1 - a * a))
        e[0] = rng.standard_normal() * np.sqrt(s2)
        x = signal.lfilter([1.0], [1.0, -a], e)
        P = (2 * DT / NS * np.abs(np.fft.rfft(x.reshape(MS, NS), axis=1)) ** 2).mean(0)[K]
        x2 = np.mean(x**2)
        p = fit(P, model_exact, start(x2))
        if i == 0:                        # 出発点を変えても同じ最小点か
            q = fit(P, model_exact, p + np.array([1.5, -1.5]))
            assert np.allclose(p, q, atol=1e-4), (p, q)
        res["gam"].append(kT / np.exp(p[0]))
        res["kap"].append(kT * np.exp(p[1] - p[0]))
        res["eq"].append(kT / x2)
        p = fit(P, model_lorentz, start(x2))
        res["naive"].append(kT * np.exp(p[1] - p[0]))
        y = x + NOISE * rng.standard_normal(N)
        Py = (2 * DT / NS * np.abs(np.fft.rfft(y.reshape(MS, NS), axis=1)) ** 2).mean(0)[K]
        y2 = np.mean(y**2)
        res["eq_n"].append(kT / y2)
        p = fit(Py, lambda q: model_exact(q, True), start(y2, True))
        res["floor"].append(kT * np.exp(p[1] - p[0]))
    return {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(REC)) for k, v in res.items()}


W, FF, U0 = 2.0, 1.5, 2.0


def exp_b(seed):
    rng = np.random.default_rng(seed)
    n, h, eps = 4000, 0.004, 0.2
    nper = 20
    T = nper * 2 * np.pi / W
    steps = int(round(T / h))
    h = T / steps
    ring = Ring(FF, U0)
    # 定常分布から出発するため、時間 10 だけ助走
    x = rng.uniform(0, 2 * np.pi, n)
    for _ in range(int(10 / h)):
        x += (FF + U0 * np.sin(x)) * h + np.sqrt(2 * h) * rng.standard_normal(n)
    xp, xm = x.copy(), x.copy()
    V = np.zeros(n, complex)
    R = np.zeros(n)
    for k in range(steps):
        t = k * h
        dW = np.sqrt(2 * h) * rng.standard_normal(n)
        dx = (FF + U0 * np.sin(x)) * h + dW
        V += np.exp(1j * W * t) * (dx - ring.vs * h)
        dp = (FF + eps * np.cos(W * t) + U0 * np.sin(xp)) * h + dW
        dm = (FF - eps * np.cos(W * t) + U0 * np.sin(xm)) * h + dW
        R += np.cos(W * t) * (dp - dm)
        x += dx
        xp += dp
        xm += dm
    C = np.abs(V) ** 2 / T
    R2 = 2 * R / (eps * T)          # 2 Re R = (2/(eps T)) ∫ (v+ - v-) cos
    return {"C": (C.mean(), C.std(ddof=1) / np.sqrt(n)), "R": (R2.mean(), R2.std(ddof=1) / np.sqrt(n))}


def exp_c(seed):
    rng = np.random.default_rng(seed)
    n, h, eps = 200000, 0.002, 0.05
    x = np.ones(n)
    xp, xm = x.copy(), x.copy()
    Wt = np.zeros(n)
    for _ in range(500):
        dB = np.sqrt(h) * rng.standard_normal(n)
        x += (x - x**3) * h + np.sqrt(2) * dB
        xp += (xp - xp**3 + eps) * h + np.sqrt(2) * dB
        xm += (xm - xm**3 - eps) * h + np.sqrt(2) * dB
        Wt += dB
    a = (xp - xm) / (2 * eps)
    b = x * Wt / np.sqrt(2)
    se = lambda v: v.std(ddof=1) / np.sqrt(n)
    return {"a": (a.mean(), se(a)), "b": (b.mean(), se(b)), "d": (np.mean(a - b), se(a - b))}


def main():
    ok = True

    def judge(cond, name):
        nonlocal ok
        print(("合格 " if cond else "不合格 ") + name)
        ok &= bool(cond)

    # 失敗条件の予測値（乱数を使わない）
    E = model_exact([np.log(D), np.log(th)])
    pn = fit(E, model_lorentz, start(s2))
    pred_naive = kT * np.exp(pn[1] - pn[0])
    pred_eqn = kT / (s2 + NOISE**2)
    print(f"予測: naive/kappa={pred_naive / kap:.4f}  eq_noise/kappa={pred_eqn / kap:.4f}")
    with ProcessPoolExecutor(max_workers=6) as ex:
        ra = list(ex.map(exp_a, SEEDS))
        rb = list(ex.map(exp_b, SEEDS))
        rc = list(ex.map(exp_c, SEEDS))
    ring = Ring(FF, U0)
    C_th, R_th = ring.spectra(W)
    print(f"理論 C(2)={C_th:.4f}  2ReR(2)={R_th:.4f}")
    for seed, r in zip(SEEDS, ra):
        print(f"seed {seed} A: " + "  ".join(
            f"{k}={v / (gam if k == 'gam' else kap):.5f}+-{s / (gam if k == 'gam' else kap):.5f}"
            for k, (v, s) in r.items()))
        for key, ref, name in (("kap", kap, "A1"), ("gam", gam, "A2")):
            v, s = r[key]
            judge(abs(v - ref) <= 3 * s and s / ref <= 0.02, f"{name} {seed}")
        judge(abs(r["eq"][0] - kap) <= 3 * r["eq"][1], f"A3 {seed}")
        judge(abs(r["naive"][0] - pred_naive) <= 3 * r["naive"][1] and abs(pred_naive / kap - 1) >= 0.05,
              f"A4 {seed}")
        judge(abs(r["eq_n"][0] - pred_eqn) <= 3 * r["eq_n"][1], f"A5a {seed}")
        judge(abs(r["floor"][0] - kap) <= 3 * r["floor"][1], f"A5b {seed}")
    for seed, r in zip(SEEDS, rb):
        print(f"seed {seed} B: " + "  ".join(f"{k}={v:.4f}+-{s:.4f}" for k, (v, s) in r.items()))
        for key, ref in (("C", C_th), ("R", R_th)):
            v, s = r[key]
            judge(abs(v - ref) <= 3 * s and s / ref <= 0.03, f"B1 {key} {seed}")
    for seed, r in zip(SEEDS, rc):
        print(f"seed {seed} C: " + "  ".join(f"{k}={v:.5f}+-{s:.5f}" for k, (v, s) in r.items()))
        judge(abs(r["d"][0]) <= 3 * r["d"][1] and r["b"][1] / abs(r["b"][0]) <= 0.02, f"C1 {seed}")
    print("すべて合格" if ok else "不合格あり")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
