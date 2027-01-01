"""SV3 第1章の数値実験。理論値・基準・失敗の条件・シードは、実行の前にここに書いて固定した。

設定  原因別ハザードは定数 l1=0.1, l2。打ち切り C は (0,10) の一様分布で (T,J) と独立。
      1回の標本は n=1000、反復 R=4000。評価時点 t=5。シードは 20261231（SeedSequence で系列を分ける）。
基準  (S1) F1 の推定値の平均と理論値 l1/l (1-exp(-l t)) の差が 3 MCSE 以内（l2=0.05, 0.2, 0.5）。
      (S2) 1-KM（他原因を打ち切り扱い）の平均と 1-exp(-l1 t) の差が 3 MCSE 以内（同上）。
      (S3) l2=0.2 で n×(F1 の推定値の分散) と漸近分散 0.24913 の差が 3 MCSE 以内
           （MCSE は v*sqrt(2/(R-1))）。
      (S4) l2=0.2 で n×(分散推定量の平均) と 0.24913 の相対差が 3% 未満。
      (S5) l2=0 では、すべての反復で二つの推定値の差が 1e-12 以下。
      (S6) ガンマ・フレイルティ（theta=2）の従属した潜在時間で、P(T<=5, J=1) の割合が 0.25897、
           P(U1<=5) の割合が 0.63144 と、それぞれ 3 MCSE 以内（N=1,000,000）。
失敗  どれか1つでも外れたら非0で終わる。
"""
import math
import sys

import numpy as np

SEED = 20261231
N, R, T0, L1, CMAX = 1000, 4000, 5.0, 0.1, 10.0
V_ASYM = 0.24913


def one_batch(rng, l2, r):
    lam = L1 + l2
    T = rng.exponential(1 / lam, (r, N))
    J = np.where(rng.random((r, N)) < L1 / lam, 1, 2)
    C = rng.uniform(0, CMAX, (r, N))
    X = np.minimum(T, C)
    E = np.where(T <= C, J, 0)
    o = np.argsort(X, axis=1)
    X = np.take_along_axis(X, o, 1)
    E = np.take_along_axis(E, o, 1)
    Y = N - np.arange(N)                       # 連続分布なので同時刻はない
    use = X <= T0
    d1 = (E == 1) & use
    dall = (E != 0) & use
    S = np.cumprod(1 - dall / Y, axis=1)
    Sm = np.concatenate([np.ones((r, 1)), S[:, :-1]], axis=1)
    F1 = np.cumsum(Sm * d1 / Y, axis=1)
    km = np.cumprod(1 - d1 / Y, axis=1)[:, -1]
    Ft = F1[:, -1]
    Rm = Ft[:, None] - F1
    Yf = Y.astype(float)
    safe = np.where(Yf > 1, Yf * (Yf - 1), 1.0)
    d2 = dall & ~d1
    V = (Rm ** 2 * dall / safe * (Yf > 1)
         + Sm ** 2 * d1 * (Yf - 1) / Yf ** 3
         - 2 * Sm * Rm * d1 / Yf ** 2).sum(axis=1)
    del d2
    return Ft, 1 - km, V


def run(rng, l2):
    out = [one_batch(rng, l2, 500) for _ in range(R // 500)]
    return [np.concatenate(z) for z in zip(*out)]


def main():
    fails = []

    def check(name, ok, msg):
        print(("OK  " if ok else "NG  ") + name + "  " + msg)
        if not ok:
            fails.append(name)

    seqs = np.random.SeedSequence(SEED).spawn(5)
    for l2, ss in zip((0.05, 0.2, 0.5, 0.0), seqs[:4]):
        aj, km, V = run(np.random.default_rng(ss), l2)
        lam = L1 + l2
        th_f = L1 / lam * (1 - math.exp(-lam * T0))
        th_k = 1 - math.exp(-L1 * T0)
        for nm, x, th in (("S1", aj, th_f), ("S2", km, th_k)):
            mc = x.std(ddof=1) / math.sqrt(R)
            check(f"{nm} l2={l2}", abs(x.mean() - th) <= 3 * mc,
                  f"mean={x.mean():.5f} theory={th:.5f} MCSE={mc:.5f}")
        if l2 == 0.2:
            v = N * aj.var(ddof=1)
            mc = V_ASYM * math.sqrt(2 / (R - 1))
            check("S3", abs(v - V_ASYM) <= 3 * mc, f"n*var={v:.5f} asym={V_ASYM} MCSE={mc:.5f}")
            check("S4", abs(N * V.mean() / V_ASYM - 1) < 0.03, f"n*mean(Vhat)={N * V.mean():.5f}")
        if l2 == 0.0:
            m = np.abs(aj - km).max()
            check("S5", m <= 1e-12, f"max|diff|={m:.2e}")

    rng = np.random.default_rng(seqs[4])
    M, theta, l2 = 1_000_000, 2.0, 0.2
    lam = L1 + l2
    Z = rng.gamma(1 / theta, theta, M)

    def latent(rate):
        # P(U > t | Z) = exp(-Z H(t)),  H(t) = (rate/lam)(exp(theta lam t)-1)/theta
        e = rng.exponential(1.0, M)
        with np.errstate(divide="ignore"):
            target = e / Z
        return np.log1p(theta * lam / rate * target) / (theta * lam)

    U1, U2 = latent(L1), latent(l2)
    for name, x, th in (("S6 観測", ((U1 < U2) & (U1 <= T0)).mean(), 0.25897),
                        ("S6 周辺", (U1 <= T0).mean(), 0.63144)):
        mc = math.sqrt(th * (1 - th) / M)
        check(name, abs(x - th) <= 3 * mc, f"est={x:.5f} theory={th} MCSE={mc:.5f}")
    print("失敗:", fails if fails else "なし")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
