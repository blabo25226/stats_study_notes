"""第10章 演習10.12：母数が分岐点を横切るときの、枝の選ばれ方（乱数を使う実験）。

    dX = (h + kappa t X - X^3) dt + sigma dW（伊藤型、X(-T0)=0）
    線形化による予想：P(X>0) = Phi( sqrt(2) h (pi/kappa)^{1/4} / sigma )

使い方: python verify/sim_ch10.py    （約1分。基準を満たさなければ非0で終了）

設定と合否の基準（実行の前に決めて固定した）
  シード          20261224, 20261225, 20261226（各シードで独立に1回ずつ）
  反復数          1シードあたり 20000 経路（計 60000）
  時間            t = -4/sqrt(kappa) から 5/sqrt(kappa) まで、刻み dt = 0.002/sqrt(kappa)
                  （オイラー・丸山法、4500 段）
  組              kappa = 0.4, 0.1, 0.025 と、z = sqrt(2) h (pi/kappa)^{1/4}/sigma = 0, 0.5, 1（h を z から決める）、
                  sigma = 0.01。
  標準誤差        sqrt(p(1-p)/60000)（p は予想の値。最大 0.0020）
  合格            9組すべてで |推定値 - 予想| <= 4 標準誤差。
                  各シードごとの推定値（標準誤差は最大 0.0035）も、4 標準誤差以内。
  失敗すると予想する組
                  sigma = 0.6、kappa = 0.1、z = 1 では、線形化が使えない（雑音の揺らぎが X^3 で抑えられる大きさになる）。
                  予想との差が 4 標準誤差を超えることを確かめる。
"""
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEEDS = (20261224, 20261225, 20261226)
N, SIG = 20000, 0.01
KAPPAS, ZS = (0.4, 0.1, 0.025), (0.0, 0.5, 1.0)
# 演習10.12 の解答に載せた値（cases と同じ順。最後は、線形化が使えない組）。シードを固定しているので再現する
TABLE = ("0.5022", "0.6938", "0.8416", "0.4975", "0.6926", "0.8431", "0.4962", "0.6913", "0.8400", "0.8182")
THEORY = {0.0: "0.5000", 0.5: "0.6915", 1.0: "0.8413"}


def printed(val, text):
    """解答に載せた値と、最後の桁の丸めの範囲で一致する"""
    d = len(text.split(".")[1])
    assert abs(val - float(text)) <= 0.500001 * 10.0**-d, (val, text)


def Phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def run(job):
    seed, idx, kappa, z, sig = job
    rng = np.random.default_rng([seed, idx])
    h = z * sig / (math.sqrt(2) * (math.pi / kappa) ** 0.25)
    rk = math.sqrt(kappa)
    dt = 0.002 / rk
    x = np.zeros(N)
    sd = sig * math.sqrt(dt)
    for i in range(4500):
        t = -4 / rk + i * dt
        x += (h + kappa * t * x - x**3) * dt + sd * rng.standard_normal(N)
    return (idx, seed, float(np.mean(x > 0)), h)


def main():
    t0 = time.time()
    cases = [(k, z, SIG) for k in KAPPAS for z in ZS] + [(0.1, 1.0, 0.6)]
    jobs = [(s, i, *c) for i, c in enumerate(cases) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        res = list(ex.map(run, jobs))
    ok = True
    print("python", platform.python_version(), "numpy", np.__version__)
    devs, ses = [], []
    for i, (k, z, sg) in enumerate(cases):
        r = [q for q in res if q[0] == i]
        ps = np.array([q[2] for q in r])
        p = Phi(z)
        se1 = math.sqrt(p * (1 - p) / N)
        se = se1 / math.sqrt(len(SEEDS))
        dev = (ps.mean() - p) / se
        if sg == SIG:
            good = abs(dev) <= 4 and np.all(np.abs(ps - p) <= 4 * se1)
        else:
            good = abs(dev) > 4
        ok &= bool(good)
        printed(ps.mean(), TABLE[i]); printed(p, THEORY[z])
        devs.append(dev); ses.append(se)
        print(f"kappa={k:<6} sigma={sg:<5} z={z:<4} h={r[0][3]:.6f} theory={p:.4f} est={ps.mean():.4f} "
              f"seeds={np.round(ps, 4)} dev={dev:+.2f} SE {'pass' if good else 'FAIL'}")
    printed(max(abs(t) for t in devs[:9]), "1.9")  # 9組での差の最大
    printed(min(ses), "0.0015"); printed(max(ses), "0.0020")
    assert -16 < devs[9] < -15  # 「約15倍」
    k, z, sg = cases[9]
    h = z * sg / (math.sqrt(2) * (math.pi / k) ** 0.25)
    printed(sg / math.sqrt(k), "1.9"); printed(h / k**0.75, "1.0")
    assert abs(h / k**0.75 - z / (math.sqrt(2) * math.pi**0.25) * sg / math.sqrt(k)) < 1e-12
    print("printed values ok")
    print(f"time {time.time()-t0:.0f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
