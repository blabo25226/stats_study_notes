"""PH5 第6章の数値実験（乱数を使う）。実行: PYTHONIOENCODING=utf-8 python sim_ch06.py

この冒頭の目的・理論値・合格の基準・失敗の条件は、実行の前に書いた。

実験1（井戸型ポテンシャルの第2ビリアル係数、有限の立方体）
  u=∞ (r<1), -1 (1<=r<1.5), 0 (r>=1.5)、beta=1、一辺 L=6。
  立方体の中の2点を一様に選び、B2(V) = -(V/2) * <f> を推定する（f=exp(-beta u)-1）。
  理論値：立方体の重なりの体積の向き平均 1-1.5s+(2/pi)s^2-s^3/(4 pi) (s=r/L) を使う有限体積の式。
  乱数の種 20261601, 20261602, 20261603。各 4*10^6 組。
実験2（1次元の硬い棒、壁との接触の密度）
  N=20 本、長さ a=1、区間 L=40。棒は区間の中に全部入る。独立な連鎖200本のメトロポリス法
  （1本の棒を選び、一様に +-0.8 ずらす。重なるか壁を越えるなら捨てる）。
  出発は等間隔。1000 掃引（N回の試行=1掃引）を捨て、10000 掃引を測る。掃引ごとに記録する。
  量：左の壁とのすき間、右の壁とのすき間が h=0.1 より小さい割合を h で割った値（2つの壁の平均）。
  理論値（有限の h）：(1-(1-h/(L-Na))^N)/h。h->0 で p/(k_B T)=N/(L-Na)=1。
  SE は連鎖200本の平均の散らばりから求める。乱数の種 20261611, 20261612, 20261613。
合格の基準（実験1、2の計6個をまとめて）：
  |推定-理論| <= z*SE（z は両側確率 0.005/6 の点）かつ SE <= 0.02*|理論|。
失敗の条件（わざと外して確かめる。合否の数には入れない。種 20261620）：
  (F1) 実験2を、左に詰めた出発から、捨てる掃引なしで20掃引だけ測る。左の壁の割合が理論から大きく外れるはず。
  (F2) 実験1を L=30、10^5 組で行う。分解能の基準 SE<=0.02|理論| が落ちるはず。
"""
import time

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.stats import norm

print("numpy", np.__version__, "scipy", scipy.__version__)
Z = norm.isf(0.005 / 6 / 2)
ELL, BE, A, H = 1.5, 1.0, 1.0, 0.1


def f_mayer(r):
    return np.where(r < 1.0, -1.0, np.where(r < ELL, np.expm1(BE), 0.0))


def b2_cube_theory(L):
    def g(r, f):
        s = r / L
        return f * r * r * (1 - 1.5 * s + 2 / np.pi * s * s - s**3 / (4 * np.pi))
    I = quad(g, 0, 1, args=(-1.0,))[0] + quad(g, 1, ELL, args=(np.expm1(BE),))[0]
    return -2 * np.pi * I


def b2_cube_mc(seed, L, M, chunk=500_000):
    rng = np.random.default_rng(seed)
    s1 = s2 = 0.0
    done = 0
    while done < M:
        m = min(chunk, M - done)
        d = (rng.random((m, 3)) - rng.random((m, 3))) * L
        f = f_mayer(np.sqrt((d * d).sum(1)))
        s1 += f.sum()
        s2 += (f * f).sum()
        done += m
    mean = s1 / M
    se = np.sqrt((s2 / M - mean**2) / (M - 1))
    V = L**3
    return -V / 2 * mean, V / 2 * se


def rods(seed, N=20, L=40.0, chains=200, burn=1000, meas=10000, packed=False):
    rng = np.random.default_rng(seed)
    if packed:
        x0 = A / 2 + A * np.arange(N)
    else:
        x0 = (np.arange(N) + 0.5) * L / N
    # 両端に壁の代わりの「固定した棒」を置く（中心 -a/2 と L+a/2）
    x = np.empty((chains, N + 2))
    x[:, 0], x[:, -1] = -A / 2, L + A / 2
    x[:, 1:-1] = x0
    rows = np.arange(chains)
    left = np.zeros(chains)
    right = np.zeros(chains)
    for sweep in range(burn + meas):
        idx = rng.integers(1, N + 1, size=(N, chains))
        step = rng.uniform(-0.8, 0.8, size=(N, chains))
        for i, dx in zip(idx, step):
            new = x[rows, i] + dx
            ok = (new - x[rows, i - 1] >= A) & (x[rows, i + 1] - new >= A)
            x[rows[ok], i[ok]] = new[ok]
        if sweep >= burn:
            left += (x[:, 1] - A / 2) < H
            right += (L - A / 2 - x[:, -2]) < H
    return left / meas / H, right / meas / H


def judge(name, est, se, th):
    z = (est - th) / se
    ok = abs(z) <= Z and se <= 0.02 * abs(th)
    print(f"{name}: est={est:.5f} th={th:.5f} SE={se:.5f} z={z:+.2f} SE/th={se/abs(th):.4f} {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    t0 = time.time()
    results = []
    th1 = b2_cube_theory(6.0)
    binf = 2 * np.pi / 3 * (1 - (ELL**3 - 1) * np.expm1(BE))
    print(f"B2(L=6) theory={th1:.5f}  B2(infinite)={binf:.5f}  z_crit={Z:.3f}")
    for seed in (20261601, 20261602, 20261603):
        est, se = b2_cube_mc(seed, 6.0, 4_000_000)
        results.append(judge(f"B2 seed={seed}", est, se, th1))
    th2 = (1 - (1 - H / 20.0) ** 20) / H
    for seed in (20261611, 20261612, 20261613):
        l, r = rods(seed)
        m = (l + r) / 2
        results.append(judge(f"rods seed={seed}", m.mean(), m.std(ddof=1) / np.sqrt(m.size), th2))
    print("-- failure cases --")
    l, r = rods(20261620, burn=0, meas=20, packed=True)
    for nm, arr in (("F1 left", l), ("F1 right", r)):
        print(f"{nm}: est={arr.mean():.4f} th={th2:.4f} SE={arr.std(ddof=1)/np.sqrt(arr.size):.4f}")
    est, se = b2_cube_mc(20261620, 30.0, 100_000)
    th3 = b2_cube_theory(30.0)
    print(f"F2: est={est:.3f} th={th3:.3f} SE={se:.3f} SE/th={se/abs(th3):.3f}")
    print(f"elapsed {time.time()-t0:.1f}s")
    raise SystemExit(0 if all(results) else 1)
