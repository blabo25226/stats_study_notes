"""第6章の乱数の実験：一方向の流れの比（命題「一方向の流れの比」の格子版）。

実行前に固定した内容
  模型    格子の区間 M=20。粒は 1 歩ごとに右へ確率 p=1/(1+exp(-Delta))、左へ 1-p。
          Delta = z(psi(0)-psi(d))/M（一様な電場）。z=+1、V=-70 mV、T=310.15 K なので
          z(psi(0)-psi(d)) = V/V_T。
  量      a = 位置1から出た粒が位置Mに達する（外へ抜ける）割合。
          b = 位置M-1から出た粒が位置0に達する（中へ抜ける）割合。
          理論（破産の確率）：r=(1-p)/p として a = (1-r)/(1-r^M)、
          b = (1-1/r)/(1-r^-M)、したがって a/b = exp((M-1)Delta)。
  注意    隣り合う端（位置0と位置1の間の1歩目）を入れた全体の比は exp(M Delta) になる。
          中の端の粒が位置1へ出る確率 p、外の端の粒が位置M-1へ出る確率 1-p の比が exp(Delta)。
  反復    各方向 200000 回。独立なシード 11, 12, 13。
  合格    |log(a_hat/b_hat) - (M-1)Delta| <= 3 SE（SE は二項分布のデルタ法）。
  失敗    3 シードのどれかが基準を超えたら非0で終了。
"""
import sys
import numpy as np

M, N = 20, 200_000
VT = 1.380649e-23 * 310.15 / 1.602176634e-19
Delta = (-0.070 / VT) / M
p = 1.0 / (1.0 + np.exp(-Delta))


def hit_fraction(rng, start, target):
    x = np.full(N, start)
    alive = np.arange(N)
    hit = 0
    while alive.size:
        step = np.where(rng.random(alive.size) < p, 1, -1)
        x[alive] += step
        xa = x[alive]
        hit += int(np.count_nonzero(xa == target))
        alive = alive[(xa > 0) & (xa < M)]
    return hit / N


def main():
    theory = (M - 1) * Delta
    ok = True
    print(f"z(psi0-psid)={M*Delta:.4f}  theory log(a/b)={theory:.4f}")
    for seed in (11, 12, 13):
        rng = np.random.default_rng(seed)
        a = hit_fraction(rng, 1, M)
        b = hit_fraction(rng, M - 1, 0)
        est = np.log(a / b)
        se = np.sqrt((1 - a) / (a * N) + (1 - b) / (b * N))
        good = abs(est - theory) <= 3 * se
        ok &= bool(good)
        print(f"seed {seed}: a={a:.5f} b={b:.5f} log(a/b)={est:.4f} SE={se:.4f} "
              f"z={(est-theory)/se:+.2f} {'OK' if good else 'NG'}  full ratio log={est+Delta:.4f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
