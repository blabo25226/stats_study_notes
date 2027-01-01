"""第7章の乱数の実験：通り道のゆらぎと滞在時間。

実行前に固定した内容
  (A) 分散：通り道 N=100 本、i=1.5、p=0.2, 0.35, 0.65, 0.8 の4通り、反復 R=100000 回。
      模型1 独立で同じ p           理論 i*m - m^2/N（m=iNp）
      模型2 全部が同じ開閉         理論 i^2 N^2 p(1-p)
      模型3 半分は p、半分は p/2   理論 i*m - m^2/N_eff（N_eff=(sum c)^2/sum c^2=90）
      推定量は標本分散、SE = sqrt((mu4 - s^4)/R)（mu4 は標本の4次中心モーメント）。
  (B) 閉じた状態2つの閉の時間の平均：a=0.1, b=1, c=2 /ms、理論 (a+b)/(ac)、100000 回。
  (C) 短い閉じを見落とした開き時間の平均：alpha=10, beta=1 /ms, tau_d=0.2 ms、
      理論 e^{alpha tau}/beta + (e^{alpha tau}-1)/alpha - tau、100000 回。
  乱数  シード 11, 12, 13 を SeedSequence で分ける。
  合格  36 個の分散と 6 個の平均のすべてで |推定 - 理論| <= 3.8 SE、かつ SE <= 0.02*理論。
  失敗  どれか1つが基準を超えたら非0で終了。
"""
import sys

import numpy as np

R, N, I1 = 100_000, 100, 1.5


def check(label, est, se, th, bad, zs):
    z = (est - th) / se
    zs.append(abs(z))
    if abs(z) > 3.8 or se > 0.02 * th:
        bad.append((label, est, se, th))


def var_check(label, cur, th, bad, zs):
    d = cur - cur.mean()
    s2 = d.var(ddof=1)
    se = np.sqrt((np.mean(d**4) - s2**2) / len(cur))
    check(label, s2, se, th, bad, zs)


def dwell(rng, a=0.1, b=1.0, c=2.0, n=R):
    state = np.full(n, 2)
    t = np.zeros(n)
    alive = np.arange(n)
    while alive.size:
        s = state[alive]
        out = np.where(s == 1, a, b + c)
        t[alive] += rng.exponential(1.0, alive.size) / out
        u = rng.random(alive.size)
        new = np.where(s == 1, 2, np.where(u < b / (b + c), 1, 0))
        state[alive] = new
        alive = alive[new != 0]
    return t


def missed(rng, al=10.0, be=1.0, td=0.2, n=R):
    t = rng.exponential(1 / be, n)
    alive = np.arange(n)
    while alive.size:
        c = rng.exponential(1 / al, alive.size)
        short = c < td
        alive = alive[short]
        t[alive] += c[short] + rng.exponential(1 / be, alive.size)
    return t


def main():
    bad, zs = [], []
    for seed in (11, 12, 13):
        rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
        for p in (0.2, 0.35, 0.65, 0.8):
            m = I1 * N * p
            var_check((seed, p, "iid"), I1 * rng[0].binomial(N, p, R), I1 * m - m * m / N, bad, zs)
            var_check((seed, p, "all"), I1 * N * (rng[0].random(R) < p), (I1 * N)**2 * p * (1 - p), bad, zs)
            half = rng[0].binomial(N // 2, p, R) + rng[0].binomial(N // 2, p / 2, R)
            m3 = I1 * N * 0.75 * p
            neff = (0.75 * N)**2 / (N / 2 * 1.25)
            var_check((seed, p, "half"), I1 * half, I1 * m3 - m3 * m3 / neff, bad, zs)
        for label, x, th in (("dwell", dwell(rng[1]), 1.1 / 0.2),
                             ("missed", missed(rng[2]), np.exp(2.0) + np.expm1(2.0) / 10 - 0.2)):
            se = x.std(ddof=1) / np.sqrt(len(x))
            check((seed, label), x.mean(), se, th, bad, zs)
            print(f"seed {seed} {label}: mean {x.mean():.4f} theory {th:.4f} SE {se:.4f}")
    print(f"comparisons {len(zs)}, max |z| = {max(zs):.2f}, failed {len(bad)}")
    for row in bad:
        print(row)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
