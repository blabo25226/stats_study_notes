"""第8章の数値実験（実行前に固定した基準）。

実験1: Y_ij = exp(-(k0+theta) t_i) + N(0, sigma^2), theta>=0, 真値 theta=0。
  k0=1, t=(0.5,1,2), 各時刻 n=100, sigma=0.05, 反復 10^5 x 3シード。
  合格: |P(LR=0)-0.5| <= 4SE+0.005, |P(LR>2.706)-0.05| <= 4SE+0.005。
  失敗の条件: P(LR>2.706) が chi^2_1 の値 0.10 の方に近い。
実験2: A=1, k=1, sigma=0.05, 合計40観測。D最適 {0,1}x20, 等間隔 {0,.75,1.5,2.25,3}x8,
  遅い {2,3}x20。反復 2x10^4 x 3シード。
  合格: D最適と等間隔で、A, k の標本標準偏差が情報行列の値と5%以内。
  遅い計画は合否に入れず記録する。収束しなかった割合も記録する。
シード: 20260801, 20260802, 20260803。
"""
import sys
import time

import numpy as np

SEEDS = [20260801, 20260802, 20260803]
print("numpy", np.__version__, "python", sys.version.split()[0])
t0 = time.time()
ok = True


def exp1(seed):
    rng = np.random.default_rng(seed)
    t = np.array([0.5, 1.0, 2.0])
    n, sig, R, k0 = 100, 0.05, 10 ** 5, 1.0
    ybar = np.exp(-k0 * t) + rng.normal(0, sig / np.sqrt(n), (R, 3))
    rss0 = np.sum((ybar - np.exp(-k0 * t)) ** 2, 1)
    # theta=0 で目的関数が増える向きなら MLE は 0
    score0 = np.sum((ybar - np.exp(-k0 * t)) * (-t * np.exp(-k0 * t)), 1)
    th = np.zeros(R)
    for _ in range(30):
        g = np.exp(-np.outer(k0 + th, t))
        d = -t * g
        num = np.sum((ybar - g) * d, 1)
        den = np.sum(d * d, 1)
        th = np.maximum(th + num / den, 0.0)
    rss = np.sum((ybar - np.exp(-np.outer(k0 + th, t))) ** 2, 1)
    lr = n * (rss0 - rss) / sig ** 2
    lr = np.where(score0 <= 0, 0.0, lr)
    return np.mean(lr == 0), np.mean(lr > 2.706), R


res = [exp1(s) for s in SEEDS]
for s, (p0, p1, R) in zip(SEEDS, res):
    se0, se1 = np.sqrt(.25 / R), np.sqrt(.05 * .95 / R)
    c0 = abs(p0 - .5) <= 4 * se0 + .005
    c1 = abs(p1 - .05) <= 4 * se1 + .005
    ok &= bool(c0 and c1 and abs(p1 - .05) < abs(p1 - .10))
    print(f"exp1 seed {s}: P(LR=0)={p0:.4f} (SE {se0:.4f}) P(LR>2.706)={p1:.4f} (SE {se1:.4f})", c0, c1)
print("exp1 mean", np.mean([r[0] for r in res]), np.mean([r[1] for r in res]))

DESIGNS = {
    "Dopt": np.repeat([0.0, 1.0], 20),
    "even": np.repeat([0, 0.75, 1.5, 2.25, 3.0], 8),
    "late": np.repeat([2.0, 3.0], 20),
}


def theory(t, sig):
    F = np.stack([np.exp(-t), -t * np.exp(-t)], 1)
    return np.sqrt(np.diag(np.linalg.inv(F.T @ F))) * sig


def exp2(seed, t, R=20000, sig=0.05):
    rng = np.random.default_rng(seed)
    y = np.exp(-t) + rng.normal(0, sig, (R, t.size))
    A = np.ones(R)
    k = np.ones(R)

    def rss(A, k):
        return np.sum((y - A[:, None] * np.exp(-np.outer(k, t))) ** 2, 1)

    lam = np.full(R, 1e-3)
    cur = rss(A, k)
    for _ in range(60):
        g = np.exp(-np.outer(k, t))
        r = y - A[:, None] * g
        J1, J2 = g, -A[:, None] * t * g
        a11, a12, a22 = (J1 * J1).sum(1), (J1 * J2).sum(1), (J2 * J2).sum(1)
        b1, b2 = (J1 * r).sum(1), (J2 * r).sum(1)
        d11, d22 = a11 * (1 + lam), a22 * (1 + lam)
        det = d11 * d22 - a12 ** 2
        dA = (d22 * b1 - a12 * b2) / det
        dk = (d11 * b2 - a12 * b1) / det
        nA, nk = A + dA, np.clip(k + dk, -2, 8)
        new = rss(nA, nk)
        good = new < cur
        A, k = np.where(good, nA, A), np.where(good, nk, k)
        cur = np.where(good, new, cur)
        lam = np.where(good, lam / 3, np.minimum(lam * 5, 1e8))
    g = np.exp(-np.outer(k, t))
    r = y - A[:, None] * g
    grad = np.hypot((g * r).sum(1), (A[:, None] * t * g * r).sum(1))
    bad = np.mean(grad > 1e-5)
    return np.array([A.std(ddof=1), k.std(ddof=1)]), bad


for name, t in DESIGNS.items():
    th = theory(t, 0.05)
    out = [exp2(s, t) for s in SEEDS]
    sd = np.mean([o[0] for o in out], 0)
    bad = np.mean([o[1] for o in out])
    rel = sd / th - 1
    print(f"exp2 {name}: sim A={sd[0]:.4f} k={sd[1]:.4f} theory A={th[0]:.4f} k={th[1]:.4f} "
          f"rel {rel[0]:+.3f} {rel[1]:+.3f} nonconv {bad:.5f}")
    for s, o in zip(SEEDS, out):
        print(f"   seed {s}: {o[0][0]:.4f} {o[0][1]:.4f}")
    if name != "late":
        ok &= all(np.all(np.abs(o[0] / th - 1) <= .05) for o in out)

print("elapsed", round(time.time() - t0, 1))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
