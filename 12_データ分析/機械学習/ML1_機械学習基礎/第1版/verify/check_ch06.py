"""第6章の数値・有限の反例・恒等式の検算。本文の式を、総当たり・別の計算で確かめる。不一致なら非0で終了。"""
import itertools
import sys
from fractions import Fraction as F
from math import comb, sqrt

import numpy as np

fails = []


def chk(name, cond):
    print(("ok " if cond else "NG ") + name)
    if not cond:
        fails.append(name)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def all_folds(n, m):
    """大きさ m の n/m 個の組への分け方（組の順は区別しない）。"""
    def rec(rest):
        if not rest:
            yield []
            return
        first = rest[0]
        for others in itertools.combinations(rest[1:], m - 1):
            block = (first,) + others
            left = [i for i in rest if i not in block]
            for tail in rec(left):
                yield [block] + tail
    yield from rec(list(range(n)))


def majority(labels):
    """多数派を予測。同数は確率1/2（予測が1である確率を返す）。"""
    s, N = sum(labels), len(labels)
    return F(1) if 2 * s > N else F(0) if 2 * s < N else F(1, 2)


def cv_majority(y, folds):
    wrong = F(0)
    for te in folds:
        p = majority([y[i] for i in range(len(y)) if i not in te])
        wrong += sum((1 - p) if y[i] == 1 else p for i in te)
    return wrong / len(y)


# 一つ抜きの多数決（例6.10）
for n in (4, 6, 8, 10):
    ys = list(itertools.product((0, 1), repeat=n))
    loo = [(i,) for i in range(n)]
    vals = []
    for y in ys:
        k = sum(y)
        v = cv_majority(y, loo)
        formula = F(1) if k == n // 2 else F(min(k, n - k), n)
        assert v == formula
        vals.append(v)
    E = sum(vals) / len(ys)
    chk(f"majority LOOCV n={n}: E[CV]=1/2 and closed form", E == F(1, 2))
    if n == 4:
        V = sum((v - E) ** 2 for v in vals) / 16
        naive = sum(v * (1 - v) / (n - 1) for v in vals) / 16
        print("   n=4 values", sorted((str(v), vals.count(v)) for v in set(vals)), "Var", V, "naive", naive)
        chk("majority n=4: Var=5/32, naive=1/32", V == F(5, 32) and naive == F(1, 32))


def maj_stats(n):
    E = V2 = naive = F(0)
    for k in range(n + 1):
        w = F(comb(n, k), 2 ** n)
        v = F(1) if 2 * k == n else F(min(k, n - k), n)
        E += w * v
        V2 += w * v * v
        naive += w * v * (1 - v) / (n - 1)
    return E, V2 - E * E, naive


E, V, naive = maj_stats(40)
print("   n=40: E", float(E), "Var", float(V), "sd", sqrt(V), "E naive var", float(naive), "rms naive se", sqrt(naive),
      "P(CV=1)", comb(40, 20) / 2 ** 40)
chk("majority n=40 values in text", E == F(1, 2) and round(sqrt(V), 3) == 0.194 and round(sqrt(naive), 3) == 0.074
    and round(comb(40, 20) / 2 ** 40, 3) == 0.125)
# 雑音のラベルでも1回の CV は大きく下がる（6.8節：n=40 で1が4個）
chk("majority n=40, k=4: CV=0.1", cv_majority([1] * 4 + [0] * 36, [(i,) for i in range(40)]) == F(1, 10))

# 分け方を結果を見て決める反例（仮定 H2 を外す）
n = 4
E = F(0)
for y in itertools.product((0, 1), repeat=n):
    folds_all = list(all_folds(n, 2))
    if sum(y) == 2:
        pick = [f for f in folds_all if all(len({y[i] for i in b}) == 1 for b in f)][0]
    else:
        pick = folds_all[0]
    E += cv_majority(y, pick)
E /= 16
chk("data-dependent split: E[CV]=5/8", E == F(5, 8))
for f in all_folds(4, 2):
    chk("fixed split: E[CV]=1/2", sum(cv_majority(y, f) for y in itertools.product((0, 1), repeat=4)) / 16 == F(1, 2))

# パリティの手順（推定量がない命題）
for n in (2, 3, 6):
    vals = []
    for y in itertools.product((0, 1), repeat=n):
        e = [int((sum(y) - y[i]) % 2 != y[i]) for i in range(n)]
        assert len(set(e)) == 1 and e[0] == sum(y) % 2
        vals.append(F(sum(e), n))
    m = sum(vals) / len(vals)
    chk(f"parity n={n}: mean 1/2, var 1/4", m == F(1, 2) and sum((v - m) ** 2 for v in vals) / len(vals) == F(1, 4))

# 2分割・平均の予測（演習 C2 と本文）：正規の2次形式の共分散 Cov(y'Ay, y'By)=2tr(AB)
for m in (2, 5, 25):
    n = 2 * m
    Fk = []
    for k in range(2):
        M = np.zeros((m, n))
        for r in range(m):
            M[r, k * m + r] = 1.0
            other = (1 - k) * m
            M[r, other:other + m] -= 1.0 / m
        Fk.append(M.T @ M / m)
    cov = lambda A, B: 2 * np.trace(A @ B)
    CV = (Fk[0] + Fk[1]) / 2
    chk(f"2-fold m={m}: gamma=8/m^2, Var(F)=(2m+6)/m^2, Var(CV)=(m+7)/m^2",
        close(cov(Fk[0], Fk[1]), 8 / m**2) and close(cov(Fk[0], Fk[0]), (2 * m + 6) / m**2)
        and close(cov(CV, CV), (m + 7) / m**2))
    chk(f"2-fold m={m}: E CV = 1+1/m", close(np.trace(CV), 1 + 1 / m))

# 一つ抜き・平均の予測（演習 B2）
for n in (3, 7, 20):
    H = np.eye(n) - np.ones((n, n)) / n
    A = n / (n - 1) ** 2 * H
    rows = [(np.eye(n)[i] - (np.ones(n) - np.eye(n)[i]) / (n - 1)) for i in range(n)]
    B = sum(np.outer(r, r) for r in rows) / n
    chk(f"mean LOOCV n={n}: closed form, E, Var", np.allclose(A, B) and close(np.trace(A), 1 + 1 / (n - 1))
        and close(2 * np.trace(A @ A), 2 * n**2 / (n - 1) ** 3))

# 等分割でない場合（反例と演習 B4）
R = lambda N: 1 + F(1, N)
pooled = F(9, 10) * R(1) + F(1, 10) * R(9)
foldmean = (R(1) + R(9)) / 2
print("   unequal folds", float(pooled), float(foldmean), float(R(5)))
chk("unequal folds n=10, sizes 9,1", pooled == F(172, 90) and foldmean == F(14, 9) and R(5) == F(6, 5))
rng = np.random.default_rng(1)
y = rng.standard_normal((400000, 10))
f1 = ((y[:, :9] - y[:, 9:10]) ** 2)
f2 = (y[:, 9] - y[:, :9].mean(1)) ** 2
chk("unequal folds by simulation", abs((f1.sum(1) + f2).mean() / 10 - float(pooled)) < 0.02
    and abs(0.5 * (f1.mean(1) + f2).mean() - float(foldmean)) < 0.02)

# 重複データと1近傍（n=2M 行、大きさ m の組）：分け方の総当たり
for M, m in ((3, 2), (3, 3), (4, 2), (4, 4)):
    n = 2 * M
    perms = list(itertools.permutations(range(n))) if n <= 8 else None
    tot = F(0)
    for perm in perms:
        for s in range(0, n, m):
            te = set(perm[s:s + m])
            for i in te:
                if (i ^ 1) in te:
                    tot += F(1, 2)  # 別の患者のラベルは独立な公平なコイン
    val = tot / (len(perms) * n)
    chk(f"duplicates M={M} m={m}: (m-1)/(2(n-1))", val == F(m - 1, 2 * (n - 1)))
chk("duplicates values", F(9, 198) == F(9, 2 * 99) and F(9, 118) == F(10 - 1, 2 * (60 - 1)))

# 同数のラベルを層化せずに分ける（命題6.21の恒等式）
for n, m in ((4, 2), (6, 2), (6, 3), (8, 2), (6, 1)):
    te = tuple(range(m))
    Ny = n - m
    ys = [tuple(1 if i in c else 0 for i in range(n)) for c in itertools.combinations(range(n), n // 2)]
    err = rhs = F(0)
    for y in ys:
        r = sum(y[m:])
        p = majority(y[m:])
        err += sum((1 - p) if y[i] else p for i in te) / m
        rhs += F(1, 2) + (p - F(1, 2)) * (2 * r - Ny) / m
    chk(f"balanced n={n} m={m}: identity", err == rhs)
    if (n, m) == (4, 2):
        chk("balanced n=4 m=2: 2/3", err / len(ys) == F(2, 3))
    if m == 1:
        chk("balanced LOOCV error 1", err / len(ys) == 1)

# 20個の候補の最大値（独立な二項分布）
def emax(J, n, p):
    pmf = np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
    cdf = np.cumsum(pmf)
    d = np.diff(np.concatenate([[0.0], cdf**J]))
    return float((d * np.arange(n + 1)).sum() / n)


e20 = emax(20, 200, 0.7)
sim = rng.binomial(200, 0.7, (200000, 20)).max(1).mean() / 200
pge = 1 - sum(comb(200, k) * 0.7**k * 0.3 ** (200 - k) for k in range(150)) ** 20
print("   E max", e20, "sim", sim, "P(max>=0.75)", pge, "normal approx", 1 - 0.9292**20)
chk("E max 20 models ~0.760", abs(e20 - 0.760) < 0.0006 and abs(sim - e20) < 0.0005)
chk("P(max>=0.75)", abs(pge - 0.7705) < 0.02 and round(1 - 0.9292**20, 2) == 0.77)
chk("B3: J=3 n=2 p=1/2 -> 25/32", close(emax(3, 2, 0.5), 25 / 32))

# C1: 定数予測 0 と 1
vals = [min(sum(y), 4 - sum(y)) / 4 for y in itertools.product((0, 1), repeat=4)]
chk("C1: E min = 5/16", close(np.mean(vals), 5 / 16))

# 4つの標的（A1）
chk("A1 numbers", close(1 + 1 / 100, 1.01) and close(1 + 1 / 80, 1.0125) and close(1 / 80 - 1 / 100, 0.0025))

# 演習 B4：大きさ6と4の2組（大きさ6の組は4個、大きさ4の組は6個で学習）
chk("B4: 73/60 and 29/24", F(6, 10) * R(4) + F(4, 10) * R(6) == F(73, 60) and (R(4) + R(6)) / 2 == F(29, 24))


# C_p（例題6.3と演習 A3）と AIC の関係
def cp_table(n, s2, rows):
    return [(p, rss / n + 2 * s2 * p / n, rss / s2 - n + 2 * p) for p, rss in rows]


ex = cp_table(40, 9.0, [(2, 400.0), (4, 340.0), (8, 318.0)])
chk("example 6.3 values", np.allclose([a[1] for a in ex], [10.9, 10.3, 11.55]) and min(ex, key=lambda a: a[1])[0] == 4)


t = cp_table(50, 4.0, [(2, 260.0), (3, 214.0), (4, 208.0), (6, 196.0)])
print("   A3", t)
chk("A3 values", np.allclose([a[1] for a in t], [5.52, 4.76, 4.80, 4.88]) and np.allclose([a[2] for a in t], [19, 9.5, 10, 11]))
X = rng.standard_normal((30, 4))
yy = X @ np.array([1.0, 0.5, 0, 0]) + rng.standard_normal(30) * 2
b = np.linalg.lstsq(X, yy, rcond=None)[0]
rss = ((yy - X @ b) ** 2).sum()
loglik = -15 * np.log(2 * np.pi * 4) - rss / 8
chk("AIC = (n/s2)(T+2 s2 p/n) + const", close(-2 * loglik + 8, 30 / 4 * (rss / 30 + 2 * 4 * 4 / 30) + 30 * np.log(2 * np.pi * 4)))

# Ridge の一つ抜きの閉形式（和の目的関数、lambda 固定、切片なし）
lam = 2.5
A = X.T @ X + lam * np.eye(4)
Hm = X @ np.linalg.solve(A, X.T)
e = yy - Hm @ yy
loo = []
for i in range(30):
    keep = np.arange(30) != i
    bi = np.linalg.solve(X[keep].T @ X[keep] + lam * np.eye(4), X[keep].T @ yy[keep])
    loo.append(yy[i] - X[i] @ bi)
chk("ridge LOOCV identity", np.allclose(loo, e / (1 - np.diag(Hm))))

# 列ごとの標準化と切片つき最小二乗法：予測は変わらない。Ridge と1近傍では変わる
Xtr, Xte, ytr = X[:20], X[20:], yy[:20]
m, s = X.mean(0), X.std(0)


def fit(Xa, ya, Xb, lam):
    A = np.column_stack([np.ones(len(Xa)), Xa])
    D = np.eye(A.shape[1])
    D[0, 0] = 0
    th = np.linalg.solve(A.T @ A + lam * D, A.T @ ya)
    return np.column_stack([np.ones(len(Xb)), Xb]) @ th


chk("OLS invariant to outer standardization", np.allclose(fit(Xtr, ytr, Xte, 0), fit((Xtr - m) / s, ytr, (Xte - m) / s, 0)))
chk("ridge not invariant", not np.allclose(fit(Xtr, ytr, Xte, 5), fit((Xtr - m) / s, ytr, (Xte - m) / s, 5)))
# 1近傍が尺度で変わる最小の例：訓練点 (0,2),(3,0)、新しい点 (0,0)
pts, q = np.array([[0.0, 2.0], [3.0, 0.0]]), np.zeros(2)
chk("1NN changes with column scale", ((pts - q) ** 2).sum(1).argmin() == 0
    and (((pts - q) / np.array([10.0, 1.0])) ** 2).sum(1).argmin() == 1)

# 時間：y_t=t
t_ = np.arange(1, 101.0)
chk("trend: interior LOO with neighbor mean is 0", np.allclose(t_[1:-1] - (t_[:-2] + t_[2:]) / 2, 0))

# 雑音のラベル：どんな予測でも確率1/2で誤る（有限の場合の総当たり）
n = 3
for table in itertools.product((0, 1), repeat=2 ** n):
    wrong = sum(table[int("".join(map(str, d)), 2)] != y for d in itertools.product((0, 1), repeat=n) for y in (0, 1))
    assert wrong == 2 ** n
chk("noise labels: every rule has risk 1/2", True)

# 全データで向きを決める漏れ（命題）と、その場で除いた場合
n, p_, R_ = 50, 5000, 400
a_ = sqrt(2 / (np.pi * n))
z = np.repeat([1.0, -1.0], n // 2)
wrong = out = tot = 0.0
means = []
for _ in range(R_):
    X = rng.standard_normal((n, p_))
    s = np.sign(z @ X)
    means.append(np.mean(s * z[0] * X[0]))
    wrong += np.mean(z * (X @ s) <= 0)
    s0 = np.sign(z @ X - z[0] * X[0])
    out += float(z[0] * (X[0] @ s0) <= 0)
print("   orient leak error", wrong / R_, "bound", np.pi * n / (2 * p_), "without i", out / R_, "a", np.mean(means), a_)
chk("orientation leak: below bound; a; leave-out 1/2", wrong / R_ <= np.pi * n / (2 * p_)
    and abs(np.mean(means) - a_) < 4 / sqrt(p_ * R_) and abs(out / R_ - 0.5) < 4 * 0.5 / sqrt(R_))

# K の表（平均の予測、n=100）
tab = []
for K in (2, 5, 10, 100):
    n, m = 100, 100 // K
    A = np.zeros((n, n))
    for k in range(K):
        te = list(range(k * m, (k + 1) * m))
        for i in te:
            r = -np.ones(n) / (n - m)
            r[te] = 0
            r[i] += 1
            A += np.outer(r, r) / n
    tab.append((np.trace(A) - 1 - 1 / n, sqrt(2 * np.sum(A * A))))
chk("K table", np.allclose([a for a, b in tab], [1 / 100, 1 / 400, 1 / 900, 1 / 9900])
    and [round(b, 3) for a, b in tab] == [0.151, 0.145, 0.144, 0.144])

# Ridge の例題
x = np.array([1.0, 2, -1, -2])
yv = np.array([2.0, 1, -2, -1])
for lam, cvv, trn in ((0, 25 / 18, 0.9), (5, 0.5 * ((11 / 7) ** 2 + (1 / 11) ** 2), 1.0778)):
    err = []
    for i in range(4):
        k_ = np.arange(4) != i
        b_ = x[k_] @ yv[k_] / (x[k_] @ x[k_] + lam)
        err.append((yv[i] - b_ * x[i]) ** 2)
    b_ = x @ yv / (x @ x + lam)
    chk(f"ridge example lambda={lam}", close(np.mean(err), cvv) and abs(np.mean((yv - b_ * x) ** 2) - trn) < 1e-3)

chk("max table", [round(emax(J, 200, 0.7), 3) for J in (1, 5, 20, 100)] == [0.7, 0.737, 0.759, 0.779])

# 3分割の手計算の例題
yv = [F(v) for v in (1, 3, 4, 6, 2, 8)]
Fk = []
for k in range(3):
    tr = [yv[i] for i in range(6) if i // 2 != k]
    mu = sum(tr) / 4
    Fk.append(sum((yv[i] - mu) ** 2 for i in (2 * k, 2 * k + 1)) / 2)
cvv = sum(Fk) / 3
s2 = sum((f - cvv) ** 2 for f in Fk) / 2
chk("hand 3-fold", Fk == [10, F(13, 4), F(45, 4)] and cvv == F(49, 6) and s2 == F(889, 48)
    and round(sqrt(float(s2) / 3), 2) == 2.48)
chk("prevalence example", close(0.5 * 0.3 + 0.5 * 0.1, 0.2) and close(0.05 * 0.3 + 0.95 * 0.1, 0.11))

# 最小二乗法の学習曲線の表（定理1.27の式）と、5分割と100の比
vals = [1 + 20 / (N - 21) for N in (80, 90, 99, 100)]
chk("OLS table", [round(v, 3) for v in vals] == [1.339, 1.29, 1.256, 1.253] and 0.06 < vals[0] / vals[3] - 1 < 0.075)
rng2 = np.random.default_rng(7)
tot = 0.0
for _ in range(20000):
    X2 = rng2.standard_normal((80, 20))
    y2 = rng2.standard_normal(80)
    b2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
    tot += 1 + b2 @ b2  # beta=0 のときの新しい1点の平均の二乗誤差
chk("OLS N=80 by simulation", abs(tot / 20000 - vals[0]) < 0.005)

# 反例（H3を外す）: 全データの平均で全点を評価すると期待値は 1-1/n
for n in (4, 10, 100):
    H = np.eye(n) - np.ones((n, n)) / n
    chk(f"train-on-test n={n}: 1-1/n", close(np.trace(H.T @ H) / n, 1 - 1 / n))

print("FAIL " + str(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
