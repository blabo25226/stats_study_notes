"""PR3 第12章の数値・有限の反例・恒等式を厳密（有理数）に確かめる。不一致は assert で非0終了する。
乱数を使う実験は sim_ch12.py にある。使い方: python check_ch12.py
"""
import itertools
import math
import random
import sys
from fractions import Fraction as F

sys.stdout.reconfigure(encoding="utf-8")


def expect(paths, f):
    return sum(p * f(w) for w, p in paths)


def bern_paths(n, prob):
    """過去に依存する成功確率 prob(prefix) の試行を n 回。(道, 確率) の一覧"""
    out = [((), F(1))]
    for _ in range(n):
        out = [(w + (e,), p * (prob(w) if e else 1 - prob(w))) for w, p in out for e in (0, 1)]
    return out


# --- thm:12-jump：[M]、<M>、マルチンゲール性（過去に依存する確率、6段の試行） ---
def prob(w):
    return F(1 + sum(w), 3 + 2 * len(w))


n = 6
paths = bern_paths(n, prob)
assert sum(p for _, p in paths) == 1


def M(w, k):
    return sum(w[i] - prob(w[:i]) for i in range(k))


def qv(w, k):
    return sum((w[i] - prob(w[:i])) ** 2 for i in range(k))


def pv(w, k):
    return sum(prob(w[:i]) * (1 - prob(w[:i])) for i in range(k))


def qv_formula(w, k):  # N - 2∫ΔA dN + Σ(ΔA)^2
    return sum(w[i] - 2 * prob(w[:i]) * w[i] + prob(w[:i]) ** 2 for i in range(k))


for w, _ in paths:
    for k in range(n + 1):
        assert qv(w, k) == qv_formula(w, k)
        assert pv(w, k) == sum((1 - prob(w[:i])) * prob(w[:i]) for i in range(k))
for k in range(n):
    for pre in itertools.product((0, 1), repeat=k):
        p1 = prob(pre)
        for f in (lambda w, j: M(w, j) ** 2 - qv(w, j), lambda w, j: M(w, j) ** 2 - pv(w, j),
                  lambda w, j: qv(w, j) - pv(w, j), M):
            now = f(pre, k)
            assert p1 * f(pre + (1,), k + 1) + (1 - p1) * f(pre + (0,), k + 1) == now
print("thm:12-jump（6段の過去依存の試行）OK")


# --- enshu:12-C1(1)：X=∫H dM（H は過去だけで決まる）で X^2-<X>、[X]-<X> がマルチンゲール ---
def Hp(pre):
    return F(2 * sum(pre) - len(pre), 1 + len(pre))


def is_mart(f):
    return all(prob(pre) * f(pre + (1,)) + (1 - prob(pre)) * f(pre + (0,)) == f(pre)
               for k in range(n) for pre in itertools.product((0, 1), repeat=k))


def X_(w):
    return sum(Hp(w[:i]) * (w[i] - prob(w[:i])) for i in range(len(w)))


def Xang(w):  # ∫H^2 d<M>
    return sum(Hp(w[:i]) ** 2 * prob(w[:i]) * (1 - prob(w[:i])) for i in range(len(w)))


def Xsq(w):  # ∫H^2 d[M]
    return sum(Hp(w[:i]) ** 2 * (w[i] - prob(w[:i])) ** 2 for i in range(len(w)))


assert is_mart(X_) and is_mart(lambda w: X_(w) ** 2 - Xang(w)) and is_mart(lambda w: Xsq(w) - Xang(w))
# 対照：1-ΔA を落とした ∫H^2 dA では成り立たない
assert not is_mart(lambda w: X_(w) ** 2 - sum(Hp(w[:i]) ** 2 * prob(w[:i]) for i in range(len(w))))
print("enshu:12-C1(1)（6段の過去依存の試行）OK")

# --- thm:12-dm の方針の2つの不等式（X=M^2、A=<M>、全列挙） ---
for c in (F(1, 4), F(1, 2), F(1), F(5, 4), F(7, 5)):
    def tau(w, lev):  # min{k : A_{k+1}>lev}（なければ n）
        return next((k for k in range(n) if pv(w, k + 1) > lev), n)

    def gap(lev):  # E[X_T-X_tau ; tau<T]
        return expect(paths, lambda w: (M(w, n) ** 2 - M(w, tau(w, lev)) ** 2) * (tau(w, lev) < n))

    lhs = expect(paths, lambda w: pv(w, n) * (pv(w, n) > c))
    pr = expect(paths, lambda w: F(tau(w, c) < n))
    assert pr == expect(paths, lambda w: F(pv(w, n) > c))
    assert lhs <= gap(c) + c * pr and c / 2 * pr <= gap(c / 2)
    assert pr <= expect(paths, lambda w: M(w, n) ** 2) / c
print("thm:12-dm の方針の不等式 OK")

# reidai:12-2
p = F(3, 10)
assert (1 - p) ** 2 == F(49, 100) and p ** 2 == F(9, 100)
assert p * (1 - p) ** 2 + (1 - p) * p ** 2 == F(21, 100) == p * (1 - p) != p
print("reidai:12-2 OK")

# cex:12-stud、reidai:12-3
vals = [F(1), F(4)]
ev = sum(vals) / 2
einv = sum(1 / v for v in vals) / 2
assert ev * einv == F(25, 16)
ratios = {}
for a in vals:
    for b in vals:
        ratios[b / a] = ratios.get(b / a, 0) + F(1, 4)
assert ratios == {F(1, 4): F(1, 4), F(1): F(1, 2), F(4): F(1, 4)}
tail = lambda x: math.erfc(x / math.sqrt(2))
exact = tail(3.92) / 4 + tail(1.96) / 2 + tail(0.98) / 4
assert abs(exact - 0.107) < 5e-4, exact
assert abs(tail(1.96) - 0.050) < 5e-4 and abs(tail(0.98) - 0.327) < 5e-4 and abs(tail(3.92) - 1e-4) < 2e-5
print(f"reidai:12-3 の確率 {exact:.5f} OK")

# lem:12-est の恒等式 M^2=2Y+Q と、(a) の評価（有界な打ち切りランダムウォーク、全列挙）
C = 3
for trial in range(200):
    rng = random.Random(trial)
    xs = [0]
    for _ in range(12):
        xs.append(xs[-1] + rng.choice((-1, 1)))
    idx = sorted({0, 12, *rng.sample(range(1, 12), 4)})
    Y = sum(xs[a] * (xs[b] - xs[a]) for a, b in zip(idx, idx[1:]))
    Q = sum((xs[b] - xs[a]) ** 2 for a, b in zip(idx, idx[1:]))
    assert xs[-1] ** 2 == 2 * Y + Q


def walk(path):  # |M|<=C で止めたランダムウォーク
    s, out = 0, [0]
    for e in path:
        if abs(s) < C:
            s += e
        out.append(s)
    return out


allw = [walk(e) for e in itertools.product((-1, 1), repeat=12)]
for step in (1, 2, 3, 4, 6, 12):
    q2 = F(sum(sum((w[i + step] - w[i]) ** 2 for i in range(0, 12, step)) ** 2 for w in allw), len(allw))
    assert q2 <= 12 * C**4
print("lem:12-est の恒等式と評価 OK")

# prop:12-w2、cex:12-random、enshu:12-B1, B7：モーメント
assert F(1, 2) == F(3 - 2 + 1, 4)          # E[((W1^2-1)/2)^2] = Var(W1^2)/4 = 1/2


def pmul(a, b):  # 多項式 {指数の組: 係数}
    out = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            k = tuple(i + j for i, j in zip(ka, kb))
            out[k] = out.get(k, 0) + va * vb
    return out


def padd(*ps):
    out = {}
    for q in ps:
        for k, v in q.items():
            out[k] = out.get(k, 0) + v
    return out


def scale(c, a):
    return {k: c * v for k, v in a.items()}


def gauss_mean(poly, var):  # 独立な平均0の正規変数の多項式の期待値
    tot = F(0)
    for k, v in poly.items():
        term = F(v)
        for e, s2 in zip(k, var):
            term *= 0 if e % 2 else math.prod(range(1, e, 2)) * s2 ** (e // 2)
        tot += term
    return tot


ONE, P_, Q_, X1, Y1 = [{tuple(int(i == j) for i in range(4)): F(1)} for j in (4, 0, 1, 2, 3)]


def l2err(kind, m):
    """[0,1] の m 等分で E[(Q_Π(M) - Σ(密度)Δ)^2]。各項 d_i は、過去を与えた平均が定数 mu なので、
    E[(Σd_i)^2] = (m mu)^2 + ΣE[(d_i-mu)^2]"""
    dt, var_sum, mus = F(1, m), F(0), set()
    for i in range(m):
        if kind == "WW'":      # M=WW'、密度 W^2+W'^2
            inc = padd(pmul(P_, Y1), pmul(Q_, X1), pmul(X1, Y1))
            dens = padd(pmul(P_, P_), pmul(Q_, Q_))
        else:                  # M=(W^2-t)/2、密度 W^2
            inc = padd(pmul(P_, X1), scale(F(1, 2), pmul(X1, X1)), scale(-dt / 2, ONE))
            dens = pmul(P_, P_)
        d = padd(pmul(inc, inc), scale(-dt, dens))
        var = (F(i, m), F(i, m), dt, dt)
        mu = gauss_mean(d, var)
        mus.add(mu)
        e = padd(d, scale(-mu, ONE))
        var_sum += gauss_mean(pmul(e, e), var)
    assert len(mus) == 1
    return (m * mus.pop()) ** 2 + var_sum


for kind in ("WW'", "W2"):     # リーマン和との差が L^2 で 0 に近づく（m 倍が有界）
    errs = [(m, l2err(kind, m)) for m in (4, 16, 64, 256)]
    assert all(b[1] < a[1] / 3 for a, b in zip(errs, errs[1:]))
    assert all(m * e < 12 for m, e in errs)
# enshu:12-B7：E[(ΣΔM_iΔM_j)^2]=Σ(E(Δ_kM)^2)^2、E(Δ_kM)^2=(t_{k+1}^2-t_k^2)/2
cross = [sum((F(2 * k + 1, m * m) / 2) ** 2 for k in range(m)) for m in (4, 16, 64, 256)]
assert all(b < a / 3 for a, b in zip(cross, cross[1:]))
print("prop:12-w2、enshu:12-B1、B7 の二乗和 OK")

# enshu:12-B4：Var(Po(λt)+Bern(p)) と <M>
lam, t, p = F(2), F(3), F(2, 5)
pois = [math.exp(-float(lam * t)) * float(lam * t) ** k / math.factorial(k) for k in range(80)]
m1 = sum(q * ((1 - float(p)) * k + float(p) * (k + 1)) for k, q in enumerate(pois))
m2 = sum(q * ((1 - float(p)) * k**2 + float(p) * (k + 1) ** 2) for k, q in enumerate(pois))
assert abs(m2 - m1**2 - float(lam * t + p * (1 - p))) < 1e-9

# enshu:12-B5：幾何分布のハザード。E[M_∞^2]=h^2 Var T = 1-h = h(1-h)E T
for h in (F(1, 3), F(3, 7)):
    ET = 1 / h
    VT = (1 - h) / h**2
    assert h**2 * VT == 1 - h == h * (1 - h) * ET
    s = sum(float(h) * (1 - float(h)) ** (k - 1) * (1 - float(h) * k) ** 2 for k in range(1, 400))
    assert abs(s - float(1 - h)) < 1e-10

# enshu:12-C4
es2, es4 = F(1 + 4, 2), F(1 + 16, 2)
assert es2 == F(5, 2) and es4 == F(17, 2) and 3 * es4 / es2**2 == F(102, 25)
assert abs(float(3 * es4 / es2**2) - 4.08) < 1e-12

# enshu:12-A1, A2
m, t = 7, F(2)
d = t / m
assert m * (4 * d + 9 * d**2) == 4 * t + 9 * t**2 / m
for rho in (F(-1), F(1, 3), F(1)):
    assert (1 + rho) ** 2 + (1 - rho**2) == 2 * (1 + rho)

# enshu:12-D1：カプラン・マイヤーの表示（S=exp(-t)、n=3、打ち切り1つ。数値積分）
data = [(0.3, 1), (0.7, 0), (1.1, 1)]  # (X, delta)
lam_ = 1.0


def S(u):
    return math.exp(-lam_ * u)


def Shat(u, left=False):
    s, Y = 1.0, 3
    for x, dlt in data:
        if (x < u if left else x <= u):
            if dlt:
                s *= 1 - 1 / Y
            Y -= 1
    return s


def Yt(u):
    return sum(1 for x, _ in data if x >= u)


for tt in (0.2, 0.5, 0.9, 1.1):
    integral = 0.0
    cuts = [0.0] + [x for x, _ in data if x < tt] + [tt]
    for a, b in zip(cuts, cuts[1:]):
        mid = (a + b) / 2
        # ∫ Shat(s-)/S(s) λ Y/Y ds（区間内は Shat 一定）
        integral -= Shat(mid) * (math.exp(b) - math.exp(a))
    for x, dlt in data:
        if dlt and x <= tt:
            integral += Shat(x, left=True) / S(x) / Yt(x)
    lhs = Shat(tt) / S(tt) - 1
    assert abs(lhs - (-integral)) < 1e-12, (tt, lhs, -integral)
print("enshu:12-D1 の表示 OK")
# グリーンウッドの式との対応：(S^(s-)/S^(s))^2 ΔN/Y^2 × (1-ΔN/Y) = ΔN/{Y(Y-ΔN)}
for Y_, dN in ((10, 2), (10, 1), (7, 3)):
    r2 = 1 / (1 - F(dN, Y_)) ** 2 * F(dN, Y_**2)
    assert r2 == F(dN, (Y_ - dN) ** 2) and r2 * (1 - F(dN, Y_)) == F(dN, Y_ * (Y_ - dN)) != r2
print("check_ch12: all OK")
