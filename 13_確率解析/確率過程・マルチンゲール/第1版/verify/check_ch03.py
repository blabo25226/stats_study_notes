"""PR3 第3章「離散時間マルチンゲール II：不等式と収束」の本文と解答に出る数値・有限の反例・恒等式を
assert で確かめる。

使い方: python verify/check_ch03.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（ポリヤの壺の実験は sim_ch03.py）。有限の確率空間は分数で厳密に数え上げる。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
有限の例と有限個の母数しか調べていないので、一般の主張（とくに収束定理）の証明の代わりにはならない。
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, e, factorial, isclose, log, pi, prod

H = F(1, 2)


def paths(n, vals=(1, -1), p=H):
    for w in product(vals, repeat=n):
        k = sum(1 for x in w if x == vals[0])
        yield w, p**k * (1 - p) ** (n - k)


def upcross(x, a, b):
    """def:up のとおりに (回数, 賭ける時刻の集合, 時刻の列) を返す"""
    times, bet, hold, m = [], set(), False, 0
    for k, v in enumerate(x):
        if hold:
            bet.add(k)
            if v >= b:
                hold, m = False, m + 1
                times.append(k)
        elif v <= a:
            hold = True
            times.append(k)
    return m, bet, times


def maxpairs(x, a, b):
    """eq:03-count：a 以下、b 以上の組を重ならずにとれる最大の個数（動的計画法で独立に計算）"""
    lo, hi = 0, -1  # lo: 次に a 以下を待つ状態の最大組数、hi: b 以上を待つ状態の最大組数
    for v in x:
        nlo = max(lo, hi + 1) if (v >= b and hi >= 0) else lo
        nhi = max(hi, lo) if v <= a else hi
        lo, hi = nlo, nhi
    return lo


def rising(x, m, c=1):
    return prod((x + i * c for i in range(m)), start=F(1))


# ---------- 3.1 thm:max、cor:maxp ----------
# 劣マルチンゲール X=S^2, |S|, S について、最大不等式の中央の項まで厳密に調べる
for f in (lambda s: s, abs, lambda s: s * s):
    for n in range(1, 9):
        for lam in (1, 2, 3, 5):
            pr = mid = right = F(0)
            for w, q in paths(n):
                x = [f(sum(w[:k])) for k in range(n + 1)]
                right += q * max(x[-1], 0)
                if max(x) >= lam:
                    pr += q
                    mid += q * x[-1]
            assert lam * pr <= mid <= right
# (H1) を外した例と、右端を E[X_n] に替えられない例
one = [((1, 0), F(1))]  # (道, 確率)：X_0=1, X_1=0（定数）
l_max = 1 * sum(q for x, q in one if max(x) >= 1)
r_max = sum(q * x[-1] for x, q in one if max(x) >= 1)
assert l_max == 1 and r_max == 0  # 最大不等式が壊れる
assert H * 1 > 0 == sum(q * w[0] for w, q in paths(1))

# reidai:03-1
for n in range(1, 11):
    assert sum(q * sum(w) ** 4 for w, q in paths(n)) == 3 * n * n - 2 * n
m4 = 3 * 100**2 - 200
assert m4 == 29800 and F(100, 400) == F(1, 4) and round(m4 / 160000, 3) == 0.186
assert round(100 / 225, 3) == 0.444 and round(m4 / 50625, 3) == 0.589


def exceed(n, lam):
    """P(max_{k<=n}|S_k| >= lam) を漸化式で厳密に"""
    d, hit = {0: F(1)}, F(0)
    for _ in range(n):
        nd = defaultdict(F)
        for s, q in d.items():
            for t in (s + 1, s - 1):
                if abs(t) >= lam:
                    hit += q / 2
                else:
                    nd[t] += q / 2
        d = nd
    return hit


ex20, ex15 = float(exceed(100, 20)), float(exceed(100, 15))
print(f"P(max|S_k|>=20)={ex20:.5f}, P(max|S_k|>=15)={ex15:.5f}")
refl = lambda L: 1 - sum((-1) ** abs(k) * comb(100, (100 + x + 2 * k * L) // 2) / 2**100 for x in range(1 - L, L) for k in range(-9, 10)
                        if x % 2 == 0 and abs(x + 2 * k * L) <= 100)  # 鏡像法による独立な計算
assert round(ex20, 3) == 0.092 and round(ex15, 3) == 0.266 and isclose(ex20, refl(20)) and isclose(ex15, refl(15))

# thm:lp：S で p=2, 4 の L^p 不等式と、切った最大値の式 eq:03-layer
for n in range(1, 11):
    for p in (2, 4):
        l = sum(q * max(abs(sum(w[:k])) for k in range(n + 1)) ** p for w, q in paths(n))
        r = sum(q * abs(sum(w)) ** p for w, q in paths(n))
        assert l <= F(p, p - 1) ** p * r
for K in (F(3, 2), 2, 5):
    l = r = F(0)
    for w, q in paths(6):
        xs = [abs(sum(w[:k])) for k in range(7)]
        y = min(max(xs), K)
        l += q * y**2
        r += q * 2 * xs[-1] * y
    assert l <= r

# cex:p1、eq:03-dbl、cex:prod
for n in range(1, 11):
    dist, em, en = defaultdict(F), F(0), F(0)
    for w, q in paths(n, (2, 0)):
        x = [prod(w[:k]) for k in range(n + 1)]
        dist[max(x)] += q
        em += q * max(x)
        en += q * x[-1]
    assert em == 1 + F(n, 2) and en == 1
    for j in range(1, n + 1):
        assert sum(q for v, q in dist.items() if v >= 2**j) == F(1, 2**j)

# ---------- 3.2 thm:up、fig:03-up ----------
fig = [1.4, 0.6, -0.4, 0.5, -0.7, 0.8, 1.5, 2.4, 1.6, 2.7, 1.2, 0.3, -0.5, 0.7, 1.3, 2.2, 1.1, -0.3, -0.9, 0.4]
m, bet, times = upcross(fig, 0, 2)
assert m == 2 and times == [2, 7, 12, 15, 17]
assert bet == set(range(3, 8)) | set(range(13, 16)) | {18, 19}
for n in range(1, 10):
    for a, b in ((0, 1), (-1, 1), (-2, 0), (0, 2)):
        lhs, rhs = F(0), F(0)
        for w, q in paths(n):
            x = [sum(w[:k]) for k in range(n + 1)]
            u, bt, _ = upcross(x, a, b)
            assert u == maxpairs(x, a, b)
            y = [max(v - a, 0) for v in x]
            gain = sum(y[k] - y[k - 1] for k in bt)
            assert gain >= (b - a) * u  # 証明の中の、道ごとの不等式
            lhs += q * (b - a) * u
            rhs += q * (y[-1] - y[0])
        assert lhs <= rhs
for m_ in range(1, 6):
    assert upcross([0, 1] * m_, 0, 1)[0] == m_

# ---------- 3.3, 3.4 cex:gaps ----------
for n in range(2, 60):
    assert prod(1 - F(1, j * j) for j in range(2, n + 1)) == F(n + 1, 2 * n) > H
for n in range(2, 7):  # E|M_n| >= (n-1)/2 を厳密に
    d = {0: F(1)}
    for k in range(2, n + 1):
        nd = defaultdict(F)
        for s, q in d.items():
            nd[s] += q * (1 - F(1, k * k))
            nd[s + k * k] += q * F(1, 2 * k * k)
            nd[s - k * k] += q * F(1, 2 * k * k)
        d = nd
    assert sum(q * abs(s) for s, q in d.items()) >= F(n - 1, 2) and sum(q * s for s, q in d.items()) == 0

# (3) 極限も可積分でない：X_k だけが 0 でない確率 x k^2 >= 1/2（1/k^2 を除いた無限積は 1/2 / (1-1/k^2)）
for k in range(2, 1001):
    assert F(1, k * k) * H / (1 - F(1, k * k)) * k * k >= H
for n in range(2, 7):  # 有限の n で、X_k だけが 0 でない確率を数え上げる
    for k in range(2, n + 1):
        only = sum(prod((F(1, j * j) if b else 1 - F(1, j * j) for j, b in zip(range(2, n + 1), w)), start=F(1))
                   for w in product((0, 1), repeat=n - 1) if sum(w) == 1 and w[k - 2])
        assert only == F(1, k * k) * prod((1 - F(1, j * j) for j in range(2, n + 1) if j != k), start=F(1)) >= F(1, 2 * k * k)

# ---------- 3.5 ex:uiost：A=[0,1/3)、M_n=P(A|F_n)、tau=min{n: M_n=0} ----------
nn, a3 = 8, F(1, 3)
cell = lambda n, j: 2**n * max(F(0), min(a3, F(j + 1, 2**n)) - F(j, 2**n))  # I_n=[j/2^n,(j+1)/2^n) の上の M_n
assert [cell(1, j) for j in range(2)] == [F(2, 3), 0] and cell(0, 0) == a3
hit, stopped = F(0), F(0)
for j in range(2**nn):
    path = [cell(n, j >> (nn - n)) for n in range(nn + 1)]
    q = F(1, 2**nn)
    if 0 in path:
        t = path.index(0)
        assert t >= 1 and not any(path[t:])
        hit += q
    else:
        stopped += q * path[-1]  # M_{tau ^ nn}
        assert F(j, 2**nn) < a3
assert stopped == a3 and hit == 1 - F(2**nn // 3 + 1, 2**nn) and round(float(hit), 3) == 0.664
assert a3 / H == F(2, 3)  # E[M_tau | F_1] の [0,1/2) での値

# ---------- 3.6 eq:03-rev：硬貨の標本平均を逆向きに見た横断の回数 ----------
for a, b in ((F(2, 5), F(3, 5)), (F(1, 3), F(1, 2)), (F(1, 4), F(3, 4))):
    prev, rhs = F(0), H * max(1 - a, 0) + H * max(0 - a, 0)
    for N in range(2, 12):
        ev = F(0)
        for w, q in paths(N, (1, 0)):
            s, ms = 0, []
            for i, v in enumerate(w, 1):
                s += v
                ms.append(F(s, i))
            u = upcross(ms[::-1], a, b)[0]
            assert u >= upcross(ms[-2::-1], a, b)[0]  # 道ごとに N について非減少
            ev += q * u
        assert prev <= ev and (b - a) * ev <= rhs
        prev = ev

# ---------- 3.6 eq:03-mean：E[X_i|S_n, 後の項]=S_n/n（値 1,2,5、確率 1/2,1/3,1/6） ----------
P3 = {1: F(1, 2), 2: F(1, 3), 5: F(1, 6)}
n, l = 3, 2
num, den = defaultdict(lambda: [F(0)] * n), defaultdict(F)
for x in product(P3, repeat=n + l):
    q = prod(P3[v] for v in x)
    key = (sum(x[:n]), x[n:])
    den[key] += q
    num[key] = [c + q * x[i] for i, c in enumerate(num[key])]
assert all(c / den[k] == F(k[0], n) for k in den for c in num[k])

# ---------- 3.7 prop:polya、enshu:03-B4 ----------
for r, w, c in ((1, 1, 1), (2, 3, 1), (1, 1, 2), (2, 1, 3)):
    d = {r: F(1)}
    for n in range(0, 9):
        mm = r + w + c * n
        for j in (1, 2, 3):
            q = lambda a, t: rising(F(a), j, c) / rising(F(t), j, c)
            for a in d:
                assert F(a, mm) * q(a + c, mm + c) + (1 - F(a, mm)) * q(a, mm + c) == q(a, mm)
            assert sum(pr * q(a, mm) for a, pr in d.items()) == rising(F(r, c), j) / rising(F(r + w, c), j)
        nd = defaultdict(F)
        for a, pr in d.items():
            nd[a + c] += pr * F(a, mm)
            nd[a] += pr * (1 - F(a, mm))
        d = nd


def beta(a, b):
    return F(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))


for r, w in ((1, 1), (2, 3), (4, 1)):
    for j in range(6):
        assert beta(r + j, w) / beta(r, w) == rising(F(r), j) / rising(F(r + w), j)
for c in (1, 2, 5, 100):
    al = F(1, c)
    v = al * al / ((2 * al) ** 2 * (2 * al + 1))
    assert v == (al + 1) / (2 * (2 * al + 1)) - F(1, 4) == F(c, 4 * (c + 2))

# ---------- 3.8 reidai:03-2 ----------
for r, w in ((1, 1), (2, 3)):
    for n in range(0, 7):
        mse = tot = F(0)
        for x in product((0, 1), repeat=n):
            k = sum(x)
            pr = beta(r + k, w + n - k) / beta(r, w)
            a, mm, urn = r, r + w, F(1)  # 壺の列の確率
            for v in x:
                urn *= F(a, mm) if v else 1 - F(a, mm)
                a, mm = a + v, mm + 1
            assert urn == pr
            m1 = beta(r + k + 1, w + n - k) / beta(r, w)
            m2 = beta(r + k + 2, w + n - k) / beta(r, w)
            R = F(r + k, r + w + n)
            assert m1 / pr == R
            tot += pr
            mse += m2 - 2 * R * m1 + R * R * pr
        assert tot == 1 and mse == F(r * w, (r + w) * (r + w + 1) * (r + w + n))

# ---------- 演習 A ----------
assert F(75, 3) == 25 and F(25, 100) == F(1, 4) and 4 * 25 == 100  # A1
x = [1, -1, 0, 2, 3, 0, -2, 1, 2, -1]  # A2
u, bt, tm = upcross(x, 0, 2)
assert (u, bt, tm) == (2, {2, 3, 6, 7, 8}, [1, 3, 5, 8, 9]) and sum(x[k] - x[k - 1] for k in bt) == 5
eu = sum(q * upcross([sum(w[:k]) for k in range(4)], 0, 1)[0] for w, q in paths(3))
assert eu == F(3, 4) == sum(q * max(sum(w), 0) for w, q in paths(3))
assert (F(3, 2) + H) / 2 == 1 and 0.5 * (log(1.5) + log(0.5)) < 0  # A3(ア)
for n in range(1, 12):  # A4
    ell = F(1, 2**n)
    assert 2**n * ell**2 / 4 == F(1, 2 ** (n + 2))
    j = 2**n // 3
    assert F(2**n, 3) - j == (F(1, 3) if n % 2 == 0 else F(2, 3))

# ---------- 演習 B ----------
for v in (F(1, 2), F(3), F(7)):  # B1
    for lam in (F(1), F(2), F(5)):
        c = v / lam
        assert (v + c * c) / (lam + c) ** 2 == v / (v + lam**2)
        p = v / (v + lam**2)
        assert p * lam - (1 - p) * v / lam == 0 and p * lam**2 + (1 - p) * (v / lam) ** 2 == v
for N in (2, 5, 8):  # B6
    for s in range(N + 1):
        pr = [comb(N, k) * F(s, N) ** k * (1 - F(s, N)) ** (N - k) for k in range(N + 1)]
        assert sum(q * k for k, q in enumerate(pr)) == s
        assert sum(q * k * (N - k) for k, q in enumerate(pr)) == (1 - F(1, N)) * s * (N - s)
    assert min(k * (N - k) for k in range(1, N)) == N - 1
bound6 = lambda N, x, n: (1 - 1 / N) ** n * x * (N - x) / (N - 1)  # B6(4) の上界
assert round(bound6(1000, 500, 5000), 1) == 1.7
for N, x in ((1000, 500), (200, 100), (1000, 10), (50, 1)):
    c6 = x * (N - x) / (N - 1)
    assert bound6(N, x, max(0, int(N * log(c6))) + 1) < 1
assert F(1, 4) / F(1, 400) == 100 and F(100, 2000) == F(1, 20)  # B7
for n in range(1, 4):  # B7(1) を小さい例で（公平な硬貨、k=n..9）
    for ep in (F(1, 5), F(1, 3)):
        pr = sum(q for w, q in paths(9, (1, 0)) if max(abs(F(sum(w[:k]), k) - H) for k in range(n, 10)) >= ep)
        assert pr <= F(1, 4) / (n * ep**2)
p0 = {0: F(1, 2), 1: F(1, 4), 2: F(1, 4)}  # B8 の式とマルチンゲール（離散の例で）
p1 = {0: F(1, 4), 1: F(1, 4), 2: F(1, 2)}
for pp in (H, F(1, 5)):
    for n in range(4):
        for w in product(p0, repeat=n):
            post = lambda z: pp * prod((p1[t] for t in z), start=F(1)) / (
                pp * prod((p1[t] for t in z), start=F(1)) + (1 - pp) * prod((p0[t] for t in z), start=F(1)))
            pi_ = post(w)
            L = prod((p1[t] / p0[t] for t in w), start=F(1))
            assert pi_ == pp * L / (1 - pp + pp * L)
            assert sum((pi_ * p1[t] + (1 - pi_) * p0[t]) * post(w + (t,)) for t in p0) == pi_
assert F(5, 95) == F(1, 19) and round(1 / 19, 3) == 0.053

# ---------- 演習 C ----------
for k in range(2, 30):  # C1(4)
    assert F(k * k - 1, k * k) - (1 - F(1, k * k)) == 0
for m_ in range(1, 20):  # k=m+1,...,200 のすべてで X_k=-1 となる確率は m/(m+1) より大きく、m とともに 1 に近づく
    assert prod(1 - F(1, k * k) for k in range(m_ + 1, 201)) == F(m_ * 201, (m_ + 1) * 200) > F(m_, m_ + 1)
lp = lambda t: log(t) if t > 1 else 0.0  # C2(2)
grid = [i / 20 for i in range(1, 400)]
assert all(a * lp(b) <= a * lp(a) + b / e + 1e-12 for a in grid[::3] for b in grid[::3])
assert isclose(1 * log(e), 0 + e / e)  # x=1, y=e で等号
for n in range(1, 12):  # C2(5)、cor:maxp の後の式：分布から期待値を計算する
    ex = ent = ent_star = 0.0
    for w, q in paths(n, (2, 0)):
        x = [prod(w[:k]) for k in range(n + 1)]
        ex += float(q) * max(x)
        ent += float(q) * x[-1] * lp(x[-1])
        ent_star += float(q) * x[-1] * lp(max(x))
    assert isclose(ex, 1 + n / 2) and isclose(ent, n * log(2)) and isclose(ent_star, ent)
    assert ex <= 1 + ent_star and ex <= e / (e - 1) * (1 + ent)
for n in range(1, 11):  # C2(1)(3) を X=|S| で
    ex = ent = ent_star = 0.0
    for w, q in paths(n):
        x = [abs(sum(w[:k])) for k in range(n + 1)]
        ex += float(q) * max(x)
        ent += float(q) * x[-1] * lp(x[-1])
        ent_star += float(q) * x[-1] * lp(max(x))
    assert ex <= 1 + ent_star + 1e-12 and ex <= e / (e - 1) * (1 + ent)
for a0, a1 in ((1, 1), (1, F(3, 2)), (F(5, 2), 9)):  # C3(2)
    assert F(a1 - a0) / F(a1) ** 2 <= 1 / F(a0) - 1 / F(a1)
p3 = F(1, 3)  # C3(1)(2)(4)：直前の患者が奏効したら続け、しなければ 1 人おく割付け。k=1..8 を数え上げる
for K3 in (F(2, 9), F(1, 2), F(1)):
    for n in range(1, 9):
        m2 = br = n2 = mean = F(0)
        for w, q in paths(n, (1, 0), p3):
            M = Mk = A3 = N3 = F(0)
            h, stop = 1, False
            for v in w:
                a_new = A3 + p3 * (1 - p3) * h
                N3 += h * (v - p3) / (1 + a_new)
                M += h * (v - p3)
                stop = stop or a_new > K3  # tau_K <= k-1
                if not stop:
                    Mk += h * (v - p3)
                    brk = a_new
                A3 = a_new
                h = 1 if (h == 0 or v == 1) else 0  # 次の割付けは過去だけで決まる
            m2 += q * Mk**2
            br += q * (brk if p3 * (1 - p3) <= K3 else 0)
            n2 += q * N3**2
            mean += q * M
        assert m2 == br <= K3 and n2 <= 1 and mean == 0
for xs in ((1, 4, 6), (0, 1, 1, 7), (2, 3, 5, 8, 13)):  # C4(5)
    n = len(xs)
    mu = F(sum(xs), n)
    assert F(1, n * (n - 1)) * sum((a - b) ** 2 for a, b in combinations(xs, 2)) == sum((a - mu) ** 2 for a in xs) / (n - 1)
for z in permutations((0, 1, 3)):  # C4(1)：並べ替えで U_3, U_4 が変わらない
    h = lambda a, b: abs(a - b)
    U = lambda v: sum(h(a, b) for a, b in combinations(v, 2))
    assert U(z) == U((0, 1, 3)) and U(z + (7,)) == U((0, 1, 3, 7))
for n in range(1, 9):  # C5(2)(3)：Θ が Be(2,3) の交換可能な列
    for m in range(0, n + 1):
        for s in range(n + 1):
            for k in range(m + 1):
                ratio = F(comb(n - m, s - k), comb(n, s)) if 0 <= s - k <= n - m else F(0)
                f1 = prod((s - i for i in range(k)), start=1)
                f2 = prod((n - s - i for i in range(m - k)), start=1)
                assert ratio == F(f1 * f2, prod((n - i for i in range(m)), start=1))
n, m = 5, 2
for x in product((0, 1), repeat=m):
    for s in range(n + 1):
        j = sum(beta(2 + s, 3 + n - s) / beta(2, 3) for y in product((0, 1), repeat=n - m) if sum(x) + sum(y) == s)
        t = comb(n, s) * beta(2 + s, 3 + n - s) / beta(2, 3)
        k = sum(x)
        assert j == t * (F(comb(n - m, s - k), comb(n, s)) if 0 <= s - k <= n - m else 0)
cov = beta(4, 3) / beta(2, 3) - (beta(3, 3) / beta(2, 3)) ** 2
assert cov == F(1, 25) == F(6, 25 * 6)  # Var(Be(2,3))
assert 0 - H * H == F(-1, 4)

# ---------- 演習 D ----------
assert abs(sum(1 / k**2 for k in range(1, 200001)) - pi**2 / 6) < 1e-5
h100 = sum(1 / k for k in range(1, 101))
assert round(h100, 1) == 5.2 and round(0.3 * h100, 1) == 1.6 and round(0.7 * h100, 1) == 3.6  # D1(4) 最初の一手
logis = lambda x: 1 / (1 + e ** (-0.5 * x))
dist = 2 * log(27 / 7)
assert isclose(logis(-2 * log(9) + dist), 0.3) and isclose(logis(-2 * log(9)), 0.1) and round(dist, 1) == 2.7
assert round(2 * (3 * 1.099 - 1.946), 1) == 2.7 and 0.3 * h100 < dist < 0.3 * h100 * 2  # a=1 では届かず、a=2 では届きうる
for p in (F(3, 10), F(1, 2)):  # eq:03-rm の展開
    for h in (F(1, 5), F(3, 4)):
        for a in (F(1, 2), F(2)):
            z, d = F(3), F(3)
            lhs = h * (d - a * (1 - p)) ** 2 + (1 - h) * (d + a * p) ** 2
            assert lhs == d * d - 2 * a * d * (h - p) + a * a * (h * (1 - p) ** 2 + (1 - h) * p * p)
            assert h * (1 - p) ** 2 + (1 - h) * p * p <= 1

print("check_ch03: all assertions passed")
