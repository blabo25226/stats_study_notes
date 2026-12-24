"""PR3 第2章「離散時間マルチンゲール I：定義と任意停止」の本文と解答に出る数値・有限の反例・恒等式を
assert で確かめる。

使い方: python verify/check_ch02.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（実験は sim_ch02.py）。有限の確率空間は分数で厳密に数え上げ、無限級数と待ち時間は
線形方程式の厳密解か、残りの確率が十分小さくなるまでの和で調べる。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
有限の例と有限個の母数しか調べていないので、一般の主張の証明の代わりにはならない。
"""
from fractions import Fraction as F
from itertools import product
from math import comb, exp, log, sqrt, cosh, pi

H = F(1, 2)


def paths(n, vals=(1, -1), p=H):
    """長さ n の結果と確率。vals[0] の確率が p"""
    for w in product(vals, repeat=n):
        k = sum(1 for x in w if x == vals[0])
        yield w, p**k * (1 - p) ** (n - k)


def S(w, n):
    return sum(w[:n])


def cond_step(f, w, vals=(1, -1), p=H):
    """E[f(過去, 次)|過去=w]"""
    return p * f(w + (vals[0],)) + (1 - p) * f(w + (vals[1],))


def is_mart(f, n, vals=(1, -1), p=H, rel=lambda a, b: a == b):
    """長さ n 未満のすべての過去で E[f(next)|past] rel f(past)"""
    return all(rel(cond_step(f, w, vals, p), f(w)) for m in range(n) for w in product(vals, repeat=m))


ge, le = (lambda a, b: a >= b), (lambda a, b: a <= b)

# ---------- 2.1 ex:three、cex:notmart、prop:convex ----------
for p in (F(1, 3), F(3, 5)):
    r = (1 - p) / p
    assert is_mart(lambda w: r ** sum(w), 6, p=p)
    assert is_mart(lambda w: sum(w) - len(w) * (2 * p - 1), 6, p=p)
X = lambda w: 0 if len(w) == 0 else (w[0] if len(w) == 1 else 2 * w[0])
assert not is_mart(X, 3)
assert all(sum(q * X(w) for w, q in paths(n)) == 0 for n in range(4))
assert is_mart(lambda w: F(sum(w) ** 2), 6, rel=ge) and not is_mart(lambda w: F(sum(w) ** 2), 6)
assert is_mart(lambda w: sum(w) ** 2 - len(w), 6)
seq = [min(n - 2, 0) for n in range(6)]
assert seq == sorted(seq) and [x * x for x in seq] == [4, 1, 0, 0, 0, 0]

# ---------- 2.2 変換、停止 ----------
def transform(h, w):
    """h(過去, k) = H_k"""
    return sum(h(w[: k - 1]) * w[k - 1] for k in range(1, len(w) + 1))


def first(w, cond):
    """cond(S_n) をみたす最初の n。なければ None"""
    s = 0
    if cond(0):
        return 0
    for n, x in enumerate(w, 1):
        s += x
        if cond(s):
            return n
    return None


assert is_mart(lambda w: transform(lambda past: 3 * sum(past) + 1, w), 6)      # 可予測
assert all(sum(w[k] * w[k] for k in range(5)) == 5 for w in product((1, -1), repeat=5))  # H_n=xi_n


def stopped(w, cond):
    t = first(w, cond)
    return S(w, len(w) if t is None else t)


assert is_mart(lambda w: stopped(w, lambda s: s == 2), 8)
# fig:02-stop の道
fig = (1, -1, -1, 1, 1, 1, -1, -1, 1, -1)
assert [S(fig, n) for n in range(11)] == [0, 1, 0, -1, 0, 1, 2, 1, 0, 1, 0] and first(fig, lambda s: s == 2) == 6

# ---------- 2.3 ドゥーブ分解 ----------
p = F(1, 3)
eta = (1, 0)
A = lambda w: p * sum(2 * sum(w[:k]) + 1 for k in range(len(w)))               # enshu:02-A2
assert is_mart(lambda w: sum(w) ** 2 - A(w), 6, vals=eta, p=p)
assert is_mart(lambda w: sum(w) - len(w) * p, 6, vals=eta, p=p)
M = lambda w: sum(w) - len(w) * p
br = lambda w: sum((x - p) ** 2 for x in w)
assert is_mart(lambda w: M(w) ** 2 - len(w) * p * (1 - p), 6, vals=eta, p=p)   # <M>
assert is_mart(lambda w: M(w) ** 2 - br(w), 6, vals=eta, p=p)                  # [M]
for lam in (H, F(3), F(-2)):                                                   # 引いてマルチンゲールになる過程は、ほかにもある
    assert is_mart(lambda w: M(w) ** 2 - lam * br(w) - (1 - lam) * len(w) * p * (1 - p), 6, vals=eta, p=p)
assert len({br(w) for w in product(eta, repeat=3)}) > 1                        # [M] は定数でない
assert len({sum((x - H) ** 2 for x in w) for w in product(eta, repeat=3)}) == 1
assert sum(q * sum(w) ** 2 for w, q in paths(2, eta)) == F(3, 2) == sum(q * (1 + w[0]) for w, q in paths(2, eta))

# ---------- 2.4 有界な停止時刻 ----------
def tau_cap(w, cond, N):
    t = first(w[:N], cond)
    return N if t is None else t


t4 = lambda w: tau_cap(w, lambda s: abs(s) == 2, 4)
assert sum(q * t4(w) for w, q in paths(4)) == 3 == sum(q * S(w, t4(w)) ** 2 for w, q in paths(4))
assert sum(q * max(w[0], 0) for w, q in paths(1)) == H                          # 停止時刻でない tau


def is_stopping(t, n, vals=(1, -1)):
    """{t=m} が F_m に入ること。長さ n の道 w で t(w)=m なら、時刻 m まで同じ道でも t=m"""
    val = {w: t(w) for w in product(vals, repeat=n)}
    seen = {}
    for w, m in val.items():
        seen.setdefault((m, w[:m]), 0)
        seen[m, w[:m]] += 1
    return all(c == len(vals) ** (n - m) for (m, _), c in seen.items())


def check_ost(f, sig, tau, n, vals=(1, -1), p=H):
    """thm:ost：sig<=tau<=n のとき、F_sig の原子（sig までの道）ごとに E[f(tau);原子]=E[f(sig);原子]"""
    assert is_stopping(sig, n, vals) and is_stopping(tau, n, vals)
    d = {}
    for w, q in paths(n, vals, p):
        s, t = sig(w), tau(w)
        assert s <= t <= n
        d[w[:s]] = d.get(w[:s], 0) + q * (f(w[:t]) - f(w[:s]))
    assert len({len(k) for k in d}) > 1                                        # sig が定数でない
    return all(x == 0 for x in d.values())


NN = 7
assert check_ost(lambda w: F(sum(w) ** 2 - len(w)), lambda w: tau_cap(w, lambda s: abs(s) == 1, NN) if w[0] == 1 else
                 tau_cap(w, lambda s: s in (-2, 1), NN), lambda w: tau_cap(w, lambda s: s in (-3, 2), NN), NN)
for p_ in (F(1, 3), F(3, 5)):
    r_ = (1 - p_) / p_
    sg_, ta_ = (lambda w: tau_cap(w, lambda s: s in (-1, 2), NN)), (lambda w: tau_cap(w, lambda s: s in (-3, 2), NN))
    assert check_ost(lambda w: r_ ** sum(w), sg_, ta_, NN, p=p_)
    assert not check_ost(lambda w: F(sum(w)), sg_, ta_, NN, p=p_)              # マルチンゲールでない S では破れる
assert not is_stopping(lambda w: 1 if w[0] == 1 else 0, 3)                      # 停止時刻でない tau を見分ける

# ---------- 2.5 水準1、2倍賭け ----------
def level1(nmax):
    """P(tau=n), P(tau>n), E[-S_n; tau>n]、漸化式"""
    d = {0: F(1)}
    pt, surv, depth = [F(0)], [F(1)], [F(0)]
    for n in range(1, nmax + 1):
        e = {}
        for s, q in d.items():
            for x in (1, -1):
                e[s + x] = e.get(s + x, 0) + q / 2
        pt.append(e.pop(1, F(0)))
        d = e
        surv.append(sum(d.values()))
        depth.append(sum(-s * q for s, q in d.items()))
    return pt, surv, depth


pt, surv, depth = level1(100)
assert all(depth[n] == 1 - surv[n] for n in range(101))                        # 0=P(tau<=n)-E[|S_n|;tau>n]
assert all(surv[n] == F(comb(n, n // 2), 2**n) for n in range(101))
assert all(surv[n] >= F(1, 2**n) for n in range(101))
for n, a, b in [(1, .5, 1), (2, .5, 1), (4, .375, 1.667), (9, .2461, 3.063), (16, .1964, 4.092), (25, .1550, 5.452),
                (49, .1123, 7.907), (64, .0993, 9.066), (100, .0796, 11.565)]:  # fig:02-level1
    assert abs(float(surv[n]) - a) < 6e-5 and abs(float(depth[n] / surv[n]) - b) < 6e-4
assert pt[1] == H and pt[3] == F(1, 8) and pt[5] == F(1, 16) and pt[2] == pt[4] == 0
ptf, _, _ = pt, surv, depth
for s in (0.3, 0.7):                                                            # enshu:02-B3(1)、eq:02-level1
    g = sum(float(q) * s**n for n, q in enumerate(pt))
    assert abs(g - (1 - sqrt(1 - s * s)) / s) < 1e-12
th = 1.2
assert abs(sum(float(q) * cosh(th) ** (-n) for n, q in enumerate(pt)) - exp(-th)) < 1e-12
gs = [(1 / s) * (sqrt((1 + s) / (1 - s)) - 1) for s in (.9, .99, .999, .9999)]
assert gs == sorted(gs) and gs[-1] > 100
for s in (.5, .9):
    G = (1 - sqrt(1 - s * s)) / s
    assert abs((1 - G) / (1 - s) - (1 / s) * (sqrt((1 + s) / (1 - s)) - 1)) < 1e-12


def bet(c, w):
    """enshu:02-B7 の W_n。c=2 は cex:double"""
    tot, k = F(0), 0
    for k, x in enumerate(w):
        tot += c**k * x
        if x == 1:
            break
    return tot


for c in (F(2), F(3, 2), F(3)):
    assert is_mart(lambda w: bet(c, w), 7)
    for t in range(1, 8):
        w = (-1,) * (t - 1) + (1,)
        assert bet(c, w) == ((c - 2) * c ** (t - 1) + 1) / (c - 1)
assert all(bet(F(2), (-1,) * (t - 1) + (1,)) == 1 for t in range(1, 9))
assert all(bet(F(2), (-1,) * n) == -(2**n - 1) for n in range(9))
c = F(3, 2)
assert abs(float(sum(c ** (k - 1) * F(1, 2**k) for k in range(1, 200)) - 1 / (2 - c))) < 1e-12
assert abs(float(sum((c / 2) ** (k - 1) for k in range(1, 200)) - 2 / (2 - c))) < 1e-12

# ---------- 2.6 ワルド ----------
mu, v = F(7, 2), F(91, 6) - F(49, 4)
assert v == F(35, 12) and mu * 6 == 21 == 5 * 3 + 6 and v * 6 == F(35, 2)
# さいころ：E[(S_tau-mu tau)^2] を1段階ずつの方程式で。a=E[Y]=E[(xi-mu)] 条件付き
m1 = sum((x - mu) for x in range(1, 6)) / F(6)      # E[Y; 6でない]
e1 = F(0)                                           # E[M_tau]=sum E[Y]+(5/6)e1 → 0
e2 = (sum((x - mu) ** 2 for x in range(1, 7)) / F(6) + 2 * m1 * e1) / F(1, 6)
assert e2 == F(35, 2)
# enshu:02-A4：指数分布。tau=k の前は c 以下で条件付け
for lam, cc in ((1.0, 0.7), (2.0, 0.9)):
    q = exp(-lam * cc)
    Ele = (1 / lam - q * (cc + 1 / lam)) / (1 - q)              # E[xi|xi<=c]
    E2le = (2 / lam**2 - q * ((cc + 1 / lam) ** 2 + 1 / lam**2)) / (1 - q)
    Et = 1 / q
    assert abs((Et - 1) * Ele + cc + 1 / lam - exp(lam * cc) / lam) < 1e-10
    # Y=xi-1/lam, E[M^2] = E[Y^2] + 2 E[Y;xi<=c]*E[M] + (1-q)E[M^2]、E[M]=0
    EY2 = (1 - q) * (E2le - 2 * Ele / lam + 1 / lam**2) + q * (cc**2 + 1 / lam**2)
    assert abs(EY2 - 1 / lam**2) < 1e-10 and abs(EY2 / q - exp(lam * cc) / lam**2) < 1e-9


# ---------- 2.7 破産問題 ----------
def solve(Am, bm):
    """分数のガウスの消去法"""
    n = len(Am)
    Mx = [row[:] + [b] for row, b in zip(Am, bm)]
    for i in range(n):
        j = next(k for k in range(i, n) if Mx[k][i] != 0)
        Mx[i], Mx[j] = Mx[j], Mx[i]
        Mx[i] = [x / Mx[i][i] for x in Mx[i]]
        for k in range(n):
            if k != i and Mx[k][i] != 0:
                f = Mx[k][i]
                Mx[k] = [x - f * y for x, y in zip(Mx[k], Mx[i])]
    return [r[-1] for r in Mx]


def exit_moments(a, b, p):
    """0 から出発。戻り値 P(b), E[tau], E[tau^2], E[tau; S=b]。1歩の方程式の厳密解"""
    st = list(range(-a + 1, b))
    idx = {s: i for i, s in enumerate(st)}
    n = len(st)
    Am = [[F(0)] * n for _ in st]
    for s in st:
        Am[idx[s]][idx[s]] += 1
        for x, q in ((1, p), (-1, 1 - p)):
            if s + x in idx:
                Am[idx[s]][idx[s + x]] -= q
    h = solve(Am, [p if s + 1 == b else F(0) for s in st])
    t = solve(Am, [F(1)] * n)
    nb = lambda f, s: p * (f[idx[s + 1]] if s + 1 in idx else 0) + (1 - p) * (f[idx[s - 1]] if s - 1 in idx else 0)
    t2 = solve(Am, [1 + 2 * nb(t, s) for s in st])
    tb = solve(Am, [h[idx[s]] for s in st])
    i = idx[0]
    return h[i], t[i], t2[i], tb[i]


def ruin(a, b, p):
    if p == H:
        return F(a, a + b), F(a * b)
    r = (1 - p) / p
    x = (1 - r**a) / (1 - r ** (a + b))
    return x, ((a + b) * x - a) / (2 * p - 1)


for a, b in ((1, 1), (3, 5), (4, 4), (10, 10), (2, 7)):
    for p in (H, F(18, 38), F(2, 3), F(1, 3)):
        P, T, T2, Tb = exit_moments(a, b, p)
        assert (P, T) == ruin(a, b, p)
        assert T <= (a + b) / p ** (a + b)
        if p == H:
            assert T2 - T**2 == F(a * b * (a * a + b * b - 2), 3)             # enshu:02-C3(3)
            assert Tb / P == F(b * (b + 2 * a), 3)                             # 同(4)
P, T = ruin(10, 10, F(18, 38))
assert round(float(P), 3) == 0.259 and round(float(T), 1) == 91.8 and round(18 / 38, 3) == 0.474
assert abs(1.2346**2 - 1.5242) < 1e-4 and abs(1.5242**2 - 2.3231) < 1e-4 and abs(2.3231 * 1.2346 - 2.868) < 2e-4
assert abs(1 / 3.868 - 0.2585) < 1e-4 and abs(19 * (10 - 20 * 0.2585) - 91.77) < 0.01
assert ruin(3, 5, H) == (F(3, 8), 15) and ruin(3, 5, F(2, 3)) == (F(224, 255), F(1027, 85))
# enshu:02-B2
for p in (F(1, 3), F(2, 5)):
    x, _ = ruin(300, 3, p)
    assert abs(float(x - (p / (1 - p)) ** 3)) < 1e-12
x, T = ruin(200, 3, F(3, 5))
assert abs(float(x) - 1) < 1e-12 and abs(float(T) - 15) < 1e-9

# ---------- 2.8 文字列 ----------
def star(x, y):
    return sum(2**i for i in range(1, len(x) + 1) if x[-i:] == y[:i])


def wait(words, p=H):
    """KMP 型の状態の方程式。戻り値 E[tau], words[0] が先に現れる確率"""
    st = {""}
    for w in words:
        st |= {w[:i] for i in range(len(w))}
    st = sorted(st - set(words))
    idx = {s: i for i, s in enumerate(st)}

    def nxt(s, ch):
        z = s + ch
        while z not in idx and z not in words:
            z = z[1:]
        return z

    n = len(st)
    Am = [[F(0)] * n for _ in st]
    b1, b2 = [F(1)] * n, [F(0)] * n
    for s in st:
        Am[idx[s]][idx[s]] += 1
        for ch, q in (("1", p), ("0", 1 - p)):
            z = nxt(s, ch)
            if z in idx:
                Am[idx[s]][idx[z]] -= q
            elif z == words[0]:
                b2[idx[s]] += q
    return solve(Am, b1)[idx[""]], solve(Am, b2)[idx[""]]


for k in range(1, 6):
    for w in map("".join, product("01", repeat=k)):
        assert wait([w])[0] == star(w, w)                                      # prop:pattern
assert [star(w, w) for w in ("11", "10", "101", "111", "110")] == [6, 4, 10, 14, 8]
for p in (F(1, 3), F(3, 5)):
    q = 1 - p
    pr = {"1": p, "0": q}
    for w in ("101", "110", "111", "1111", "10010"):
        val = F(0)
        for i in range(1, len(w) + 1):
            if w[:i] == w[-i:]:
                z = F(1)
                for ch in w[:i]:
                    z /= pr[ch]
                val += z
        assert wait([w], p)[0] == val
    assert wait(["101"], p)[0] == 1 / p + 1 / (p * p * q) and wait(["110"], p)[0] == 1 / (p * p * q)
    assert wait(["111"], p)[0] == sum(p**-i for i in (1, 2, 3))
words3 = ["".join(x) for x in product("01", repeat=3)]
for w in words3:
    for u in words3:
        if w != u:
            T, Pw = wait([w, u])
            assert T == Pw * star(w, w) + (1 - Pw) * star(u, w) == Pw * star(w, u) + (1 - Pw) * star(u, u)
assert star("011", "110") == 6 and star("110", "011") == 2 and wait(["110", "011"]) == (F(13, 2), F(1, 4))
undecided = 0                                                                   # enshu:02-C2(4)
for w in map("".join, product("01", repeat=12)):
    i, j = w.find("110"), w.find("011")
    if i < 0 and j < 0:
        undecided += 1
        assert w == "1" * 12 or "11" not in w                                   # どちらも出ていない道
    else:                                                                       # 110 が先 <=> はじめの2回が 11
        assert (j < 0 or 0 <= i < j) == (w[:2] == "11")
        assert i != j
assert undecided == 1 + 377                                                     # 11 を含まない長さ12の列はフィボナッチ数の 377 個


def fortune(w, out):
    """fig:02-gamblers：各客の最後の持ち金"""
    res = []
    for j in range(len(out)):
        v_ = 1
        for i, ch in enumerate(out[j: j + len(w)]):
            v_ = 2 * v_ if ch == w[i] else 0
            if v_ == 0:
                break
        res.append(v_)
    return res


assert fortune("101", "01101") == [0, 0, 8, 0, 2]

# ---------- 2.9 逐次検定 ----------
P0, T0 = ruin(4, 4, F(1, 3))
P1, T1 = ruin(4, 4, F(2, 3))
alpha, beta = P0, 1 - P1
assert alpha == beta == F(1, 17) and T0 == T1 == F(180, 17) and alpha == (1 - beta) / 16 and beta == F(1, 16) * (1 - alpha)
maj = lambda n: sum(comb(n, k) * F(1, 3) ** k * F(2, 3) ** (n - k) for k in range((n + 1) // 2, n + 1))
assert min(n for n in range(1, 60, 2) if maj(n) <= alpha) == 21
assert round(float(maj(19)), 3) == 0.065 and round(float(maj(21)), 3) == 0.056 and all(maj(n) > alpha for n in range(1, 20, 2))
# 飛び越しのある場合：成功確率 1/4 と 1/2。ワルドの不等式を数値で確かめる
def sprt(p0, p1, lo, up, truth, nmax=4000):
    d, acc, rej = {(0): 1.0}, 0.0, 0.0
    a, b = log(p1 / p0), log((1 - p1) / (1 - p0))
    d = {(0, 0): 1.0}
    for n in range(nmax):
        e = {}
        for (k, m), q in d.items():
            for z, pr_ in (((k + 1, m), truth), ((k, m + 1), 1 - truth)):
                L = z[0] * a + z[1] * b
                if L >= log(up):
                    rej += q * pr_
                elif L <= log(lo):
                    acc += q * pr_
                else:
                    e[z] = e.get(z, 0) + q * pr_
        d = e
        if sum(d.values()) < 1e-14:
            break
    return rej, acc


al, _ = sprt(.25, .5, .1, 10, .25)
_, be = sprt(.25, .5, .1, 10, .5)
assert al < (1 - be) / 10 - 1e-4 and be < .1 * (1 - al) - 1e-4

# ---------- 演習 ----------
# enshu:02-A1
f1 = lambda w: F(sum(w) ** 3)
assert not is_mart(f1, 5, rel=ge) and not is_mart(f1, 5, rel=le)
assert is_mart(lambda w: sum(w) ** 3 - 3 * len(w) * sum(w), 6)
mx = lambda w: F(max(S(w, n) for n in range(len(w) + 1)))
assert is_mart(mx, 6, rel=ge) and not is_mart(mx, 6)
assert is_mart(lambda w: F(4, 5) ** len(w) * F(2) ** sum(w), 6)
# enshu:02-A3
t3 = lambda w: tau_cap(w, lambda s: s == 1, 3)
dist = {}
for w, q in paths(3):
    dist[S(w, t3(w))] = dist.get(S(w, t3(w)), 0) + q
assert dist == {1: F(5, 8), -1: F(2, 8), -3: F(1, 8)}
for x in (1, -1):
    assert sum(q * S(w, t3(w)) for w, q in paths(3) if w[0] == x) / H == x
assert sum(q * max(S(w, n) for n in range(4)) for w, q in paths(3)) == 1
# enshu:02-B5(2)：sigma は「2に届く時刻」（無限もありうる）、tau は「-1 か 3」と 6 の小さいほう
N = 6
sg = lambda w: first(w, lambda s: s == 2)
tt = lambda w: tau_cap(w, lambda s: s in (-1, 3), N)
cell = {}
for w, q in paths(N):
    s = sg(w)
    key = w[:s] if s is not None else w          # F_sigma の原子（sigma>N では時刻 N までの道で細かくしても等式は成り立つ）
    c0, c1, c2 = cell.get(key, (0, 0, 0))
    m = tt(w) if s is None else min(s, tt(w))
    cell[key] = (c0 + q, c1 + q * S(w, tt(w)), c2 + q * S(w, m))
assert all(c1 == c2 for _, c1, c2 in cell.values())
# enshu:02-B6(3)
Xp = lambda w: F(2) ** len(w) * (1 if all(w) else 0)
assert is_mart(Xp, 7, vals=(1, 0))
# enshu:02-B8
for p in (H, F(1, 3), F(4, 5)):
    ET = ES = ER = F(0)
    for w, q in paths(4, eta, p):
        t = 2 if w[0] == w[1] == 1 else 4
        ET += q * t
        ES += q * sum(w[:t])
        ER += q * F(sum(w[:t]), t)
    assert ET == 4 - 2 * p * p and ES == p * ET == 4 * p - 2 * p**3 and ER == p + p * p * (1 - p) / 2
    if p == H:
        assert ER == F(9, 16)
# enshu:02-C1(1)：H は可予測、M は偏った硬貨
p = F(1, 3)
h = lambda past: 2 + sum(past)
lhs = sum(q * sum(h(w[:k]) * (w[k] - p) for k in range(5)) ** 2 for w, q in paths(5, eta, p))
rhs = sum(q * sum(h(w[:k]) ** 2 * p * (1 - p) for k in range(5)) for w, q in paths(5, eta, p))
assert lhs == rhs
assert abs(sum(1 / k**2 for k in range(1, 200001)) - pi**2 / 6) < 1e-5
# enshu:02-C1(3)：<M> がランダムな例。M_n = sum h(過去)(eta_k-p)、tau は成功が2回になる時刻と 6 の小さいほう
MM = lambda w: sum(h(w[:k]) * (w[k] - p) for k in range(len(w)))
QQ = lambda w: sum(h(w[:k]) ** 2 * p * (1 - p) for k in range(len(w)))
tc = lambda w: tau_cap(w, lambda s: s == 2, 6)
assert is_stopping(tc, 6, eta)
assert sum(q * MM(w[: tc(w)]) for w, q in paths(6, eta, p)) == 0
assert sum(q * MM(w[: tc(w)]) ** 2 for w, q in paths(6, eta, p)) == sum(q * QQ(w[: tc(w)]) for w, q in paths(6, eta, p))
assert len({QQ(w[: tc(w)]) for w in product(eta, repeat=6)}) > 1
# enshu:02-C3(1)
assert is_mart(lambda w: sum(w) ** 4 - 6 * len(w) * sum(w) ** 2 + 3 * len(w) ** 2 + 2 * len(w), 7)


# enshu:02-C4：xi が 2,-1（平均0）と 3,1,-2 など
def walk_exit(vals, a, b):
    st = list(range(-a + 1, b))
    idx = {s: i for i, s in enumerate(st)}
    n = len(st)
    Am, hb = [[F(0)] * n for _ in st], [F(0)] * n
    for s in st:
        Am[idx[s]][idx[s]] += 1
        for x, q in vals:
            if s + x in idx:
                Am[idx[s]][idx[s + x]] -= q
            elif s + x >= b:
                hb[idx[s]] += q
    return solve(Am, hb)[idx[0]], solve(Am, [F(1)] * n)[idx[0]]


for vals in ([(2, F(1, 3)), (-1, F(2, 3))], [(3, F(1, 6)), (1, F(1, 4)), (-1, F(1, 4)), (-2, F(1, 4)), (0, F(1, 12))]):
    assert sum(q for _, q in vals) == 1
    mean = sum(x * q for x, q in vals)
    assert mean == 0
    var = sum(x * x * q for x, q in vals)
    cc = max(abs(x) for x, _ in vals)
    for a, b in ((2, 3), (5, 4), (1, 6), (20, 30)):
        P, T = walk_exit(vals, a, b)
        assert F(a, a + b + cc) <= P <= F(a + cc, a + b + cc)
        assert F(a * b) <= var * T <= (a + cc) * (b + cc)

# lem:geom：幾何的な評価（対称、a=b=2、r=4、epsilon=2^-4）
d = {0: 1.0}
out = []
for n in range(1, 41):
    e = {}
    for s, q in d.items():
        for x in (1, -1):
            if abs(s + x) < 2:
                e[s + x] = e.get(s + x, 0) + q / 2
    d = e
    out.append(sum(d.values()))
assert all(out[4 * m - 1] <= (1 - 2**-4) ** m for m in range(1, 11))

print("check_ch02: ok")
