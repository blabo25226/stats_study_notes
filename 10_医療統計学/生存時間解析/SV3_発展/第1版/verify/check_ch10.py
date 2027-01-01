"""SV3 第10章の検算。本文の数値・恒等式を、式の書き写しではない方法（全列挙・和の計算）で確かめる。

不一致があれば AssertionError で非0終了する。分数の厳密計算を使う。
"""
from fractions import Fraction as F
from itertools import product

one = F(1)


def prod(xs):
    r = F(1)
    for x in xs:
        r *= x
    return r


# ---------- 最初の例：400人全員の潜在的な結果 ----------
TYPES = [  # 人数, L1^0, L1^1, Y00, Y01, Y10, Y11
    (160, 0, 0, 0, 0, 0, 0),
    (80, 1, 0, 1, 0, 0, 0),
    (80, 1, 1, 1, 1, 1, 0),
    (80, 1, 1, 1, 1, 1, 1),
]
N = sum(t[0] for t in TYPES)
truth = {(a0, a1): F(sum(t[0] * t[3 + 2 * a0 + a1] for t in TYPES), N) for a0 in (0, 1) for a1 in (0, 1)}
assert truth[1, 1] - truth[0, 0] == F(-2, 5)
cnt, ev = {}, {}
for t in TYPES:
    for a0 in (0, 1):
        l = t[1 + a0]
        for a1 in (0, 1):
            pa1 = F(3, 4) if l else F(1, 4)
            m = t[0] * F(1, 2) * (pa1 if a1 else 1 - pa1)
            cnt[a0, l, a1] = cnt.get((a0, l, a1), 0) + m
            ev[a0, l, a1] = ev.get((a0, l, a1), 0) + m * t[3 + 2 * a0 + a1]
assert [cnt[k] for k in sorted(cnt)] == [60, 20, 30, 90, 90, 30, 20, 60]
assert [ev[k] for k in sorted(ev)] == [0, 0, 30, 60, 0, 0, 20, 30]


def rate(keys):
    return sum(ev[k] for k in keys) / sum(cnt[k] for k in keys)


crude = rate([(1, 0, 1), (1, 1, 1)]) - rate([(0, 0, 0), (0, 1, 0)])
assert crude == 0
pL = {l: sum(c for k, c in cnt.items() if k[1] == l) / N for l in (0, 1)}
assert pL[1] == F(1, 2)
adj = sum(pL[l] * (rate([(1, l, 1)]) - rate([(0, l, 0)])) for l in (0, 1))
assert adj == F(-1, 4)
for a in (0, 1):
    # g-formula
    tot = cnt_a = sum(c for k, c in cnt.items() if k[0] == a)
    g = sum(sum(cnt[a, l, b] for b in (0, 1)) / tot * rate([(a, l, a)]) for l in (0, 1))
    assert g == truth[a, a]
    # 重み（観測の組の割合から作る）
    num = den = 0
    for l in (0, 1):
        tot_l = cnt[a, l, 0] + cnt[a, l, 1]
        w = 1 / (F(tot, N) * cnt[a, l, a] / tot_l)
        num += w * ev[a, l, a]
        den += w * cnt[a, l, a]
    assert den == N and num / den == truth[a, a]


# ---------- 生存の g-formula と重み：小さい分布を全列挙（打ち切りあり） ----------
def check_survival():
    K = 2
    U = {0: F(1, 2), 1: F(1, 2)}

    def pL1(l, prevA, u, prevL):
        p = F(1, 4) + F(1, 4) * u - F(1, 8) * prevA + F(1, 8) * prevL
        return p if l else 1 - p

    def pA(a, l, prevA):
        p = F(1, 5) + F(2, 5) * l + F(1, 5) * prevA
        return p if a else 1 - p

    def pC(l):  # 打ち切られる確率
        return F(1, 10) + F(1, 5) * l

    def haz(u, l, a):
        return F(1, 10) + F(1, 5) * u + F(1, 5) * l - F(1, 20) * a

    strat = (1, 0)
    # 介入した世界の S^a(m)
    S = [F(1)]
    state = {(u, 0): U[u] for u in (0, 1)}  # (u, 直前のL)
    for k in range(K):
        new = {}
        pa = strat[k - 1] if k else 0
        for (u, lp), m in state.items():
            for l in (0, 1):
                q = m * pL1(l, pa, u, lp) * (1 - haz(u, l, strat[k]))
                new[u, l] = new.get((u, l), 0) + q
        state = new
        S.append(sum(state.values()))
    # 観測の分布を列挙： path = (l0,a0,l1,a1) と、終わり方
    obs = []  # (ls, as, status, prob)  status: ('event',k) / ('cens',k) / ('alive',K)
    def walk(u, k, ls, As, p):
        if k == K:
            obs.append((ls, As, ("alive", K), p))
            return
        for l in (0, 1):
            pl = p * pL1(l, As[-1] if As else 0, u, ls[-1] if ls else 0)
            for a in (0, 1):
                pa = pl * pA(a, l, As[-1] if As else 0)
                obs.append((ls + (l,), As + (a,), ("cens", k + 1), pa * pC(l)))
                h = haz(u, l, a)
                obs.append((ls + (l,), As + (a,), ("event", k + 1), pa * (1 - pC(l)) * h))
                walk(u, k + 1, ls + (l,), As + (a,), pa * (1 - pC(l)) * (1 - h))
    for u in (0, 1):
        walk(u, 0, (), (), U[u])
    assert sum(o[3] for o in obs) == 1

    def uncensored_to(o, j):  # 区間 j まで観察できた
        kind, k = o[2]
        return (kind == "alive") or (kind == "event") or k > j

    def at_risk(o, k):  # T>k かつ C_k=0
        kind, j = o[2]
        return kind == "alive" or j > k

    def P(cond):
        return sum(o[3] for o in obs if cond(o))

    # g-formula（観測分布だけから）
    def hist(o, k, ls):
        return at_risk(o, k) and o[0][: k + 1] == ls and o[1][:k] == strat[:k]

    def gform(m):
        total = F(0)
        for ls in product((0, 1), repeat=m):
            term = F(1)
            for k in range(m):
                sub = ls[: k + 1]
                base = P(lambda o: at_risk(o, k) and len(o[0]) > k and o[0][:k] == ls[:k] and o[1][:k] == strat[:k])
                full = P(lambda o: len(o[0]) > k and hist(o, k, sub))
                term *= full / base
                risk = P(lambda o: len(o[0]) > k and hist(o, k, sub) and o[1][k] == strat[k] and uncensored_to(o, k + 1))
                evn = P(lambda o: len(o[0]) > k and hist(o, k, sub) and o[1][k] == strat[k] and o[2] == ("event", k + 1))
                term *= 1 - evn / risk
            total += term
        return total

    # (H2)の成立: A_k は u を与えず L,過去の A だけで決まり、L は T^a に影響する部分を u と共有する。
    for m in (1, 2):
        assert gform(m) == S[m], (m, gform(m), S[m])

    # 重み
    def dk(k, lk, prevA, a):
        return pA(a, lk, prevA)

    for k in range(K):
        def F_R(o):
            return at_risk(o, k) and len(o[1]) > k and o[1][: k + 1] == strat[: k + 1] and uncensored_to(o, k + 1)

        def W(o):
            r = F(1)
            for j in range(k + 1):
                pa = o[1][j - 1] if j else 0
                r /= dk(j, o[0][j], pa, o[1][j]) * (1 - pC(o[0][j]))
            return r

        a_ = sum(o[3] * W(o) for o in obs if F_R(o))
        b_ = sum(o[3] * W(o) for o in obs if F_R(o) and o[2] == ("event", k + 1))
        assert a_ == S[k] and b_ == S[k] - S[k + 1]
        # 安定化した重み：定数倍でハザードは変わらない
        nu = prod(F(1, 3) if strat[j] else F(2, 3) for j in range(k + 1))
        assert (nu * b_) / (nu * a_) == (S[k] - S[k + 1]) / S[k]


check_survival()

# ---------- 例題10.1 ----------
S11 = F(9, 10) * (F(3, 4) * F(9, 10) + F(1, 4) * F(7, 10))
S00 = F(8, 10) * (F(1, 2) * F(8, 10) + F(1, 2) * F(6, 10))
assert S11 == F(765, 1000) and S00 == F(56, 100)

# ---------- 反例10.1：打ち切りが U に依る ----------
surv = {u: F(1, 2) * (1 - c) for u, c in ((1, F(1, 2)), (0, F(0)))}
h = (surv[1] * F(2, 5) + surv[0] * F(1, 10)) / (surv[1] + surv[0])
assert h == F(1, 5) and (F(2, 5) + F(1, 10)) / 2 == F(1, 4)


# ---------- 定理10.bias（全列挙） ----------
def bias(pi, p, e, b0, bU, bL, bA, b1):
    rows = []
    for u, a0, l, a1 in product((0, 1), repeat=4):
        pr = (pi if u else 1 - pi) * F(1, 2) * (p[a0, u] if l else 1 - p[a0, u]) * (e[l] if a1 else 1 - e[l])
        y = b0 + bU * u + bL * l + bA * a0 + b1 * a1
        assert 0 <= y <= 1
        rows.append((u, a0, l, a1, pr, y))

    def E(cond, fn):
        return sum(r[4] * fn(r) for r in rows if cond(r)) / sum(r[4] for r in rows if cond(r))

    q = {a: pi * p[a, 1] + (1 - pi) * p[a, 0] for a in (0, 1)}
    truth_ = {}
    for a0, a1 in product((0, 1), repeat=2):
        truth_[a0, a1] = sum(
            (pi if u else 1 - pi) * (p[a0, u] if l else 1 - p[a0, u]) * (b0 + bU * u + bL * l + bA * a0 + b1 * a1)
            for u in (0, 1) for l in (0, 1))
    D = truth_[1, 1] - truth_[0, 0]
    assert D == bA + b1 + bL * (q[1] - q[0])
    un = E(lambda r: r[1] == 1 and r[3] == 1, lambda r: r[5]) - E(lambda r: r[1] == 0 and r[3] == 0, lambda r: r[5])
    strata = [E(lambda r: (r[1], r[2], r[3]) == (1, l, 1), lambda r: r[5]) - E(lambda r: (r[1], r[2], r[3]) == (0, l, 0), lambda r: r[5]) for l in (0, 1)]
    kap = {(a, l): E(lambda r: r[1] == a and r[2] == l, lambda r: r[0]) for a in (0, 1) for l in (0, 1)}
    for l in (0, 1):
        assert strata[l] == bA + b1 + bU * (kap[1, l] - kap[0, l])
    assert kap[1, 1] - kap[0, 1] == pi * (1 - pi) * (p[1, 1] * p[0, 0] - p[0, 1] * p[1, 0]) / (q[0] * q[1])
    return D, un, strata, kap


P_ = {(0, 0): F(2, 5), (0, 1): F(4, 5), (1, 0): F(1, 5), (1, 1): F(3, 5)}
D, un, strata, kap = bias(F(1, 2), P_, {0: F(1, 4), 1: F(3, 4)}, F(3, 10), F(3, 10), F(1, 5), F(-1, 10), F(-1, 10))
assert (D, un, strata) == (F(-6, 25), F(-1, 15), [F(-7, 40), F(-7, 40)])
assert kap[0, 1] == F(2, 3) and kap[1, 1] == F(3, 4)
# 演習 B2 の偏りの内訳（解答の和）
q0, q1 = [F(1, 2) * P_[a, 1] + F(1, 2) * P_[a, 0] for a in (0, 1)]
bL, bU = F(1, 5), F(3, 10)
r11 = q1 * F(3, 4) / (q1 * F(3, 4) + (1 - q1) * F(1, 4))
r00 = q0 * F(1, 4) / (q0 * F(1, 4) + (1 - q0) * F(3, 4))
v11 = kap[1, 1] * r11 + kap[1, 0] * (1 - r11)
v00 = kap[0, 1] * r00 + kap[0, 0] * (1 - r00)
assert strata[0] - D == F(13, 200) == -bL * (q1 - q0) + bU * (kap[1, 0] - kap[0, 0])
assert (-bL * (q1 - q0), bU * (kap[1, 0] - kap[0, 0])) == (F(1, 25), F(1, 40))
assert un - D == F(13, 75) == bL * ((r11 - r00) - (q1 - q0)) + bU * (v11 - v00)
assert (bL * ((r11 - r00) - (q1 - q0)), bU * (v11 - v00), bL * (r11 - r00)) == (F(8, 75), F(1, 15), F(1, 15))

# (H4) の反例：L0=1 の人の r を動かしても観測（L0=0 の処置 a の死亡 0.2）は同じで S^a(1) だけが変わる
assert [1 - (F(1, 5) + r) / 2 for r in (F(0), F(1))] == [F(9, 10), F(2, 5)]

# 時点が増える例（10回の決定）
assert round(float(F(4, 5) ** 10), 3) == 0.107 and round(float(F(5, 4) ** 10), 1) == 9.3
assert round(float(F(19, 20) ** 10), 2) == 0.60 and round(float(F(20, 19) ** 10), 1) == 1.7

P2 = {(0, 0): F(1, 5), (0, 1): F(2, 5), (1, 0): F(1, 10), (1, 1): F(1, 5)}
_, _, _, k2 = bias(F(1, 2), P2, {0: F(1, 4), 1: F(3, 4)}, F(3, 10), F(3, 10), F(1, 5), F(-1, 10), F(-1, 10))
assert k2[1, 1] == k2[0, 1]


# ---------- 安定化した重みの生存者平均 ----------
def surv_mean(pl1, d, S, cond=True):
    nu = {a: sum((pl1 if l else 1 - pl1) * (d[l] if a else 1 - d[l]) for l in (0, 1)) for a in (0, 1)}
    num = den = 0
    for a, l in product((0, 1), repeat=2):
        pr = (pl1 if l else 1 - pl1) * (d[l] if a else 1 - d[l])
        w = nu[a] / (d[l] if a else 1 - d[l])
        s = S[a, l] if cond else 1
        num += pr * s * w
        den += pr * s
    return num / den


S1 = {(0, 0): F(9, 10), (1, 0): F(9, 10), (0, 1): F(1, 2), (1, 1): F(9, 10)}
assert surv_mean(F(1, 2), {0: F(1, 5), 1: F(4, 5)}, S1) == F(40, 43)
S2 = {(0, 0): F(4, 5), (1, 0): F(4, 5), (0, 1): F(2, 5), (1, 1): F(4, 5)}
assert surv_mean(F(1, 2), {0: F(1, 4), 1: F(3, 4)}, S2) == F(14, 15)
assert surv_mean(F(1, 2), {0: F(1, 4), 1: F(3, 4)}, S2, cond=False) == 1


# ---------- 重みの分散：全列挙の期待値と2次の積率 ----------
def var_ipw(cells, c=None):
    """cells: (P(X=x), e, m)。1人分の AY*w の平均と分散を A,Y の全列挙で計算。"""
    m1 = m2 = 0
    for px, e, m in cells:
        w = 1 / e if c is None else min(1 / e, c)
        for a, y in product((0, 1), repeat=2):
            pr = px * (e if a else 1 - e) * (m if y else 1 - m)
            m1 += pr * a * y * w
            m2 += pr * (a * y * w) ** 2
    return m1, m2 - m1 ** 2


ex = [(F(1, 10), F(1, 100), F(3, 5)), (F(9, 10), F(1, 2), F(1, 5))]
mu, v = var_ipw(ex)
mu_c, v_c = var_ipw(ex, 10)
assert mu == F(24, 100) and v == F(636, 100) - F(576, 10000)
assert mu_c - mu == F(-54, 1000) and v_c == F(42, 100) - F(186, 1000) ** 2
assert abs((v / 1000) - F(63, 10000)) < F(1, 10000)
assert abs(v_c / 1000 + (mu_c - mu) ** 2 - F(33, 10000)) < F(1, 10000)
assert v / 10000 < v_c / 10000 + (mu_c - mu) ** 2
# 演習 B3
ex2 = [(F(1, 5), F(1, 20), F(1, 2)), (F(4, 5), F(1, 2), F(1, 10))]
mu, v = var_ipw(ex2)
mu_c, v_c = var_ipw(ex2, 5)
assert (mu, mu_c - mu) == (F(18, 100), F(-75, 1000))
assert v == F(21276, 10000) and v_c == F(273975, 1000000)
nstar = (v - v_c) / (mu_c - mu) ** 2
assert 329 < nstar < 330
# 正値性の破れ（反例）
assert F(9, 10) * F(1, 5) == F(18, 100)


# ---------- 競合事象：経路の全列挙 ----------
def cif(h1, h2, m):
    """区間ごとに競合事象→原因1の順。経路を全列挙して F1, F2, 生存を返す。"""
    F1 = F2 = F(0)
    alive = F(1)
    for _ in range(m):
        F2 += alive * h2
        F1 += alive * (1 - h2) * h1
        alive *= (1 - h2) * (1 - h1)
    assert F1 + F2 + alive == 1
    return F1, F2, alive


assert cif(F(1, 5), 0, 2)[0] == F(36, 100) and cif(F(1, 5), F(1, 2), 2)[0] == F(14, 100)
c, t = cif(F(3, 10), F(1, 5), 2), cif(F(3, 10), F(3, 5), 2)
assert (c[0], t[0]) == (F(3744, 10000), F(1536, 10000))
assert t[1] == F(768, 1000) and c[1] == F(312, 1000)
assert (t[0] - (c[0] + c[1]), t[0] + t[1] - c[0]) == (F(-5328, 10000), F(5472, 10000))
# 識別できない： p1=.1, p2=.5 で r を動かす
for r in (F(0), F(1, 5), F(1)):
    # J の型と d=0 の結果を列挙
    people = [(1, 1, F(1, 10)), (0, 0, F(4, 10)), (2, 1, F(1, 2) * r), (2, 0, F(1, 2) * (1 - r))]
    assert sum(p for j, y, p in people if j == 2) == F(1, 2) and sum(p for j, y, p in people if y) == F(1, 10) + r * F(1, 2)
assert F(1, 10) / (1 - F(1, 2)) == F(1, 5)


# ---------- 周辺構造モデルのハザード比の反例 ----------
def marg(hz):
    surv = [F(1, 2), F(1, 2)]
    out = []
    for _ in range(2):
        tot = sum(surv)
        out.append(sum(s * h for s, h in zip(surv, hz)) / tot)
        surv = [s * (1 - h) for s, h in zip(surv, hz)]
    return out


c, t = marg([F(4, 5), F(1, 5)]), marg([F(2, 5), F(1, 10)])
assert t[0] / c[0] == F(1, 2) and (c[1], t[1]) == (F(8, 25), F(11, 50))
assert round(float(t[1] / c[1]), 2) == 0.69


# ---------- 不死時間と clone-censor-weight：人数の全列挙 ----------
def ccw(N_, d1, groups):
    """groups: (3か月の生存者数, 始める確率, 区間2の死亡確率(始める), 同(始めない))"""
    res = {}
    for arm in (1, 0):
        w_ev = w_n = n_ev = n_n = F(0)
        for n, e, m1, m0 in groups:
            pr = e if arm else 1 - e
            k = n * pr
            d = k * (m1 if arm else m0)
            n_n += k
            n_ev += d
            w_n += k / pr
            w_ev += d / pr
        res[arm] = (1 - (1 - F(d1, N_)) * (1 - n_ev / n_n), 1 - (1 - F(d1, N_)) * (1 - w_ev / w_n), n_n, n_ev)
    return res


# 最初の不死時間の例（始める確率 1/2、死亡 0.1）
started = 900 * F(1, 2)
dead_s = started * F(1, 10)
assert dead_s / started == F(1, 10)
assert (100 + (900 - started) * F(1, 10)) / (1000 - started) == F(145, 550)
assert round(145 / 550, 3) == 0.264 and 1 - F(9, 10) ** 2 == F(19, 100)
# 例題10.2
r = ccw(1000, 100, [(300, F(2, 3), F(3, 10), F(3, 10)), (600, F(1, 3), F(1, 20), F(1, 20))])
assert r[1][0] == F(2575, 10000) and r[0][0] == F(19, 100)
assert r[1][1] == r[0][1] == F(22, 100) and (r[1][3], r[0][3]) == (70, 50)
# 演習 B4
r = ccw(2000, 200, [(600, F(1, 2), F(1, 5), F(2, 5)), (1200, F(1, 4), F(1, 20), F(1, 10))])
assert (r[1][2], r[1][3], r[0][2], r[0][3]) == (600, 75, 1200, 210)
assert r[1][0] == F(2125, 10000) and r[0][0] == F(2575, 10000)
assert r[1][1] == F(19, 100) and r[0][1] == F(28, 100)
naive = F(75, 600) - F(200 + 210, 1400)
assert round(float(naive), 3) == -0.168

# 演習 B1（重みつき）
ev1, n1 = 45 * 2 + 48 * F(5, 4), 150 * 2 + 480 * F(5, 4)
assert ev1 / n1 == F(1, 6) and 1 - F(9, 10) * (1 - ev1 / n1) == F(1, 4)
assert round(float(1 - F(9, 10) * (1 - F(93, 630))), 4) == 0.2329
# 演習 A1
assert (F(2, 10) * F(2, 10) + F(8, 10) * F(5, 10), F(6, 10) * F(1, 10) + F(4, 10) * F(3, 10)) == (F(44, 100), F(18, 100))

print("check_ch10: すべて合格")

# ---------- 追加の例：重み付きの数え方 ----------
n1 = F(1000) * F(1, 2) * F(9, 10)
l0, l1 = n1 * F(3, 4), n1 * F(1, 4)
k0, k1 = l0 * F(1, 2) * F(4, 5), l1 * F(1, 2) * F(1, 2)
w0, w1 = 1 / (F(1, 4) * F(4, 5)), 1 / (F(1, 4) * F(1, 2))
assert (k0, k1, w0, w1) == (135, F(225, 8), 5, 8)
assert k0 * w0 + k1 * w1 == 900
assert (k0 * F(1, 10) * w0 + k1 * F(3, 10) * w1) / 900 == F(3, 20)
assert round(float((k0 * F(1, 10) + k1 * F(3, 10)) / (k0 + k1)), 3) == 0.134
# 最初の例の安定化した重みと、累積回数モデル
nu1 = {a0: sum(cnt[a0, l, 1] for l in (0, 1)) / sum(cnt[a0, l, b] for l in (0, 1) for b in (0, 1)) for a0 in (0, 1)}
assert (nu1[0], nu1[1]) == (F(11, 20), F(9, 20))
wn, wd = {}, {}
for (a0, l, a1), c_ in cnt.items():
    d1 = F(3, 4) if l else F(1, 4)
    sw = (nu1[a0] if a1 else 1 - nu1[a0]) / (d1 if a1 else 1 - d1)
    wn[a0, a1] = wn.get((a0, a1), 0) + sw * ev[a0, l, a1]
    wd[a0, a1] = wd.get((a0, a1), 0) + sw * c_
assert sum(wd.values()) == N
assert [wd[k] for k in sorted(wd)] == [90, 110, 110, 90]
assert [wn[k] / wd[k] for k in sorted(wn)] == [F(3, 5), F(2, 5), F(2, 5), F(1, 5)]
slope_sw = (wn[0, 1] + wn[1, 1]) / (wd[0, 1] + wd[1, 1]) - (wn[0, 0] + wn[1, 0]) / (wd[0, 0] + wd[1, 0])
assert slope_sw == F(-9, 50)
print("check_ch10 追加分: 合格")

# ---------- 猶予期間が2時点にまたがる例と有効人数 ----------
alive0, alive_u = 400 * F(9, 10), 600 * F(8, 10)
ev2 = alive0 * F(1, 20) + 2 * (alive_u / 2) * F(3, 25)
den2 = alive0 + 2 * (alive_u / 2)
assert (alive0, alive_u, ev2, den2) == (360, 480, F(378, 5), 840)
g = 1 - (1 - F(160, 1000)) * (1 - ev2 / den2)
direct = F(2, 5) * (1 - F(9, 10) * F(19, 20)) + F(3, 5) * (1 - F(4, 5) * F(22, 25))
assert g == direct == F(2356, 10000)
unw = (alive0 * F(1, 20) + (alive_u / 2) * F(3, 25)) / (alive0 + alive_u / 2)
assert unw == F(39, 500) and round(float(1 - F(84, 100) * (1 - unw)), 4) == 0.2255
sw1, sw2 = 1 * 100 + 450 * 2, 1 * 100 ** 2 + 450 * 2 ** 2
assert (sw1, sw2) == (1000, 11800) and round(sw1 ** 2 / sw2) == 85
sw1, sw2 = 1 * 10 + 450 * 2, 100 + 1800
assert (sw1, sw2) == (910, 1900) and round(sw1 ** 2 / sw2) == 436
print("check_ch10 猶予期間と有効人数: 合格")

# ---------- 周辺構造モデルからリスクを出す例 ----------
def _h(odds):
    return odds / (1 + odds)
base = F(1, 4)
s00 = (1 - _h(base)) ** 2
s11 = (1 - _h(base / 2)) * (1 - _h(base / 4))
assert s00 == F(16, 25) and _h(base / 2) == F(1, 9) and _h(base / 4) == F(1, 17)
assert s11 == F(128, 153) and round(float(1 - s11), 3) == 0.163
assert round(float((1 - s11) / (1 - s00)), 2) == 0.45
print("check_ch10 MSMのリスク: 合格")

# ---------- 安定化した重みの平均（2時点の全列挙） ----------
import itertools as _it
def _p(v, x):
    return v if x else 1 - v
total = F(0)
for l0, a0, l1, a1 in _it.product((0, 1), repeat=4):
    f0 = _p(F(3, 10), l0)
    d0 = _p(F(1 + 4 * l0, 7), a0)
    f1 = _p(F(1 + 2 * a0 + l0, 6), l1)
    d1 = _p(F(1 + 3 * l1 + a0, 6), a1)
    n0 = _p(F(2, 5), a0)
    n1 = _p(F(1 + a0, 3), a1)
    total += f0 * d0 * f1 * d1 * (n0 / d0) * (n1 / d1)
assert total == 1
print("check_ch10 重みの平均: 合格")
