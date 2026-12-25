"""PR3 第8章「ブラウン運動 I」の本文と解答に出る数値・有限の反例・恒等式を assert で確かめる。

使い方: python verify/check_ch08.py   （不一致があれば AssertionError で非0終了）

乱数は使わない（道を作る実験は sim_ch08.py）。
コメントでは、番号が変わっても分かるように、本文のラベル（thm:… など）で場所を示す。
決めた母数・決めた分割での値しか調べていないので、一般の主張（すべての分割、a.s.、極限）の証明の代わりにはならない。
ガウス分布の期待値は、できるだけ共分散からウィックの公式（組み合わせの和）で厳密に計算し、解答の計算とは別の経路にした。
"""
from fractions import Fraction as F
from itertools import combinations
from math import erf, exp, floor, isclose, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, quad
from scipy.stats import chi2, norm


def near(a, b, tol=1e-9):
    assert isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def wick(ix, C):
    """平均0の同時ガウスの E[Π X_i]（ix は添字の列、C(i,j) は共分散）。2個ずつ組む分け方すべての和"""
    if not ix:
        return 1
    if len(ix) % 2:
        return 0
    a, r = ix[0], ix[1:]
    return sum(C(a, r[k]) * wick(r[:k] + r[k + 1:], C) for k in range(len(r)))


def lin(u, v):
    """線形結合 u={時刻:係数}, v の共分散（ブラウン運動）"""
    return sum(a * b * min(s, t) for s, a in u.items() for t, b in v.items())


def W(t, c=1):
    return {F(t): F(c)}


def plus(*ds):
    out = {}
    for d in ds:
        for t, c in d.items():
            out[t] = out.get(t, 0) + c
    return out


def neg(d):
    return {t: -c for t, c in d.items()}


TS = [F(0), F(1, 3), F(1, 2), F(1), F(7, 4), F(5)]


def main_text():
    # 8.1節の冒頭：歩幅 h^a の分散 t/h・h^{2a}（t=1）。a>1/2 で 0 へ、a=1/2 で一定、a<1/2 で発散
    v = lambda a: [h ** (2 * a - 1) for h in (1e-2, 1e-4, 1e-8)]
    assert v(1.0)[2] < 1e-7 and v(0.7)[0] > v(0.7)[1] > v(0.7)[2] and v(0.7)[2] < 1e-3
    assert v(0.5) == [1, 1, 1] and v(0.4)[0] < v(0.4)[1] < v(0.4)[2] and v(0.4)[2] > 30
    # thm:exist の後：N_t-t の増分の2次と4次のモーメントは h、3h²+h（ポアソン分布の和で直接計算）
    for h in (0.01, 0.5, 2.0):
        q, m2, m4 = exp(-h), 0.0, 0.0
        for k in range(60):
            m2, m4, q = m2 + q * (k - h) ** 2, m4 + q * (k - h) ** 4, q * h / (k + 1)
        near(m2, h), near(m4, 3 * h * h + h)
    # reidai:08-2：滑らかな道 x(u)=sin 3u なら ΣΔx² <= max|x'|²・t・|Π| で、左端・右端の和は x(t)²/2 に近づく
    for n in (10, 100, 10000):
        x = np.sin(3 * np.linspace(0, 1, n + 1))
        d = np.diff(x)
        assert (d**2).sum() <= 9 / n
        assert abs((x[:-1] * d).sum() - x[-1] ** 2 / 2) <= 9 / n and abs((x[1:] * d).sum() - x[-1] ** 2 / 2) <= 9 / n
    # cex:bmdef：(1) E[Θ^2]=1、P(X_1=0)=1/2。独立なら E[Δ1²Δ2²]=1 だが、2 になる（独立でない）
    assert F(1, 2) * 0 + F(1, 2) * 2 == 1
    assert F(1, 2) * 2**2 * 1 * 1 == 2
    # (2) sqrt(t)W_1 の分散は t、共分散は sqrt(st) != s∧t
    near(sqrt(1 * 4), 2), near(sqrt(4) ** 2, 4)
    # eq:08-density：熱核は u_t = u_yy/2 をみたす。2時刻の密度は、共分散 s∧t の正規密度に等しい
    t, x, y = sp.symbols("t x y", positive=True)
    p = sp.exp(-(y - x) ** 2 / (2 * t)) / sp.sqrt(2 * sp.pi * t)
    assert sp.simplify(sp.diff(p, t) - sp.diff(p, y, 2) / 2) == 0
    S = np.array([[0.7, 0.7], [0.7, 1.9]])
    v = np.array([0.4, -0.3])
    g = lambda h, a, b: exp(-(b - a) ** 2 / (2 * h)) / sqrt(2 * pi * h)
    near(g(0.7, 0, v[0]) * g(1.2, v[0], v[1]), exp(-v @ np.linalg.solve(S, v) / 2) / (2 * pi * sqrt(np.linalg.det(S))))
    # reidai:08-1：E[W_1^2 W_2^2]=4、P(W_2>W_1>0)=1/4、条件付き分布
    assert wick((1, 1, 2, 2), min) == 4
    near(dblquad(lambda b, a: g(1, 0, a) * g(1, a, b), 0, 12, lambda a: a, lambda a: a + 12)[0], 0.25, 1e-7)
    for s_, t_ in ((F(1), F(3)), (F(2), F(5))):
        assert s_ - s_**2 / t_ == s_ * (t_ - s_) / t_
    s_ = sp.symbols("s", positive=True)
    assert sp.solve(sp.diff(s_ * (t - s_) / t, s_), s_) == [t / 2]
    # eq:08-moment：c_m
    c = [wick((0,) * (2 * m), lambda i, j: 1) for m in range(1, 5)]
    assert c == [1, 3, 15, 105]
    assert all(c[m] == (2 * m + 1) * c[m - 1] for m in range(1, 4))
    # thm:exist(b)：(m-1)/(2m)=1/2-1/(2m)
    assert all(F(m - 1, 2 * m) == F(1, 2) - F(1, 2 * m) for m in range(2, 50))


def chain():
    # fig:08-chain：s=15/32, t=11/16, m=2 と、図に描いた左からの近似の点
    s, t = F(15, 32), F(11, 16)
    assert F(1, 8) <= t - s < F(1, 4)
    fl = lambda x, n: F(floor(2**n * x), 2**n)
    assert [fl(s, n) for n in (2, 3, 4, 5)] == [F(1, 4), F(3, 8), F(7, 16), F(15, 32)]
    assert [fl(t, n) for n in (2, 3, 4, 5)] == [F(1, 2), F(5, 8), F(11, 16), F(11, 16)]
    # thm:kc 第2段：t_m-s_m は 0 か 2^-m、隣への移動は 0 か 2^-(n+1)（深さ7の2進点の組をすべて調べる）
    N = 7
    for i, j in combinations(range(2**N + 1), 2):
        a, b = F(i, 2**N), F(j, 2**N)
        m = next(m for m in range(-1, N + 1) if F(1, 2) ** (m + 1) <= b - a < F(1, 2) ** m)
        m0 = max(m, 0)
        if m < 0:
            continue
        assert fl(b, m0) - fl(a, m0) in (0, F(1, 2**m0))
        for n in range(m0, N):
            assert fl(a, n + 1) - fl(a, n) in (0, F(1, 2 ** (n + 1)))
    # eq:08-chain の等比級数と、2^-m <= 2(t-s) の最後の不等式の定数
    for g_ in (0.1, 0.3, 0.49):
        m = 3
        S = 2 * sum(2 ** (-g_ * n) for n in range(m, 4000))
        near(S, 2 * 2 ** (-g_ * m) / (1 - 2**-g_))
        assert S <= 2 ** (1 + g_) / (1 - 2**-g_) * (2.0 ** (-m - 1)) ** g_ * (1 + 1e-12)
    # 第1段：T2^n・2^{γαn}・2^{-n(1+β)}=T 2^{-n(β-αγ)}
    al, be, ga, n = F(4), F(1), F(1, 5), 5
    near(2.0 ** float(n + ga * al * n - n * (1 + be)), 2.0 ** float(-n * (be - al * ga)))


def invariance():
    for s in TS:
        for t in TS:
            m = min(s, t)
            assert lin(W(s, -1), W(t, -1)) == m
            for c in (F(9), F(1, 4)):
                assert min(c * s, c * t) / c == m
            for r in (F(1, 3), F(2)):
                assert lin(plus(W(r + s), W(r, -1)), plus(W(r + t), W(r, -1))) == m
                # 過去との独立（無相関）
                assert all(lin(plus(W(r + s), W(r, -1)), W(q)) == 0 for q in TS if q <= r)
                # thm:qv(c) の折り返し：2W_u-W_x（x>=u）も共分散 s∧t
                f = lambda x: W(x) if x <= r else plus(W(r, 2), W(x, -1))
                assert lin(f(s), f(t)) == m
            if s and t:
                assert s * t * min(1 / s, 1 / t) == m
    # 倍率を c^{-1} と取り違えると分散は t/c
    assert F(9) * 2 / 81 == F(2, 9)
    # lem:fixed：Var(2^n(W_{4^-n}-W_{4^-n-1}))=3/4
    assert all(4**n * (F(1, 4**n) - F(1, 4 ** (n + 1))) == F(3, 4) for n in range(1, 8))


def roughness():
    # thm:pwz：P(|ξ|<=a) <= a sqrt(n)（ξ~N(0,1/n)）、n の指数、k の最小値
    for n in (1, 10, 1000):
        for a in (1e-3, 0.1, 1.0):
            assert erf(a * sqrt(n / 2)) <= 2 * a * sqrt(n / (2 * pi)) + 1e-15 <= a * sqrt(n) + 1e-15
    kmin = lambda g_: next(k for k in range(1, 999) if k * (g_ - F(1, 2)) > 1)
    assert kmin(F(1)) == 3 and kmin(F(3, 5)) == 11
    assert 10 * (F(3, 5) - F(1, 2)) == 1
    # j=floor(nt)+1 のとき、(j+i-1)/n と (j+i)/n は t より大きく、差は (i+1)/n 以下
    for n in (7, 12):
        for q in range(0, 97):
            t = F(q, 97)
            j = floor(n * t) + 1
            assert 1 <= j <= n and F(j - 1, n) <= t < F(j, n)
            assert all(0 < F(j + i - 1, n) - t and F(j + i, n) - t <= F(i + 1, n) for i in range(1, 5))


def quadratic():
    # eq:08-v1
    near(quad(lambda z: 2 * z * norm.pdf(z), 0, 40)[0], sqrt(2 / pi))
    # eq:08-qv：E[(Q-t)^2]=2ΣΔ² をウィックの公式で
    for P in ([0, 1], [0, F(1, 2), F(3, 4), 1], [0, F(1, 5), F(1, 2), F(4, 5), 2]):
        P = [F(p) for p in P]
        d = [plus(W(b), W(a, -1)) for a, b in zip(P, P[1:])]
        C = lambda i, j: lin(d[i], d[j])
        t = P[-1]
        EQ = sum(C(i, i) for i in range(len(d)))
        EQ2 = sum(wick((i, i, j, j), C) for i in range(len(d)) for j in range(len(d)))
        D = [b - a for a, b in zip(P, P[1:])]
        assert EQ == t and EQ2 - 2 * t * EQ + t**2 == 2 * sum(x**2 for x in D) <= 2 * t * max(D)
        # reidai:08-2：E[L]=0、E[R]=t、E[(ΣΔ_iΔ_iW)^2]=ΣΔ³
        assert sum(lin(W(a), x) for a, x in zip(P, d)) == 0
        assert sum(lin(W(b), x) for b, x in zip(P[1:], d)) == t
        u = plus(*[{k: c * x for k, c in y.items()} for x, y in zip(D, d)])
        assert lin(u, u) == sum(x**3 for x in D)
    # thm:qv(c)：Q'_j=Q'_{j+1}+2R と、折り返しで細かい側の二乗和が変わらず R の符号だけが変わること（有理数の道）
    grid = [F(k, 8) for k in range(9)]
    path = dict(zip(grid, map(F, (0, 3, -1, 4, 1, -5, 9, 2, -6))))
    Q = lambda x, P: sum((x[b] - x[a]) ** 2 for a, b in zip(P, P[1:]))
    P0, r, u, v = [grid[i] for i in (0, 2, 7, 8)], grid[2], grid[4], grid[7]
    P1 = sorted(P0 + [u])
    R = lambda x: (x[u] - x[r]) * (x[v] - x[u])
    fold = {x: (y if x <= u else 2 * path[u] - y) for x, y in path.items()}
    assert Q(path, P0) == Q(path, P1) + 2 * R(path) and R(path) != 0 and R(fold) == -R(path)
    assert Q(path, P1) == Q(fold, P1) and Q(path, grid) == Q(fold, grid) and Q(path, P0) != Q(fold, P0)
    # L=(W_t²-Q)/2、R=(W_t²+Q)/2
    L = sum(path[a] * (path[b] - path[a]) for a, b in zip(grid, grid[1:]))
    Rr = sum(path[b] * (path[b] - path[a]) for a, b in zip(grid, grid[1:]))
    assert L == (path[1] ** 2 - Q(path, grid)) / 2 and Rr == (path[1] ** 2 + Q(path, grid)) / 2
    # prop:allpart の「左から順に拾う」：A_η を有限集合の族で模して、覆いの不等式を確かめる
    eta = F(1, 10)
    A = [F(k, 200) for k in range(200) if k % 7 < 6]
    h = {a: eta + F((k * 37) % 11, 200) for k, a in enumerate(A)}
    A = [a for a in A if a + h[a] <= 1]
    uu, iv = F(0), []
    while any(a >= uu for a in A):
        B = [a for a in A if a >= uu]
        ti = max(a for a in B if a < min(B) + eta / 4)
        iv.append((ti, ti + h[ti])), (uu := ti + h[ti])
    assert len(iv) <= 1 / eta and all(any(a - eta / 4 <= x < b for a, b in iv) for x in A)
    assert all(b <= c for (_, b), (c, _) in zip(iv, iv[1:]))
    # def:qv：ポアソン過程の補償した過程の二乗和 → 跳びの回数（跳ぶ時刻 0.31, 0.77、率 2）
    J, lam = (0.31, 0.77), 2.0
    M = lambda x: sum(x >= j for j in J) - lam * x
    e = [abs(sum((M((i + 1) / n) - M(i / n)) ** 2 for i in range(n)) - 2) for n in (100, 1000, 10000)]
    assert e[0] > e[1] > e[2] and e[2] < 2e-3


def haar():
    # thm:lc：正規直交性、三角形の高さ、eq:08-parseval（有理数で厳密。2^{n/2} は積の中で必ず組になる）
    def h(n, k, i, N):
        """h_{n,k}/2^{n/2} の、i 番目の区間（長さ 2^-N）での値"""
        q = i >> (N - n)
        return 0 if q != k else (1 if (i >> (N - n - 1)) % 2 == 0 else -1)

    N = 4
    idx = [(n, k) for n in range(N) for k in range(2**n)]
    assert 1 + len(idx) == 2**N
    vec = {a: [h(*a, i, N) for i in range(2**N)] for a in idx}
    for a in idx:
        assert sum(vec[a]) == 0 and 2 ** a[0] * F(sum(x * x for x in vec[a]), 2**N) == 1
    assert all(sum(x * y for x, y in zip(vec[a], vec[b])) == 0 for a, b in combinations(idx, 2))
    G = {a: [F(sum(vec[a][:j]), 2**N) for j in range(2**N + 1)] for a in idx}  # g_{n,k}/2^{n/2}
    for n, k in idx:
        assert max(G[n, k]) == F(1, 2 ** (n + 1))  # 高さ 2^{n/2}・2^{-n-1}
        assert G[n, k][k * 2 ** (N - n)] == G[n, k][(k + 1) * 2 ** (N - n)] == 0
    for i in range(2**N + 1):
        for j in range(2**N + 1):
            s, t = F(i, 2**N), F(j, 2**N)
            assert min(s, t) == s * t + sum(2**n * G[n, k][i] * G[n, k][j] for n, k in idx)
    # 図 fig:08-schauder の高さ
    near(2**-0.5 / 2, 0.35355, 1e-4), near(2**-1 / 2, 0.25)
    # 裾の上界、2^n e^{-n}=(2/e)^n の和が有限
    for x in np.linspace(1, 8, 50):
        assert 2 * norm.sf(x) <= 2 / (sqrt(2 * pi) * x) * exp(-x * x / 2) <= exp(-x * x / 2)
    assert 2 / exp(1) < 1
    # (c)：つないだ過程の共分散（区間ごとに独立）
    def cov(s, t):
        a, b = floor(s), floor(t)
        w = lambda j, x: F(1) if j < floor(x) else (x - floor(x) if j == floor(x) else F(0))
        return sum(min(w(j, s), w(j, t)) for j in range(max(a, b) + 1))
    assert all(cov(s, t) == min(s, t) for s in TS for t in TS)


def ex_a():
    # A1
    x = plus(W(1, 2), W(3, -1))
    assert lin(x, x) == 3
    assert lin(plus(W(2), W(1, -1)), plus(W(4), W(F(3, 2), -1))) == F(1, 2)
    near(round(norm.sf(1), 4), 0.1587)
    # A2（イ）：Var(X_t)=t だが Cov(X_1,X_2-X_1)=-1、Var(X_2-X_1)=3
    X = lambda t: plus(W(2 * t), W(t, -1))
    assert all(lin(X(t), X(t)) == t for t in TS)
    assert lin(X(1), plus(X(2), neg(X(1)))) == -1 and lin(plus(X(2), neg(X(1))), plus(X(2), neg(X(1)))) == 3
    # （ア）（ウ）（オ）
    U = [F(0), F(1, 5), F(1, 2), F(1)]
    for s in U:
        for t in U:
            assert min(9 * s, 9 * t) / 9 == min(s, t) == (min(s, t) + min(s, t)) / 2
            assert lin(plus(W(1 - s), W(1, -1)), plus(W(1 - t), W(1, -1))) == min(s, t)
    # A3
    assert F(2, 20000) == F(1, 100) ** 2
    assert sqrt(2 * 15708 / pi) >= 100 > sqrt(2 * 15707 / pi) and round(5000 * 3.1416, 6) == 15708
    assert 2 * (F(1, 4) + F(1, 16) + F(1, 16)) == F(3, 4)
    # A4(3)
    assert all((F(3 * m, 2) - 1) / (2 * m) == F(3, 4) - F(1, 2 * m) for m in range(1, 20))


def ex_b():
    # B1：分散・共分散と E[I²W_1²]（共分散行列からウィックの公式）
    s, t = sp.symbols("s t", positive=True)
    VI = 2 * sp.integrate(sp.integrate(s, (s, 0, t)), (t, 0, 1))
    CI = sp.integrate(s, (s, 0, 1))
    assert VI == sp.Rational(1, 3) and CI == sp.Rational(1, 2) and VI - CI**2 == sp.Rational(1, 12)
    C = {(0, 0): VI, (0, 1): CI, (1, 0): CI, (1, 1): 1}
    assert wick((0, 0, 1, 1), lambda i, j: C[i, j]) == sp.Rational(5, 6)
    # B2：E[(ΔWΔB)²]-(E)² を r で展開。4r²+2(1-r²)<=4
    r = F(1, 2)
    assert wick((0, 0, 1, 1), lambda i, j: 1 if i == j else r) - r**2 == 1 + r**2 == 2 * r**2 + (1 - r**2)
    assert all(4 * q * q + 2 * (1 - q * q) <= 4 for q in (F(-1), F(0), F(1, 2), F(1)))
    # B3：(t/n)^{p/2} n^{p/2-1} = t^{p/2}/n
    near(5 ** (3 / 2 - 1) * (2 / 5) ** 1.5, 2**1.5 / 5)
    # B5：平均・分散を、ウィックの公式（ξ の4次まで）で直接計算した値と比べる
    mu, sg, T, n = F(3), F(2), F(5), 7
    h = T / n
    m2 = (mu * h) ** 2 + sg**2 * h
    m4 = (mu * h) ** 4 + 6 * (mu * h) ** 2 * sg**2 * h + 3 * sg**4 * h**2
    assert n * m2 / T - sg**2 == mu**2 * T / n
    assert n * (m4 - m2**2) / T**2 == 2 * sg**4 / n + 4 * mu**2 * sg**2 * T / n**2
    # B7：B と (1-t)W_{t/(1-t)} の共分散、時間の向きを逆にしたもの
    U = [F(0), F(1, 4), F(1, 2), F(9, 10)]
    for a in U:
        for b in U:
            x, y = min(a, b), max(a, b)
            br = lambda q: plus(W(q), W(1, -q))
            assert lin(br(a), br(b)) == x * (1 - y) == lin(br(1 - a), br(1 - b))
            assert (1 - a) * (1 - b) * min(a / (1 - a), b / (1 - b)) == x * (1 - y)
            assert 1 / (1 + a / (1 - a)) == 1 - a


def ex_c():
    # C1：2^{n+1}/(ε² 2^{2np})=(2/ε²)2^{-n(2p-1)}
    for p in (0.6, 1.0):
        near(2.0**6 / (0.3**2 * 2 ** (10 * p)), 2 / 0.3**2 * 2 ** (-5 * (2 * p - 1)))
    # C2：分散、相関係数、E[Q_n]、Cov(ξ²,η²)=2ρ²、Var(R_n) の公式と減少（共分散行列の二乗和で別に計算）
    K = lambda H, s, t: (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H)) / 2
    for H in (0.2, 0.4, 0.5, 0.8):
        near(K(H, 1.3, 1.3) + K(H, 0.4, 0.4) - 2 * K(H, 1.3, 0.4), 0.9 ** (2 * H))
        near(K(H, 3 * 1.3, 3 * 0.4), 3 ** (2 * H) * K(H, 1.3, 0.4))
        n = 9
        near((K(H, 1 / n, 2 / n) - K(H, 1 / n, 1 / n)) * n ** (2 * H), 2 ** (2 * H - 1) - 1)
        rho = lambda k: (abs(k + 1) ** (2 * H) + abs(k - 1) ** (2 * H) - 2 * abs(k) ** (2 * H)) / 2
        near(rho(1), 2 ** (2 * H - 1) - 1)
        v = []
        for n in (20, 80, 320):
            R = np.array([[rho(i - j) for j in range(n)] for i in range(n)])
            v.append(2 * (R**2).sum() / n**2)
            assert v[-1] <= 2 / n * (1 + 2 * sum(rho(k) ** 2 for k in range(1, n))) + 1e-12
        assert v[0] > v[1] > v[2]
    near(K(0.5, 1.3, 0.4), 0.4)
    q = F(1, 3)
    assert wick((0, 0, 1, 1), lambda i, j: 1 if i == j else q) - 1 == 2 * q**2
    # C3：E[Y^4]=60、4次中心モーメント（scipy の χ² とも比べる）
    assert 105 - 4 * 15 + 6 * 3 - 4 + 1 == 60
    for n in (1, 2, 5, 40):
        assert 60 * n + 3 * n * (n - 1) * 4 == 12 * n * (n + 4)
        m, var, _, kurt = chi2.stats(n, moments="mvsk")
        near(float((kurt + 3) * var**2), 12 * n * (n + 4))
        assert n + 4 <= 5 * n
    se = 0.0450 * sqrt(2 / 200)
    near(se, 0.0045)
    near(norm.ppf(0.975), 1.96, 1e-4)
    assert round(1.96 * se, 4) == 0.0088
    assert (round(0.0450 - 1.96 * se, 4), round(0.0450 + 1.96 * se, 4)) == (0.0362, 0.0538)
    # C3(4) の別の形：|S/σ²-1|<=0.196 を σ² について解いた区間。どちらも χ²(200) による正確な区間に近い
    assert round(1.96 * sqrt(2 / 200), 3) == 0.196
    alt = (0.0450 / 1.196, 0.0450 / 0.804)
    assert (round(alt[0], 4), round(alt[1], 4)) == (0.0376, 0.0560)
    exact = (9.0 / chi2.ppf(0.975, 200), 9.0 / chi2.ppf(0.025, 200))  # 0.0450・200=9
    assert all(abs(a - b) < 2e-3 for a, b in zip(alt, exact))
    # C5：密度の比（3時刻）と、全質量 1
    mu, ts, xs = 0.7, (0, 0.2, 0.9, 1.0), (0, 0.5, -0.4, 0.3)
    r = 1.0
    for a, b, x, y in zip(ts, ts[1:], xs, xs[1:]):
        r *= norm.pdf(y - x, mu * (b - a), sqrt(b - a)) / norm.pdf(y - x, 0, sqrt(b - a))
    near(r, exp(mu * xs[-1] - mu**2 / 2))
    near(quad(lambda x: exp(mu * x - mu**2 / 2) * norm.pdf(x), -30, 30)[0], 1.0)


def reported():
    # 数値実験の本文に書いた理論値
    near(sqrt(2 * 1024 / pi), 25.532, 1e-4)
    # F1：sqrt(t)W_1 の Q_1024 の平均は Σ(sqrt差)²。本文の 0.003 と合う
    s = np.sqrt(np.arange(1025) / 1024)
    assert round(float((np.diff(s) ** 2).sum()), 3) == 0.003


if __name__ == "__main__":
    for f in (main_text, chain, invariance, roughness, quadratic, haar, ex_a, ex_b, ex_c, reported):
        f()
        print("ok", f.__name__)
    print("check_ch08: ok")
