"""第5章「連結性」の検算。

有限位相空間の総当たりと、本文・反例・解答に出てくる具体的な数値・恒等式・行列変形を assert で確かめる。
無限集合についての主張は証明の対象で、ここでは有限の範囲で合うことだけを見る。乱数は使わない。
使い方: python verify/check_ch05.py （不一致があれば非0で終わる）
"""
from fractions import Fraction as F
from itertools import product
from math import asin, cos, isclose, pi, sin, sqrt


def topologies(n):
    """点 0..n-1 の上の位相をすべて返す（集合はビットで表す）。"""
    full = (1 << n) - 1
    mid = range(1, full)
    out = []
    for bits in range(1 << len(mid)):
        fam = {0, full} | {m for i, m in enumerate(mid) if bits >> i & 1}
        if all((a | b) in fam and (a & b) in fam for a in fam for b in fam):
            out.append(frozenset(fam))
    return out


def connected(O, n):
    full = (1 << n) - 1
    return not any(0 < U < full and (full ^ U) in O for U in O)


def continuous(f, OX, OY, nX):
    return all(sum(1 << x for x in range(nX) if V >> f[x] & 1) in OX for V in OY)


def closure(A, O, n):
    full = (1 << n) - 1
    return min((full ^ U for U in O if (A & (full ^ U)) == A), key=lambda s: bin(s).count("1"))


# 命題 prop:05-equiv：有限位相空間すべて（n=3 全29位相）で4条件の同値
T3 = topologies(3)
assert len(T3) == 29
disc2 = frozenset({0, 1, 2, 3})
for O in T3:
    full = 7
    a = not any(U and V and not (U & V) and (U | V) == full for U in O for V in O)
    closed = {full ^ U for U in O}
    b = not any(C1 and C2 and not (C1 & C2) and (C1 | C2) == full for C1 in closed for C2 in closed)
    c = (O & closed) == {0, full}
    d = all(len(set(f)) == 1 for f in product((0, 1), repeat=3) if continuous(f, O, disc2, 3))
    assert a == b == c == d

# 命題 prop:05-equiv の反例：密着位相の {0,1} への f = 1_{[0,inf)} は連続だが非定数
indisc2 = frozenset({0, 3})
assert continuous((0, 1, 1), T3[0], indisc2, 3)

# 補題 lem:05-sub の反例：X={1,2,3}, O={empty,{1},{1,2},{1,3},X}, A={2,3}
O_ex = frozenset({0b000, 0b001, 0b011, 0b101, 0b111})
assert O_ex in T3
assert connected(O_ex, 3)  # X 自体は連結
A = 0b110  # {2,3}
# X の開集合 U={1,2}, V={1,3} で U∩A={2}, V∩A={3}, U∩V∩A=0
assert (0b011 & A) == 0b010 and (0b101 & A) == 0b100 and (0b011 & 0b101 & A) == 0
# しかし空でない開集合で互いに素なものはない
assert all(U & V for U in O_ex for V in O_ex if U and V)
# 閉包条件 (c) も確認
A1, A2 = 0b010, 0b100
assert (closure(A1, O_ex, 3) & A2) == 0 and (A1 & closure(A2, O_ex, 3)) == 0

# 演習 5.2：連続な道 gamma, eta, zeta の逆像が [0,1] の開集合（端点条件の確認）
# gamma(t)=1 (t<1), 2 (t=1): pre({1})=[0,1), pre({1,2})=[0,1], pre({1,3})=[0,1)
# zeta(0)=2, zeta(0<t<1)=1, zeta(1)=3: pre({1})=(0,1), pre({1,2})=[0,1), pre({1,3})=(0,1]
# 道は (t=0 の値, 0<t<1 の値, t=1 の値) で表せる。[0,1] で逆像が開であるのは、
# 端点が逆像に入るなら内部も入るときに限る（点の番号は 0,1,2 が点 1,2,3）
def check_path_map(start, mid, end, O):
    for U in O:
        inside = (U >> mid) & 1
        assert inside or not (U >> start) & 1
        assert inside or not (U >> end) & 1


check_path_map(0, 0, 1, O_ex)  # gamma
check_path_map(0, 0, 2, O_ex)  # eta
check_path_map(1, 0, 2, O_ex)  # zeta

# 定理 prop:05-comp：n=3 の全位相で連結成分が閉かつ空間を分割
for O in T3:
    full = 7
    def sub_conn(S):
        subO = {U & S for U in O}
        return not any(A and (S ^ A) in subO for A in subO if A != S)
    comps = []
    for x in range(3):
        c = 0
        for S in range(1, 8):
            if ((S >> x) & 1) and sub_conn(S):
                c |= S
        assert sub_conn(c)
        assert closure(c, O, 3) == c
        comps.append(c)
    # 同じか互いに素
    for c1 in comps:
        for c2 in comps:
            assert c1 == c2 or (c1 & c2) == 0
    assert (comps[0] | comps[1] | comps[2]) == full

# 定理 thm:05-product：n=3 の連結空間の有限積で閉包と連結性（例：O_ex x O_ex）
# 2点以上の有限連結空間の積は連結
def prod_top(O1, n1, O2, n2):
    # (i,j) -> i*n2+j
    basis = []
    for U in O1:
        for V in O2:
            b = 0
            for i in range(n1):
                for j in range(n2):
                    if ((U >> i) & 1) and ((V >> j) & 1):
                        b |= 1 << (i * n2 + j)
            basis.append(b)
    O = {0}
    for b in basis:
        O |= {x | b for x in O}
    return frozenset(O)

disc2_small = frozenset({0, 1, 2, 3})
O2_sierp = frozenset({0, 1, 3})  # シェルピンスキー空間
assert connected(O2_sierp, 2)
O_prod = prod_top(O2_sierp, 2, O2_sierp, 2)
assert connected(O_prod, 4)

# 反例 cex:05-sine：位相幾何学者の正弦曲線の列 x_k = (2*pi*k + arcsin y)^{-1}
for y in (-1.0, -0.5, 0.0, 0.37, 1.0):
    th = asin(y)
    assert -pi / 2 <= th <= pi / 2
    for k in (1, 5, 100):
        xk = 1.0 / (2 * pi * k + th)
        assert 0 < xk <= 1
        assert isclose(sin(1.0 / xk), y, abs_tol=1e-11)
# a_k, b_k で sin が +1, -1
for k in (1, 10, 100):
    ak = 1.0 / (2 * pi * k + pi / 2)
    bk = 1.0 / (2 * pi * k - pi / 2)
    assert 0 < ak < bk <= 1
    assert isclose(sin(1.0 / ak), 1.0, abs_tol=1e-12)
    assert isclose(sin(1.0 / bk), -1.0, abs_tol=1e-12)

# 反例 cex:05-Q：p < p + (q-p)/sqrt(2) < q
for p, q in ((F(-3, 5), F(2, 7)), (F(0), F(1)), (F(10, 3), F(11, 3))):
    r = float(p) + float(q - p) / sqrt(2)
    assert float(p) < r < float(q)

def grid(a, b, m=240, left=True, right=True):
    pts = [a + (b - a) * F(i, m) for i in range(m + 1)]
    return pts[(0 if left else 1):(len(pts) if right else -1)]


def injective(f, pts):
    return len({f(t) for t in pts}) == len(pts)


def monotone(f, pts):
    vals = [f(t) for t in sorted(pts)]
    d = [b - a for a, b in zip(vals, vals[1:])]
    return all(v > 0 for v in d) or all(v < 0 for v in d)


# 定理 thm:05-monotone の反例（連続性を外す）：[0,2] で x (x<1), x-3 (x>=1) は単射で非単調
P = grid(F(0), F(2))
g3 = lambda x: x if x < 1 else x - 3
assert injective(g3, P) and not monotone(g3, P)
assert not injective(lambda x: x if x < 1 else x - 2, P)  # x-2 では f(0)=f(2) となり反例にならない

# 定理 thm:05-monotone の反例（区間を外す）：[0,1] u (2,3] で x, x-1
h = lambda x: x if x <= 1 else x - 1
hinv = lambda y: y if y <= 1 else y + 1
D = grid(F(0), F(1)) + grid(F(2), F(3), left=False)
assert injective(h, D) and monotone(h, D)
assert sorted(map(h, D)) == sorted(set(grid(F(0), F(2), 480)))
assert all(hinv(h(t)) == t for t in D)
assert hinv(F(1)) == 1
for n in (1, 10, 1000):
    assert hinv(1 + F(1, n)) == 2 + F(1, n)  # 逆写像は y=1 で 2 へ近づき 1 へは近づかない

# 演習 5.5(2) の反例：X=[0,1) u [2,3] -> [0,2] は全単射
X55 = grid(F(0), F(1), right=False) + grid(F(2), F(3))
f55 = lambda x: x if x < 1 else x - 1
assert sorted(map(f55, X55)) == grid(F(0), F(2), 480)

# 演習 5.6(3)：q_k=(1/(2 pi k), 0) は S 上、c=1/(2 pi k + pi/2) は 0<c<x_k で sin(1/c)=1
for k in (1, 7, 50):
    xk, c = 1 / (2 * pi * k), 1 / (2 * pi * k + pi / 2)
    assert 0 < c < xk and isclose(sin(1 / xk), 0.0, abs_tol=1e-12) and isclose(sin(1 / c), 1.0, abs_tol=1e-12)

# 演習 5.9(2)：コンパクト性を外す例と、閉集合性を外す例（有理格子で包含と共通部分を確認）
pts = [(F(i, 4), F(j, 16)) for i in range(-4, 5) for j in range(0, 16 * 12 + 1)]
K_nc = lambda n, p: (abs(p[0]) == 1 and p[1] >= 0) or (abs(p[0]) <= 1 and p[1] >= n)
K_ncl = lambda n, p: p[1] <= 1 and (abs(p[0]) == 1 or (abs(p[0]) <= 1 and 0 < p[1] < F(1, n)))
for K, top in ((K_nc, 13), (K_ncl, 20)):
    for n in range(1, top):
        assert all(K(n, p) for p in pts if K(n + 1, p))
    inter = [p for p in pts if all(K(n, p) for n in range(1, top + 1))]
    assert inter and all(abs(p[0]) == 1 for p in inter)

# 定理 thm:05-rn-open：折れ線の式は接続点で一致し、Lipschitz 定数 mM をもつ
poly = [(0.0, 0.0), (1.0, 2.0), (3.0, 1.0), (2.0, -1.0)]
m_ = len(poly) - 1
Mx = max(sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) for a, b in zip(poly, poly[1:]))


def gam(t):
    k = min(m_, int(t * m_) + 1)
    return tuple((k - m_ * t) * poly[k - 1][i] + (m_ * t - k + 1) * poly[k][i] for i in range(2))


T = [i / 60 for i in range(61)]
for k in range(m_ + 1):
    assert all(isclose(gam(k / m_)[i], poly[k][i], abs_tol=1e-12) for i in range(2))
for s in T:
    for t in T:
        a, b = gam(s), gam(t)
        assert sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) <= m_ * Mx * abs(t - s) + 1e-12

# 演習 5.7：回転で S^1 の任意の点を (0,1) へ移せる
for a in (0.0, 0.7, 2.0, 4.5):
    th = pi / 2 - a
    u, w = cos(a), sin(a)
    assert isclose(cos(th) * u - sin(th) * w, 0.0, abs_tol=1e-12)
    assert isclose(sin(th) * u + cos(th) * w, 1.0, abs_tol=1e-12)

# 演習 5.3(2)：奇数次多項式の符号確認
for coeffs in ([1, 0, -2, -5], [-1, 3, 1, 2], [2, -100, 1, -1000]):
    # coeffs = [a_d, ..., a_0]
    d = len(coeffs) - 1
    assert d % 2 == 1
    ad = coeffs[0]
    M = 1 + sum(abs(c / ad) for c in coeffs[1:])
    val = lambda x: sum(c * x ** (d - i) for i, c in enumerate(coeffs))
    assert val(2 * M) * val(-2 * M) < 0

# 演習 5.4(2)：内積の符号確認
x, y = (1.0, 2.0), (5.0, 4.0)
m = ((x[0] + y[0]) / 2, (x[1] + y[1]) / 2)
v = (y[0] - x[0], y[1] - x[1])
dot = lambda a, b: a[0] * b[0] + a[1] * b[1]
sub = lambda a, b: (a[0] - b[0], a[1] - b[1])
v2 = dot(v, v)
assert isclose(dot(sub(x, m), v), -0.5 * v2)
assert isclose(dot(sub(y, m), v), 0.5 * v2)
for s in (-3.0, 0.0, 2.5):
    z = (m[0] - s * v[1], m[1] + s * v[0])
    assert isclose(dot(sub(z, m), v), 0.0)
    assert isclose(dot(sub(z, x), v), 0.5 * v2)
    assert isclose(dot(sub(z, y), v), -0.5 * v2)

# 演習 5.10：GL_n^+(R) の基本変形による単位行列への変形を実際に確かめる
def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def det(A):
    n = len(A)
    M = [row[:] for row in A]
    s = 1.0
    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(M[r][k]))
        if abs(M[piv][k]) < 1e-14:
            return 0.0
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            s = -s
        s *= M[k][k]
        for r in range(k + 1, n):
            fac = M[r][k] / M[k][k]
            for j in range(k, n):
                M[r][j] -= fac * M[k][j]
    return s

def eye(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

def E_mat(n, i, j, c):
    M = eye(n)
    M[i][j] = c
    return M

def D_mat(n, i, lam):
    M = eye(n)
    M[i][i] = lam
    return M

def G_mat(n, i, j, th):
    M = eye(n)
    M[i][i] = cos(th)
    M[i][j] = -sin(th)
    M[j][i] = sin(th)
    M[j][j] = cos(th)
    return M

def factor_gl_plus(A):
    n = len(A)
    assert det(A) > 0
    M = [row[:] for row in A]
    ops = []
    for k in range(n - 1):
        if abs(M[k][k]) < 1e-14:
            r = next(r for r in range(k + 1, n) if abs(M[r][k]) >= 1e-14)
            G = G_mat(n, k, r, pi / 2)
            ops.append(("G", k, r, pi / 2))
            M = matmul(G, M)
        if M[k][k] < 0:
            G = G_mat(n, k, n - 1, pi)
            ops.append(("G", k, n - 1, pi))
            M = matmul(G, M)
        lam = 1.0 / M[k][k]
        D = D_mat(n, k, lam)
        ops.append(("D", k, lam))
        M = matmul(D, M)
        for r in range(k + 1, n):
            c = -M[r][k]
            E = E_mat(n, r, k, c)
            ops.append(("E", r, k, c))
            M = matmul(E, M)
    dn = M[n - 1][n - 1]
    assert dn > 0
    ops.append(("D", n - 1, 1.0 / dn))
    M = matmul(D_mat(n, n - 1, 1.0 / dn), M)
    for j in range(n - 1, 0, -1):
        for i in range(j):
            c = -M[i][j]
            ops.append(("E", i, j, c))
            M = matmul(E_mat(n, i, j, c), M)
    # 結果が I_n であることを確認
    for i in range(n):
        for j in range(n):
            assert isclose(M[i][j], 1.0 if i == j else 0.0, abs_tol=1e-10)
    # 道 gamma(t) が全区間で det > 0 を保ち A -> I_n を結ぶことを確認
    for step in range(11):
        t = step / 10.0
        cur = [row[:] for row in A]
        for op in ops:
            if op[0] == "E":
                cur = matmul(E_mat(n, op[1], op[2], t * op[3]), cur)
            elif op[0] == "D":
                cur = matmul(D_mat(n, op[1], (1 - t) + t * op[2]), cur)
            else:
                cur = matmul(G_mat(n, op[1], op[2], t * op[3]), cur)
        assert det(cur) > 0
        if step == 0:
            for i in range(n):
                for j in range(n):
                    assert isclose(cur[i][j], A[i][j], abs_tol=1e-10)
        if step == 10:
            for i in range(n):
                for j in range(n):
                    assert isclose(cur[i][j], 1.0 if i == j else 0.0, abs_tol=1e-10)

# a_{kk}=0、負の対角、一般の3x3・4x4行列で確認
factor_gl_plus([[0.0, 1.0], [-1.0, 0.0]])
factor_gl_plus([[-2.0, 3.0], [1.0, -4.0]])
factor_gl_plus([[0.0, -2.0, 1.0], [3.0, 0.0, 4.0], [-2.0, 1.0, 5.0]])
A4 = [[0.0, 0.0, 1.0, 2.0], [1.0, 2.0, 0.0, -1.0], [-3.0, 1.0, 2.0, 0.0], [2.0, -1.0, 0.0, 5.0]]
assert abs(det(A4)) > 1e-6
if det(A4) < 0:
    A4[0] = [-v for v in A4[0]]
factor_gl_plus(A4)

# 演習 5.10(3)：O(n) の成分 I_n と D_1(-1)
assert isclose(det(eye(3)), 1.0)
assert isclose(det(D_mat(3, 0, -1.0)), -1.0)

print("check_ch05: all assertions passed")
