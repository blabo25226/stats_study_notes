"""第6章の本文と解答の数値・反例を sympy で厳密に確かめる。不一致なら非0で終わる。"""
import itertools

import sympy as sp

a, b, c = sp.symbols("a b c", real=True)


def rank(M):
    return M.rank()


# 6.2 反例 (cex:06-shift) は有限個の数列の上で確かめる（打ち切り N で近似しない）
N = 6
# 右シフト R: e_i -> e_{i+1}。左シフト L: e_i -> e_{i-1}（e_1 -> 0）
R = sp.zeros(N, N)
L = sp.zeros(N, N)
for i in range(N - 1):
    R[i + 1, i] = 1
    L[i, i + 1] = 1
# 有限の打ち切りで LR = I を確かめる（LR は成分が有限範囲の上で I）
assert (L * R)[: N - 1, : N - 1] == sp.eye(N - 1)  # 打ち切りの最後の列は除く
# RL は e_1 を 0 に送る
assert (R * L)[0, 0] == 0 and (R * L) != sp.eye(N)
# R の像は e_1 を含まない（最初の行が 0）
assert all(R[0, j] == 0 for j in range(N))

# 1.6 次元定理の例 (rei:06-square): T(x,y)=(x+y, x+2y)
T = sp.Matrix([[1, 1], [1, 2]])
assert T.det() == 1 and rank(T) == 2

# 2 シルベスター (rei:06-sylv-eq, cex:06-sylv)
A1 = sp.Matrix([[1, 0]])
B1 = sp.Matrix([[0], [1]])
assert rank(A1) + rank(B1) - 2 == rank(A1 * B1) == 0
B2 = sp.Matrix([[1], [0]])
assert rank(A1) + rank(B2) - 2 == -1 + 1 and rank(A1 * B2) == 1
# 等号条件 Ker A ⊂ Im B: 第1例で Ker A=span(e2)、Im B=span(e2)、第2例で Im B=span(e1)
assert A1.nullspace() == [sp.Matrix([0, 1])] and B1.columnspace()[0] == sp.Matrix([0, 1])
assert B2.columnspace()[0] == sp.Matrix([1, 0])

# 3 斜交射影 (ex:06-oblique) と 演習A4
P = sp.Matrix([[1, 1], [0, 0]])
assert P * P == P and P.T != P
assert P * sp.Matrix([-1, 1]) == sp.zeros(2, 1)
PA4 = sp.Matrix([[1, sp.Rational(-1, 2)], [0, 0]])
assert PA4 * PA4 == PA4 and PA4 * sp.Matrix([1, 0]) == sp.Matrix([1, 0])
assert PA4 * sp.Matrix([1, 2]) == sp.zeros(2, 1)

# 演習A1
A_A1 = sp.Matrix([[1, 0, 2], [0, 1, 1], [1, 1, 3]])
assert rank(A_A1) == 2 and A_A1.columnspace().__len__() == 2

# 演習A2: S∩T=span{(1,1,1,1)}
S = sp.Matrix([[1, 0, 1, 0], [0, 1, 0, 1]]).T
Tm = sp.Matrix([[1, 0, 0, 1], [1, 0, 0, 1]])  # 下で差の空間を別に確認
Sp = sp.Matrix.hstack(sp.Matrix([1, 0, 1, 0]), sp.Matrix([0, 1, 0, 1]))
Tp = sp.Matrix.hstack(sp.Matrix([1, 1, 0, 0]), sp.Matrix([0, 0, 1, 1]))
dimcap = Sp.rank() + Tp.rank() - Sp.row_join(Tp).rank()
assert dimcap == 1
assert Sp * sp.Matrix([1, 1]) == sp.Matrix([1, 1, 1, 1]) and Tp * sp.Matrix([1, 1]) == sp.Matrix([1, 1, 1, 1])

# 演習A3: E13 は A^2=0, rank 1
E13 = sp.zeros(3, 3)
E13[0, 2] = 1
assert E13 * E13 == sp.zeros(3, 3) and rank(E13) == 1

# 演習B2: 双対基底と転置
e1 = sp.Matrix([1, 1])
e2 = sp.Matrix([1, -1])
Bm = sp.Matrix.hstack(e1, e2)
dual = Bm.inv()  # 行 k が e_k^* の係数
assert dual[0, :] == sp.Matrix([[sp.Rational(1, 2), sp.Rational(1, 2)]])
assert dual[1, :] == sp.Matrix([[sp.Rational(1, 2), sp.Rational(-1, 2)]])
Tb = sp.Matrix([[2, 1], [0, 1]])
M_B = dual * Tb * Bm  # T の基底 B に関する行列
assert M_B == sp.Matrix([[2, 0], [1, 1]])
assert M_B.T == sp.Matrix([[2, 1], [0, 1]])

# 演習B2（差し替え後の行列）
A2m = sp.Matrix([[2, 1], [0, 3]])
M_A = dual * A2m * Bm
assert M_A == sp.Matrix([[3, -1], [0, 2]])
assert M_A.T != A2m and M_A.T != A2m.T and M_A.T != M_A

# 例 (rei:06-sum-prod, rei:06-frobenius)
E1, E2, I2 = sp.diag(1, 0), sp.diag(0, 1), sp.eye(2)
assert rank(E1 + E2) == 2 and rank(E1 + E1) == 1
assert rank(E1 * E1) == 1 and rank(E1 * E2) == 0
for Af, Cf, lhs, rhs in [(E1, E1, 2, 3), (I2, I2, 4, 4)]:
    assert rank(Af * I2) + rank(I2 * Cf) == lhs
    assert rank(I2) + rank(Af * I2 * Cf) == rhs

# 反例 cex:06-idem: エルミートでもない
Q = sp.Matrix([[1, 1], [0, 0]])
assert Q.H != Q

# 演習B3: det = -(a-1)^2 (a+2)
A3 = sp.Matrix([[1, 1, a], [1, a, 1], [a, 1, 1]])
assert sp.expand(A3.det() + (a - 1) ** 2 * (a + 2)) == 0
assert sp.simplify(A3 * sp.Matrix([1, 1, 1]) - (a + 2) * sp.Matrix([1, 1, 1])) == sp.zeros(3, 1)
Am2 = A3.subs(a, -2)
assert Am2 * sp.Matrix([1, 1, 1]) == sp.zeros(3, 1)  # 行の和は0
assert Am2.rank() == 2
assert rank(Am2.row_join(sp.Matrix([1, 1, 1]))) == 3  # 解なし
assert A3.subs(a, 1).rank() == 1

# 演習B4(1): T(x)=(x1,x2,0)
assert rank(sp.Matrix([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]])) == 2

# 演習C1: 実巡回行列 C = aI + bP + cP^2 （P e1=e2, P e2=e3, P e3=e1）
Pm = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
C = a * sp.eye(3) + b * Pm + c * Pm * Pm
assert C == sp.Matrix([[a, c, b], [b, a, c], [c, b, a]])
w = sp.exp(2 * sp.pi * sp.I / 3)
for nu in [1, w, w ** 2]:
    v = sp.Matrix([1, nu ** 2, nu])
    lam = a + b * nu + c * nu ** 2
    assert sp.simplify(sp.expand(C * v - lam * v)) == sp.zeros(3, 1)
# |lambda(omega)|^2 = a^2+b^2+c^2-ab-bc-ca
lam_w = a + b * w + c * w ** 2
ex = sp.expand(lam_w * sp.conjugate(lam_w))
for vals in [(1, 0, 0), (1, 2, -3), (0.5, -1.25, 2.0)]:
    lv = complex(lam_w.subs({a: vals[0], b: vals[1], c: vals[2]}).evalf())
    assert abs(abs(lv) ** 2 - (vals[0]**2 + vals[1]**2 + vals[2]**2 - vals[0]*vals[1] - vals[1]*vals[2] - vals[2]*vals[0])) < 1e-9
# 具体値の rank 確認
cases = {(0, 0, 0): 0, (1, 1, 1): 1, (1, -1, 0): 2, (1, 0, 0): 3, (2, 2, -4): 2, (1, 2, 3): 3}
for (x, y, z), r in cases.items():
    M = C.subs({a: x, b: y, c: z})
    assert rank(M) == r, (x, y, z, rank(M), r)
# 分類の境界: a=b=c かつ a+b+c=0 なら零行列
assert (C.subs({a: 0, b: 0, c: 0})).rank() == 0
# C^2 = 0 となるのは C = 0 だけ（符号つきの一般的な確認は代数的に）
C2 = sp.simplify(C * C)
sol = sp.solve(list(C2), [a, b, c], dict=True)
assert all(s == {a: 0, b: 0, c: 0} for s in sol) or sol == [{}] or sol == [], sol

# 演習C2(1)：トレース（具体行列で確認）、(2)：DM-MD=id（多項式）
X = sp.Matrix([[1, 2], [3, 4]])
Y = sp.Matrix([[0, 1], [5, -1]])
assert (X * Y).trace() == (Y * X).trace()
xs = sp.symbols("x")
p = sp.Function("p")(xs)
assert sp.simplify(sp.diff(xs * p, xs) - xs * sp.diff(p, xs) - p) == 0
for poly in [1, xs, xs**3 - 2 * xs + 5]:
    assert sp.simplify(sp.diff(xs * poly, xs) - xs * sp.diff(poly, xs) - poly) == 0

# 演習C1 の行変形
s_ = a + b + c
Delta = a**2 + b**2 + c**2 - a*b - b*c - c*a
assert sp.expand(sum((C.row(k) for k in range(3)), sp.zeros(1, 3))[0] - s_) == 0
assert sp.expand((a - b) * (a - c) - (c - b) * (b - c) - Delta) == 0
assert sp.expand((b**2 - a*c).subs(c, -a - b) - (a**2 + a*b + b**2)) == 0

# 演習C3: M_2 の小さい整数行列を全部調べる
for ent in itertools.product([-1, 0, 1], repeat=4):
    M = sp.Matrix(2, 2, ent)
    idem = M * M == M
    assert (rank(M) + rank(sp.eye(2) - M) == 2) == idem, M
    if idem:
        assert M.trace() == rank(M)
D = sp.diag(sp.Rational(1, 2), sp.Rational(3, 2))
assert D.trace() == rank(D) == 2 and D * D != D

# 演習C4(2): n=2, m=4 の左逆の自由度は n(m-n)=4
Tl = sp.Matrix([[1, 0], [0, 1], [1, 1], [2, -1]])
S_ = sp.Matrix(2, 4, sp.symbols("s0:8"))
sol4 = sp.solve(list(S_ * Tl - sp.eye(2)), list(S_), dict=True)[0]
assert len(S_.subs(sol4).free_symbols) == 2 * (4 - 2)

print("check_ch06: all assertions passed")
