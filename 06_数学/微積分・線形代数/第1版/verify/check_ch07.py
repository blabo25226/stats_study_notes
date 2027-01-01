"""第7章（固有値・対角化・ジョルダン標準形）の数値例と演習解答の検算。

使い方:  PYTHONIOENCODING=utf-8 python check_ch07.py
すべての主張は assert で確かめる。不一致があれば非0で終わる。
乱数を使うのは (7) の連続性の確認だけで、シードは 20261227、行列は 5x5、摂動は 10^-2, 10^-4, 10^-6 の3段階。
合格の基準は「対称行列 A と摂動 δE について、固有値の集まりの距離（全置換の最小）が 10 δ‖E‖_2 以下」。
この基準は結果を見る前に決めた。非対称（非正規）行列では固有値は δ^(1/n) まで動きうるので、ここでは対称行列だけに使う。
"""
import itertools
import sys

import numpy as np
import sympy as sp

sys.stdout.reconfigure(encoding="utf-8")
x, e = sp.symbols("x epsilon")
I2 = sp.eye(2)


def check(name, cond):
    assert cond, name
    print("ok:", name)


# (1) フィボナッチ行列の固有多項式（例 7.4）
A_fib = sp.Matrix([[1, 1], [1, 0]])
check("例7.4 固有多項式", sp.expand((A_fib - x * sp.eye(2)).det()) == x**2 - x - 1)
check("例7.4 固有値 (1±√5)/2", set(sp.solve(x**2 - x - 1, x)) == {(1 + sp.sqrt(5)) / 2, (1 - sp.sqrt(5)) / 2})

# (2) 例 7.9 幾何的重複度
A79 = sp.Matrix([[2, 1], [0, 2]])
check("例7.9 g=1", (A79 - 2 * sp.eye(2)).rank() == 1 and 2 - (A79 - 2 * sp.eye(2)).rank() == 1)

# (3) 例 7.11 上三角化の対角成分は ±i（文字の並び）と固有多項式
R = sp.Matrix([[0, -1], [1, 0]])
check("例7.15 固有多項式 x^2+1", sp.expand((R - x * sp.eye(2)).det()) == x**2 + 1)
S = sp.Matrix([[1, 1], [sp.I, -sp.I]])
check("例7.15 S^-1 R S = diag(-i, i)", sp.simplify(S.inv() * R * S) == sp.diag(-sp.I, sp.I))
U_tri = sp.Matrix([[1, 1], [sp.I, -sp.I]]) / sp.sqrt(2)
T_tri = sp.simplify(U_tri.H * R * U_tri)
check("例7.11 三角化の対角成分は ±i", sp.simplify(T_tri[1, 0]) == 0 and {sp.simplify(T_tri[0, 0]), sp.simplify(T_tri[1, 1])} == {sp.I, -sp.I} and sp.simplify(U_tri.H * U_tri) == sp.eye(2))

# (4) 例 7.28、反例 7.29 ジョルダン標準形（ランクと細胞の数）
A725 = sp.Matrix([[2, 1, 0], [0, 2, 0], [0, 0, 3]])
check("例7.28 g_2=1", 3 - (A725 - 2 * sp.eye(3)).rank() == 1)
check("例7.28 d2-d1=1", (3 - ((A725 - 2 * sp.eye(3)) ** 2).rank()) - (3 - (A725 - 2 * sp.eye(3)).rank()) == 1)
for eps in [sp.Rational(1, 100), sp.Rational(1, 10**6)]:
    Aeps = sp.Matrix([[0, eps], [0, 0]])
    check("反例7.29 rank A_eps=1 (eps=%s)" % eps, Aeps.rank() == 1 and (Aeps**2) == sp.zeros(2))
check("反例7.29 A_0 = 0 のランク", sp.zeros(2).rank() == 0)

# (5) 例 7.35 べき零ジョルダンブロックの摂動: 固有多項式 x^n - eps
for n in [2, 3, 4]:
    Bm = sp.zeros(n, n)
    for i in range(n - 1):
        Bm[i, i + 1] = 1
    Bm[n - 1, 0] = e
    check("例7.35 χ = x^n - ε (n=%d)" % n, sp.expand((x * sp.eye(n) - Bm).det()) == sp.expand(x**n - e))
eps_num = 1e-4
for n in [2, 3, 4]:
    Bn = np.zeros((n, n))
    for i in range(n - 1):
        Bn[i, i + 1] = 1
    Bn[n - 1, 0] = eps_num
    mags = np.abs(np.linalg.eigvals(Bn))
    check("例7.35 |λ|=ε^(1/n) (n=%d)" % n, np.allclose(mags, eps_num ** (1.0 / n), rtol=1e-8))
check("例7.35 n=4, ε=1e-4 で |λ|=0.1", abs(eps_num ** 0.25 - 0.1) < 1e-12)

# (6) 例 7.37 ゲルシュゴリン: 円板と固有値
M34 = np.array([[4, 1, 0], [1, 0, 0.5], [0, 0.5, -3]])
ev34 = sorted(np.linalg.eigvalsh(M34))
check("例7.37 固有値 ∈ D3, D2, D1", abs(ev34[2] - 4.2379) < 1e-3 and abs(ev34[1] + 0.15298) < 1e-4 and abs(ev34[0] + 3.08492) < 1e-4)
check("例7.37 円板 D1=[3,5] に1個", 3 <= ev34[2] <= 5 and not (3 <= ev34[1] <= 5))

# (7) 演習 B2 と行列 M
M = sp.Matrix([[5, 1, 0], [1, 0, 1], [0, 1, -5]])
check("B2 固有多項式", sp.expand((x * sp.eye(3) - M).det()) == sp.expand(x**3 - 27 * x))
check("B2 固有値 ±3√3, 0", set(sp.solve(x**3 - 27 * x, x)) == {0, 3 * sp.sqrt(3), -3 * sp.sqrt(3)})
check("B2 円板 [4,6], [-2,2], [-6,-4]", 4 <= 3 * np.sqrt(3) <= 6 and -2 <= 0 <= 2 and -6 <= -3 * np.sqrt(3) <= -4)

# (8) 演習 A1 と B1
A1 = sp.Matrix([[2, 1, 0], [0, 2, 0], [0, 0, 3]])
check("A1 固有多項式", sp.factor((x * sp.eye(3) - A1).det()) == (x - 2) ** 2 * (x - 3))
J_B1 = sp.diag(sp.Matrix([[2, 1], [0, 2]]), sp.Matrix([[2]]), sp.Matrix([[1]]))
Bp = J_B1 - 2 * sp.eye(4)
check("B1 rank(J-2I)=2", Bp.rank() == 2)
check("B1 rank(J-2I)^2=1", (Bp**2).rank() == 1)
check("B1 χ=(x-2)^3(x-1)", sp.factor((x * sp.eye(4) - J_B1).det()) == (x - 2) ** 3 * (x - 1))

# (9) 演習 A2
A2 = sp.Matrix([[1, -2], [2, 1]])
check("A2 固有多項式", sp.expand((x * sp.eye(2) - A2).det()) == x**2 - 2 * x + 5)
Sx = sp.Matrix([[1, 1], [-sp.I, sp.I]])
check("A2 S^-1 A S = diag(1+2i,1-2i)", sp.simplify(Sx.inv() * A2 * Sx) == sp.diag(1 + 2 * sp.I, 1 - 2 * sp.I))

# (10) 演習 A3
N3 = sp.Matrix([[0, 1], [0, 0]])
b11, b12, b21, b22 = sp.symbols("b11 b12 b21 b22")
Bg = sp.Matrix([[b11, b12], [b21, b22]])
check("A3(2) B^2=N0 の解はない", sp.solve(list(Bg**2 - N3), [b11, b12, b21, b22], dict=True) == [])
A3 = sp.Matrix([[0, -1], [1, 0]])
check("A3(3) A^2=-I", A3**2 == -sp.eye(2))
check("A3(3) A^4=I", A3**4 == sp.eye(2))

# (11) 演習 B3 の数値例: ρ(A)<1 ならば Neumann 級数
Ab = np.array([[0.5, 1.0], [0.0, 1.0 / 3.0]])
rho = max(abs(np.linalg.eigvals(Ab)))
check("B3 ρ=1/2", abs(rho - 0.5) < 1e-12)
Sn = np.eye(2) + Ab
P = Ab.copy()
for k in range(2, 80):
    P = P @ Ab
    Sn = Sn + P
check("B3 (I-A)Sn = I（近似）", np.allclose((np.eye(2) - Ab) @ Sn, np.eye(2), atol=1e-12))
check("B3 逆行列と一致", np.allclose(np.linalg.inv(np.eye(2) - Ab), Sn, atol=1e-12))

# (12) 演習 B4
G = sp.Matrix(3, 3, sp.symbols("g0:9"))
check("B4(1) det(G^2)=det(G)^2（3次）", sp.expand((G**2).det() - G.det() ** 2) == 0)
check("B4(1) det(-I_3)=-1", (-sp.eye(3)).det() == -1)

# (13) 演習 C2: x^m - 1 は重根をもたない（m=1..12）
for m in range(1, 13):
    poly = sp.Poly(x**m - 1, x)
    g = sp.gcd(poly, poly.diff(x))
    check("C2 x^m-1 squarefree (m=%d)" % m, g.degree() == 0)

# (14) 演習 C3: トレースの恒等式の例（AB-BA=A をみたす 2x2 の例）
A3c = sp.Matrix([[0, 1], [0, 0]])
B3c = sp.Matrix([[0, 0], [0, 1]])  # AB-BA = A を確認
check("C3 例 AB-BA=A", sp.simplify(A3c * B3c - B3c * A3c) == A3c)
check("C3 tr(A^k)=0", all((A3c**k).trace() == 0 for k in range(1, 4)))

# (15) 連続性（数値）。乱数シード 20261227、5x5、対称行列（正規）、摂動 δ=1e-2, 1e-4, 1e-6
rng = np.random.default_rng(20261227)
n = 5
Q = rng.standard_normal((n, n))
A0 = (Q + Q.T) / 2
E0 = rng.standard_normal((n, n))
E0 = (E0 + E0.T) / 2


def dist(a, b):
    best = np.inf
    for perm in itertools.permutations(range(n)):
        best = min(best, max(abs(a[j] - b[perm[j]]) for j in range(n)))
    return best


spec0 = np.linalg.eigvals(A0)
for delta in [1e-2, 1e-4, 1e-6]:
    spec_d = np.linalg.eigvals(A0 + delta * E0)
    dd = dist(spec_d, spec0)
    # 基準: 対称（正規）行列では d(spec(A+E), spec A) <= ||E||_2 （Weyl の不等式）。ここでは 10 δ を許容値とする
    tol = 10 * delta * np.linalg.norm(E0, 2)
    check("連続性 δ=%g: 距離 %.2e <= %.2e" % (delta, dd, tol), dd <= tol)

# (16) 定理の個数の式: 行列の階数から d_k と n_{λ,l} を計算する
def block_counts(A, lam):
    n_ = A.rows
    M_ = A - lam * sp.eye(n_)
    d = [n_ - (M_**k).rank() if k else 0 for k in range(n_ + 2)]
    return {l: (d[l] - d[l - 1]) - (d[l + 1] - d[l]) for l in range(1, n_ + 1)}


c = block_counts(J_B1, 2)
check("B1 n_{2,1}=1, n_{2,2}=1, n_{2,l}=0 (l>=3)", c == {1: 1, 2: 1, 3: 0, 4: 0})
check("B1 固有値1の細胞は大きさ1が1個", block_counts(J_B1, 1) == {1: 1, 2: 0, 3: 0, 4: 0})
check("A1 固有値2の細胞は大きさ2が1個", block_counts(A1, 2) == {1: 0, 2: 1, 3: 0})
Aeps = sp.Matrix([[0, sp.Rational(1, 100)], [0, 0]])
check("反例: A_eps の Ker の次元は 1, 2", [2 - (Aeps**k).rank() for k in (1, 2)] == [1, 2])
check("反例: A_eps の細胞は大きさ2が1個", block_counts(Aeps, 0) == {1: 0, 2: 1})


# (17) 演習 B2 の円板: 行列から中心と半径を計算する
def disks(A):
    return [(A[i, i], sum(abs(A[i, j]) for j in range(A.cols) if j != i)) for i in range(A.rows)]


dk = disks(M)
check("B2 中心と半径", dk == [(5, 1), (0, 2), (-5, 1)])
check("B2 円板は互いに交わらない", all(abs(a - b) > r + s for (a, r), (b, s) in itertools.combinations(dk, 2)))
evM = np.linalg.eigvalsh(np.array(M.tolist(), dtype=float))
check("B2 各円板に1個", all(sum(abs(v - float(a)) <= float(r) for v in evM) == 1 for a, r in dk))
check("ゲルシュゴリンの図の円板", disks(sp.Matrix([[4, 1, 0], [1, 0, sp.Rational(1, 2)], [0, sp.Rational(1, 2), -3]]))
      == [(4, 1), (0, sp.Rational(3, 2)), (-3, sp.Rational(1, 2))])

# (18) 広義固有空間と射影の例
Ag = sp.Matrix([[2, 1, 1], [0, 2, 1], [0, 0, 3]])
Mg = Ag - 2 * sp.eye(3)
check("例: M^2=M^3", Mg**2 == sp.Matrix([[0, 0, 2], [0, 0, 1], [0, 0, 1]]) and Mg**3 == Mg**2)
check("例: dim Ker M=1, dim Ker M^3=2", 3 - Mg.rank() == 1 and 3 - (Mg**3).rank() == 2)
P1 = -(Ag - sp.eye(3)) * (Ag - 3 * sp.eye(3))
P2 = Mg**2
check("例: c1 q1 + c2 q2 = 1", sp.expand((x - 2) ** 2 - (x - 1) * (x - 3)) == 1)
check("例: P1", P1 == sp.Matrix([[1, 0, -2], [0, 1, -1], [0, 0, 0]]))
check("例: P1+P2=I, P1P2=0, 冪等", P1 + P2 == sp.eye(3) and P1 * P2 == sp.zeros(3) and P1**2 == P1 and P2**2 == P2)
check("例: E_3 は (2,1,1)", (Ag - 3 * sp.eye(3)) * sp.Matrix([2, 1, 1]) == sp.zeros(3, 1) and P2.rank() == 1)

# (19) よくある誤りの例と、正規でない B_eps
Ad = sp.diag(1, 0)
check("tr の例: f(A)=diag(1,-1)", 2 * Ad - Ad.trace() * sp.eye(2) == sp.diag(1, -1))
for n_ in (2, 4):
    Bm = sp.zeros(n_, n_)
    for i in range(n_ - 1):
        Bm[i, i + 1] = 1
    Bm[n_ - 1, 0] = e
    ep = sp.Symbol("epsilon")
    Br = Bm.subs(e, sp.Symbol("p", positive=True))
    p_ = sp.Symbol("p", positive=True)
    check("B_eps B_eps^* (n=%d)" % n_, Br * Br.T == sp.diag(*([1] * (n_ - 1) + [p_**2])))
    check("B_eps^* B_eps (n=%d)" % n_, Br.T * Br == sp.diag(*([p_**2] + [1] * (n_ - 1))))

print("all checks passed")
