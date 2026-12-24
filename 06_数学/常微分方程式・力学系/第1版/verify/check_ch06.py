"""第6章「スツルム・リウヴィル理論」の本文と解答に出る数値・恒等式・反例を assert で確かめる。

使い方: python verify/check_ch06.py          （不一致があれば AssertionError で非0終了）
        python verify/check_ch06.py figure   （検算に加えて、図 figs/ch06_ou.pdf を作り直す）

乱数は使わない。恒等式は sympy、積分は mpmath、固有値は scipy の三重対角行列の固有値計算で確かめる。
有限個の点・有限個の n, h, R, D で調べるだけなので、一般の主張や極限の証明の代わりにはならない。

数値実験（決定論的。比べる理論値と合否の基準）
  実験1 OU過程の差分の誤差：R=8、反射壁、h=0.4,0.2,0.1,0.05、n=1..4。理論は誤差が h^2 に比例。
        両対数の傾きが 2±0.2 なら合格。
  実験2 箱の誤差：h=0.01 と 0.005 から外挿し、R=2..6。理論値 n より大きく、R とともに減ること。
        R=5,6、n=1,2 で、本文の近似式との比が 0.8〜1.1 なら合格。
        これとは別に、クンマーの関数の式から箱の誤差を求め、比が R=5,6,8,10 で 1 へ単調に近づき、
        1-(比) と n/R^2 の比が R=10 で 1.1 以下（1 より大）、R=8 より 1 に近いこと。
  実験3 中心差分の失敗例：R=10、h=0.25、両端が吸収壁。実数でない固有値が現れること（個数は本文と一致）。
        比較のため h=0.1（|x|h<=1）では現れないこと。
  実験4 二重井戸（演習 D1）：D<=0.05 で、比 λ1/K と 1-1.5D の差の絶対値が 6.6 D^2 以下。
        この係数は事前の理論値ではなく、試しの計算を見てから決めた上限で、再現性の検査として使う。
"""
import math
import pathlib
import platform
import sys

import mpmath as mp
import numpy as np
import scipy
import sympy as sp
from scipy.linalg import eigh_tridiagonal, eigvals

mp.mp.dps = 20
pi, inf = mp.pi, mp.inf


def near(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b, tol)


def rd(a, s):
    """a を丸めると本文の数字 s になる"""
    m = s.split("e")[0]
    e = int(s.split("e")[1]) if "e" in s else 0
    digits = len(m.split(".")[1]) if "." in m else 0
    assert abs(mp.mpf(a) - mp.mpf(s)) <= mp.mpf(10) ** (e - digits) * mp.mpf("0.5001"), (a, s)


def zero(e):
    assert sp.simplify(e) == 0, e


x, z = sp.symbols("x z", real=True)
s = sp.symbols("s")


def sec_form():
    f = [sp.Function(n)(x) for n in ("P", "Q", "w", "u", "v")]
    P, Q, w, u, v = f
    A = lambda h: (-(P * h.diff(x)).diff(x) + Q * h) / w
    zero(sp.expand(w * (A(u) * v - u * A(v)) - (P * (u * v.diff(x) - u.diff(x) * v)).diff(x)))
    p0, p1, p2 = [sp.Function(n)(x) for n in ("p0", "p1", "p2")]
    lhs = p2 * u.diff(x, 2) + p1 * u.diff(x) + p0 * u
    W = P / p2
    rhs = -(-(P * u.diff(x)).diff(x) - p0 * W * u) / W
    zero(sp.expand((lhs - rhs).subs(P.diff(x), p1 / p2 * P).doit()))
    # 例題6.1
    n = sp.symbols("n", integer=True, positive=True)
    u1 = sp.sin(n * sp.pi * sp.log(x))
    zero(x**2 * u1.diff(x, 2) + x * u1.diff(x) + n**2 * sp.pi**2 * u1)
    val = mp.quad(lambda r: mp.sin(pi * mp.log(r)) * mp.sin(2 * pi * mp.log(r)), [1, 1.6, 2.1, mp.e])
    near(val, -(mp.e + 1) / 2 * (1 / (1 + pi**2) - 1 / (1 + 9 * pi**2)), 1e-14)
    near(mp.quad(lambda r: mp.sin(pi * mp.log(r)) * mp.sin(2 * pi * mp.log(r)) / r, [1, 1.6, 2.1, mp.e]), 0, 1e-14)


def sec_sym():
    # 反例6.5
    a1 = sp.integrate(-sp.diff(x**2, x, 2) * x**3, (x, 0, 1))
    a2 = sp.integrate(-(x**2) * sp.diff(x**3, x, 2), (x, 0, 1))
    assert a1 == sp.Rational(-1, 2) and a2 == sp.Rational(-3, 2) and a1 - a2 == 1
    # 反例: u(1)=2u(0), u'(1)=2u'(0)
    for m in (-2, -1, 0, 1, 2):
        kk = mp.log(2) + 2j * pi * m
        near(mp.exp(kk), 2, 1e-15)
        near(kk * mp.exp(kk), 2 * kk, 1e-14)
        assert (abs(mp.im(-kk**2)) > 1) == (m != 0)
    # 図6.1 の零点
    uz = [n * math.pi / 2 for n in range(5)]
    vz = [(n * math.pi - 0.9) / 3 for n in range(1, 7)]
    for a, b in zip([0.7472, 1.7944, 2.8416, 3.8888, 4.9360, 5.9832], vz):
        near(a, b, 6e-5)
    cnt = [sum(a < q < b for q in vz) for a, b in zip(uz, uz[1:])]
    assert cnt == [1, 2, 1, 2], cnt
    assert not any(vz[1] < q < vz[2] for q in uz)


def sec_bc():
    # 反例6.7(1)：[0,2π] の周期境界条件では λ=1 が2重、[0,1] では正の固有値は 4π^2 から
    for f in (sp.cos(x), sp.sin(x)):
        zero(f.diff(x, 2) + f)
        for q in (f, f.diff(x)):
            assert q.subs(x, 0) == q.subs(x, 2 * sp.pi)
    N = 400
    for length, want in ((2 * math.pi, 1.0), (1.0, 4 * math.pi**2)):
        c = np.eye(N)
        e = np.linalg.eigvalsh(2 * c - np.roll(c, 1, 0) - np.roll(c, -1, 0)) * (N / length) ** 2
        near(e[0], 0, 1e-8)
        near(e[1] / want, 1, 1e-3), near(e[2] / want, 1, 1e-3)
        assert e[3] > 3.9 * want
    # 命題6.18の前：f'(0)=f(0)、f'(1)=0 では、(b) の境界の項は残るが対称
    f, g = 1 + x - x**2 / 2, 1 + x - x**3 / 3
    for q in (f, g):
        assert q.diff(x).subs(x, 0) == q.subs(x, 0) and q.diff(x).subs(x, 1) == 0
    term = f.diff(x) * g
    assert term.subs(x, 1) - term.subs(x, 0) == -1
    assert sp.integrate(f.diff(x, 2) * g, (x, 0, 1)) == sp.integrate(f * g.diff(x, 2), (x, 0, 1))
    # レイリー商の境界の項：u(0)=0、u'(1)+h u(1)=0 で <Au,u> = ∫u'^2 + h u(1)^2
    h = sp.symbols("h", positive=True)
    u = x - (1 + h) / (2 + h) * x**2
    zero(u.diff(x).subs(x, 1) + h * u.subs(x, 1))
    zero(sp.integrate(-u.diff(x, 2) * u, (x, 0, 1)) - sp.integrate(u.diff(x) ** 2, (x, 0, 1)) - h * u.subs(x, 1) ** 2)
    # 6.6節の導入：a=2(1-x^2)、b=-2x は 1階の項があっても dx について対称。ρ は定数
    L = lambda q: -2 * x * q.diff(x) + (1 - x**2) * q.diff(x, 2)
    f, g = x**3 + x, x**2 + x + 1
    assert sp.integrate(L(f) * g, (x, -1, 1)) == sp.integrate(f * L(g), (x, -1, 1)) == sp.Rational(-32, 15)


def sec_flow():
    # 定理6.17 の後：a=2、b=1+x^2 で、J=1 の可積分な密度。ρ=exp(x+x^3/3)
    t = sp.symbols("t", positive=True)
    ex = -t * (1 + x**2) - t**2 * x - t**3 / 3
    zero(sp.expand((x + x**3 / 3) - (x + t + (x + t) ** 3 / 3) - ex))
    # x^2+tx+t^2/3 >= x^2/4 の平方完成
    zero(sp.expand(x**2 + t * x + t**2 / 3 - x**2 / 4 - (sp.sqrt(3) / 2 * x + t / sp.sqrt(3)) ** 2))
    f = lambda c, k=0: mp.quad(lambda r: (-(2 * r * c + r * r)) ** k * mp.exp(-r * (1 + c * c) - r * r * c - r**3 / 3), [0, 0.02, 0.2, 1, 3, 8, 30])
    for c in (-8, -2, -1, 0, 0.7, 2, 8):
        c = mp.mpf(c)
        near(f(c, 1) - (1 + c * c) * f(c), -1, 1e-10)
        assert 0 < f(c) <= 1 / (1 + c * c / 4)
    # ブラウン運動：J=-(1/2)p'=c なら p は1次式
    q, c = sp.Function("q"), sp.symbols("c")
    zero(sp.dsolve(-q(x).diff(x) / 2 - c, q(x)).rhs.diff(x, 2))


def sec_exist():
    # ブラウン橋：-u''=f を解く。K の固有値の和
    G = lambda a, b: min(a, b) - a * b
    for n in (1, 2, 3):
        for a in (mp.mpf("0.3"), mp.mpf("0.71")):
            v = mp.quad(lambda b: G(a, b) * mp.sin(n * pi * b), [0, a, 1])
            near(v, mp.sin(n * pi * a) / (n * pi) ** 2, 1e-15)
    near(mp.nsum(lambda n: 1 / (n * pi) ** 2, [1, inf]), mp.mpf(1) / 6, 1e-12)
    assert sp.integrate((1 - 2 * x) ** 2, (x, 0, 1)) / sp.integrate(x**2 * (1 - x) ** 2, (x, 0, 1)) == 10
    rd(pi**2, "9.8696")
    rd((10 / pi**2 - 1) * 100, "1.3")
    # 近似固有関数列の計算
    R = sp.symbols("R", positive=True)
    chi = sp.Function("chi")
    kr = sp.symbols("k", real=True)
    uR = chi(x / R) * sp.exp(sp.I * kr * x)
    X = sp.symbols("X")
    c1, c2 = chi(X).diff(X).subs(X, x / R), chi(X).diff(X, 2).subs(X, x / R)
    e = (-uR.diff(x, 2) - kr**2 * uR + (2 * sp.I * kr / R * c1 + c2 / R**2) * sp.exp(sp.I * kr * x)).doit()
    zero(e)


def sec_gen():
    a, b, f = [sp.Function(n)(x) for n in ("a", "b", "f")]
    Phi = sp.Function("Phi")(x)
    rho = 2 / a * sp.exp(Phi)
    e = ((a / 2 * rho * f.diff(x)).diff(x) / rho).subs(Phi.diff(x), 2 * b / a)
    zero(sp.expand(e - b * f.diff(x) - a / 2 * f.diff(x, 2)))
    # J = -(a/2) p_s g'
    g = sp.Function("g")(x)
    J = b * rho * g - (a / 2 * rho * g).diff(x).subs(Phi.diff(x), 2 * b / a)
    zero(sp.expand(J + a / 2 * rho * g.diff(x)))
    # 反例（3次元動径）
    xx = sp.symbols("xx", positive=True)
    L = lambda h: h.diff(xx, 2) + 2 / xx * h.diff(xx)
    f1, g1 = sp.exp(-xx), sp.exp(-xx) / xx
    zero(L(g1) - g1)
    zero(L(f1) - sp.exp(-xx) * (1 - 2 / xx))
    assert sp.integrate(sp.simplify(L(f1) * g1 * xx**2), (xx, 0, sp.oo)) == sp.Rational(-3, 4)
    assert sp.integrate(sp.simplify(f1 * L(g1) * xx**2), (xx, 0, sp.oo)) == sp.Rational(1, 4)
    assert sp.limit(xx**2 * (f1.diff(xx) * g1 - f1 * g1.diff(xx)), xx, 0) == 1


def He(n):
    h = [sp.Integer(1), z]
    for j in range(1, n):
        h.append(sp.expand(z * h[j] - j * h[j - 1]))
    return h[: n + 1]


def sec_ou():
    h = He(8)
    assert h[2] == z**2 - 1 and h[3] == z**3 - 3 * z
    mom = lambda q: sum(c * (sp.factorial2(m - 1) if m > 0 else 1) for (m,), c in sp.Poly(q, z).terms() if m % 2 == 0)
    for n in range(9):
        zero(h[n].diff(z, 2) - z * h[n].diff(z) + n * h[n])
        if n:
            zero(h[n].diff(z) - n * h[n - 1])
            zero(h[n] - (z * h[n - 1] - h[n - 1].diff(z)))
        zero(sp.expand(2 ** sp.Rational(n, 2) * h[n].subs(z, sp.sqrt(2) * x)) - sp.hermite(n, x))
        for m in range(n + 1):
            assert mom(sp.expand(h[n] * h[m])) == (sp.factorial(n) if m == n else 0)
    th, sg = sp.symbols("theta sigma", positive=True)
    ss = sg / sp.sqrt(2 * th)
    for n in range(5):
        f = h[n].subs(z, x / ss)
        zero(-th * x * f.diff(x) + sg**2 / 2 * f.diff(x, 2) + n * th * f)
    # 重い裾：比が 0 へ（nu=3 と 1/2、h は滑らかな 5 次の継ぎ目）
    for nu in (3.0, 0.5):
        c = 1 / (2 * mp.quad(lambda r: (1 + r * r) ** (-(nu + 1) / 2), [0, 1, 10, 100, inf]))
        p = lambda r: c * (1 + r * r) ** (-(nu + 1) / 2)
        st = lambda q: q**3 * (10 - 15 * q + 6 * q * q)
        ds = lambda q: 30 * q * q * (1 - q) ** 2
        prev = mp.mpf(10)
        for R in (4, 16, 64, 256):
            num = 2 * mp.quad(lambda r: (ds(r / R - 1) / R) ** 2 * p(r), [R, 2 * R])
            m1 = 2 * (mp.quad(lambda r: st(r / R - 1) * p(r), [R, 2 * R]) + mp.quad(p, [2 * R, 20 * R, inf]))
            m2 = 2 * (mp.quad(lambda r: st(r / R - 1) ** 2 * p(r), [R, 2 * R]) + mp.quad(p, [2 * R, 20 * R, inf]))
            q = num / (m2 - m1**2)
            assert q < prev / 8, (nu, R, q)
            prev = q


def fv(U, lo, hi, N, m=5):
    """-(1/ρ)(ρ f')'、ρ=e^{-U}、反射壁。隣との成分は -1/h^2"""
    h = (hi - lo) / N
    g = lo + (np.arange(N) + 0.5) * h
    u = U(g) / 2
    r = np.exp(u[:-1] - u[1:])
    d = np.zeros(N)
    d[:-1] += r
    d[1:] += 1 / r
    return eigh_tridiagonal(d / h**2, -np.ones(N - 1) / h**2, select="i", select_range=(0, m - 1))[0]


OUU = lambda g: g * g / 2


def box(R):
    a, b = fv(OUU, -R, R, round(2 * R / 0.01)), fv(OUU, -R, R, round(2 * R / 0.005))
    return (4 * b - a) / 3


def approx(n, R):
    h = He(n)[n]
    return 2 * math.exp(-R * R / 2) / math.sqrt(2 * math.pi) * float(h.subs(z, R) * h.diff(z).subs(z, R)) / math.factorial(n)


def box_exact(n, R):
    """[-R,R]、反射壁の -f''+xf'=λf の、n に近い固有値と n の差（クンマーの関数）"""
    with mp.workdps(50):
        R = mp.mpf(R)

        def df(d):
            q = n + d
            if n % 2 == 0:
                return -q * R * mp.hyp1f1(1 - q / 2, 1.5, R * R / 2)
            u = (1 - q) / 2
            return mp.hyp1f1(u, 1.5, R * R / 2) + R * R * u / 1.5 * mp.hyp1f1(u + 1, 2.5, R * R / 2)

        g = mp.mpf(approx(n, R)) if approx(n, R) > 0 else mp.mpf(6)
        lo, hi = g / 2, 3 * g
        assert df(lo) * df(hi) < 0
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if df(lo) * df(m) > 0 else (lo, m)
        return lo


def sec_box():
    # 差分から外挿した表の値と、独立な計算が合う
    for n in (1, 2, 4):
        for R in (2, 3, 4):
            near(box(R)[n] - n, box_exact(n, R), 2e-6)
    r = {(n, R): float(box_exact(n, R) / approx(n, R)) for n in (1, 2, 4) for R in (3, 5, 6, 8, 10)}
    for n, s3 in ((1, "0.990"), (2, "0.979"), (4, "0.956")):
        assert r[n, 5] < r[n, 6] < r[n, 8] < r[n, 10] < 1
        c8, c10 = (1 - r[n, 8]) * 64 / n, (1 - r[n, 10]) * 100 / n
        assert 1 < c10 < c8 and c10 < 1.1, (n, c8, c10)
        rd(r[n, 10], s3)
    # 図の説明：近似式が使えない範囲
    assert approx(4, 2) < 0
    assert 1.8 < r[4, 3] < 2.2 and 1.8 < box_exact(2, 2) / approx(2, 2) < 2.2


def sec_num():
    hs = [0.4, 0.2, 0.1, 0.05]
    E = np.array([fv(OUU, -8, 8, round(16 / h)) for h in hs])
    tab = {0.4: "0.9801 1.9594 2.9371 3.9124", 0.2: "0.9950 1.9900 2.9848 3.9795",
           0.1: "0.9988 1.9975 2.9962 3.9950", 0.05: "0.9997 1.9994 2.9991 3.9987"}
    for h, e in zip(hs, E):
        near(e[0], 0, 1e-10)
        for a, b in zip(e[1:], tab[h].split()):
            rd(a, b)
    err = np.arange(5) - E
    for n in range(1, 5):
        sl = np.polyfit(np.log(hs), np.log(err[:, n]), 1)[0]
        assert abs(sl - 2) < 0.2, (n, sl)
        print(f"  差分の誤差 n={n} 傾き {sl:.3f}")
    bt = {2: "1.2430 3.2457 10.6915", 3: "1.0239 2.1845 5.6195", 4: "1.0010 2.0135 4.2813", 5: "1.0000 2.0003 4.0198"}
    prev = np.full(5, np.inf)
    for R in (2, 3, 4, 5, 6):
        e = box(R)
        if R in bt:
            for a, b in zip((e[1], e[2], e[4]), bt[R].split()):
                rd(a, b)
        d = e - np.arange(5)
        assert np.all(d[1:] > 0) and np.all(d[1:] < prev[1:])
        prev = d
        if R >= 5:
            for n in (1, 2):
                assert 0.8 < d[n] / approx(n, R) < 1.1, (R, n, d[n], approx(n, R))
    # 中心差分の失敗例
    for h, want in ((0.25, 12), (0.1, 0)):
        N = round(20 / h)
        g = -10 + np.arange(1, N) * h
        A = np.diag(np.full(N - 1, 2 / h**2)) - np.diag(1 / h**2 - g[:-1] / (2 * h), 1) - np.diag(1 / h**2 + g[1:] / (2 * h), -1)
        v = eigvals(A)
        got = int(np.sum(np.abs(v.imag) > 1e-6))
        assert got == want and (h != 0.25 or len(v) == 79), (h, got, len(v))


def sec_ans():
    # A1
    u = sp.Function("u")(x)
    for P, w, p2, p1 in ((sp.exp(-x**2), sp.exp(-x**2), 1, -2 * x), (x * sp.exp(-x), sp.exp(-x), x, 1 - x), (1 - x**2, 1, 1 - x**2, -2 * x)):
        zero(sp.expand((P * u.diff(x)).diff(x) - w * (p2 * u.diff(x, 2) + p1 * u.diff(x))))
    # A2
    for m in range(4):
        for n in range(4):
            v = mp.quad(lambda r: mp.cos((m + 0.5) * pi * r) * mp.cos((n + 0.5) * pi * r), mp.linspace(0, 1, 5))
            near(v, 0.5 if m == n else 0, 1e-14)
    # A3
    kk = sp.symbols("kk", positive=True)
    xp = sp.symbols("xp", positive=True)
    rho = xp ** (kk - 1) * sp.exp(-xp)
    f = sp.Function("f")(xp)
    zero(sp.expand(sp.simplify((xp * rho * f.diff(xp)).diff(xp) / rho - xp * f.diff(xp, 2) - (kk - xp) * f.diff(xp))))
    rho2 = 2 / (2 * xp) * sp.exp(sp.integrate(sp.expand((kk - xp) / xp), xp) + 1)  # x_0=1
    zero(sp.simplify(rho2 / (sp.E * rho)) - 1)
    La = lambda q, k0: xp * q.diff(xp, 2) + (k0 - xp) * q.diff(xp)
    zero(La(sp.Integer(1) * xp**0, kk))
    zero(sp.expand(La(xp - kk, kk) + (xp - kk)))
    for k0 in (sp.Rational(1, 2), sp.Integer(3)):
        f1, g1 = xp**3 - 2 * xp + 1, xp**2 + 5
        it = lambda q: sum(co * sp.gamma(k0 + m) for (m,), co in sp.Poly(sp.expand(q), xp).terms())
        zero(sp.simplify(it(La(f1, k0) * g1) - it(f1 * La(g1, k0))))
    mu_, sg_ = sp.symbols("mu sigma", positive=True)
    for sgn in (1, -1, 0):
        r1 = 2 / sg_**2 * sp.exp(2 * sgn * mu_ * x / sg_**2)
        zero(sgn * mu_ * r1 - (sg_**2 / 2 * r1).diff(x))
        assert sp.integrate(r1, (x, -sp.oo, sp.oo)) == sp.oo
    # B1 (1) 一般の q（m=1, M=2、q は 1 と 4 の間を動く）での零点の間隔
    from scipy.integrate import solve_ivp as ivp
    for w0 in (0.3, 1.0, 2.7):
        so = ivp(lambda r, Y: [Y[1], -(2.5 + 1.5 * math.sin(w0 * r)) * Y[0]], (0, 80), [0.4, 1], rtol=1e-10, atol=1e-12, events=lambda r, Y: Y[0])
        dz = np.diff(so.t_events[0])
        assert len(dz) > 20 and np.all(dz >= math.pi / 2) and np.all(dz <= math.pi)
    # B1 (3) 零点の間隔（数値積分で u を解く）
    from scipy.integrate import solve_ivp
    ev = lambda r, Y: Y[0]
    sol = solve_ivp(lambda r, Y: [Y[1], -(1 + 1 / (1 + r)) * Y[0]], (0, 300), [1, 0], rtol=1e-10, atol=1e-12, events=ev)
    zr = sol.t_events[0]
    d = np.diff(zr)
    assert np.all(d < math.pi) and np.all(d > math.pi / np.sqrt(1 + 1 / (1 + zr[:-1]))) and math.pi - d[-1] < 0.006
    # B2
    kap = mp.findroot(lambda q: q * mp.cos(q) + mp.sin(q), 2)
    rd(kap, "2.0288")
    rd(kap**2, "4.1159")
    for hh, num in ((-3, 1), (-1.5, 1), (-1, 0), (0.5, 0)):
        gr = np.linspace(1e-3, 20, 200001)
        F = gr * np.cosh(gr) / np.sinh(gr) + hh
        assert int(np.sum(F[:-1] * F[1:] < 0)) == num
    # B3
    mu, R = 1.3, 4.0
    a, b = fv(lambda g: mu * g, 0, R, 800), fv(lambda g: mu * g, 0, R, 1600)
    e = (4 * b - a) / 3
    for n in range(5):
        near(e[n], 0 if n == 0 else mu**2 / 4 + (n * math.pi / R) ** 2, 1e-5)
    # B3 (3) 有界な範囲での間隔の評価
    for R in (10.0, 100.0, 1000.0):
        lam_ = 9.0
        ks = np.arange(1, int(R * math.sqrt(lam_) / math.pi) + 1)
        gap = (2 * ks + 1) * math.pi**2 / R**2
        assert gap.max() <= 2 * math.pi * math.sqrt(lam_) / R + math.pi**2 / R**2 + 1e-12
    # B4
    kp, km = [1.0, 2.5, 0.3, 4.0], [0.7, 1.1, 2.0, 0.2]
    G = np.zeros((5, 5))
    for i in range(4):
        G[i, i + 1] = kp[i]
        G[i + 1, i] = km[i]
    G -= np.diag(G.sum(1))
    v = np.sort_complex(eigvals(-G))
    assert max(abs(v.imag)) < 1e-10 and abs(v[0]) < 1e-10 and np.all(np.diff(v.real) > 1e-3)
    v = np.sort_complex(eigvals(np.roll(np.eye(3), 1, 1) - np.eye(3)))
    near(v[0], -1.5 - math.sqrt(3) / 2 * 1j, 1e-12)
    # C1：反射壁の正の固有値 > min U''。U = x^2/2 + 0.3 x^4 - 0.2 x、[-1,1.5] では U'' = 1+3.6x^2 >= 1
    e = fv(lambda g: g**2 / 2 + 0.3 * g**4 - 0.2 * g, -1, 1.5, 2000)
    assert e[1] > 1 and all(box(R)[1] > 1 for R in (2, 3, 4))
    # C2 (3) の不等式を f=z^3+z^2-1 と f=2z で
    mom = lambda q: sum(c * (sp.factorial2(m - 1) if m > 0 else 1) for (m,), c in sp.Poly(sp.expand(q), z).terms() if m % 2 == 0)
    f = z**3 + z**2 - 1
    assert mom(f) == 0 and mom(f**2) < mom(f.diff(z) ** 2) and mom((2 * z) ** 2) == mom(sp.Integer(4) * z**0 + 0 * z) == 4
    # C3
    T, S = sp.tanh(x), 1 - sp.tanh(x) ** 2
    psi = (T - s) * sp.exp(s * x)
    for q, lam in ((psi, 1 - s**2), (T, 1), (x * T - 1, 1)):
        zero(sp.expand(sp.expand(-q.diff(x, 2) + (1 - 2 * S) * q - lam * q) * sp.exp(-s * x)))
    zero(sp.simplify((T + 1) * sp.exp(-x) - 1 / sp.cosh(x)).rewrite(sp.exp))
    U = 2 * sp.log(sp.cosh(x))
    zero((U.diff(x) ** 2 / 4 - U.diff(x, 2) / 2 - (1 - 2 * S)).rewrite(sp.exp))
    near(mp.quad(lambda r: mp.sech(r) ** 2, [-inf, 0, inf]), 2, 1e-14)
    # (5) 近似固有関数列：χ=c exp(-1/(1-y^2))、k=1.3 で、ノルムが解答の評価以下で減る
    y = np.linspace(-1, 1, 200003)[1:-1]
    dy = y[1] - y[0]
    c0 = np.exp(-1 / (1 - y * y))
    c0 /= math.sqrt(np.sum(c0**2) * dy)
    l1 = -2 * y / (1 - y * y) ** 2
    l2 = -2 / (1 - y * y) ** 2 - 8 * y * y / (1 - y * y) ** 3
    c1, c2 = c0 * l1, c0 * (l1**2 + l2)
    nm = lambda q: math.sqrt(np.sum(np.abs(q) ** 2) * dy)
    k0, prev = 1.3, np.inf
    for n in (1, 2, 4, 8, 32):
        val = nm(-c2 / n**2 - 2j * k0 / n * c1 - 2 / np.cosh(2 * n + n * y) ** 2 * c0)
        assert val <= 2 * k0 / n * nm(c1) + nm(c2) / n**2 + 8 * math.exp(-2 * n) and val < prev
        prev = val
    # 箱を広げると、最小の正の固有値が上から 1 に近づく
    pr = 9
    for R in (10, 20, 40):
        e = fv(lambda g: 2 * np.log(np.cosh(g)), -R, R, 40 * R)
        assert abs(e[0]) < 1e-9 and 1 < e[1] < pr
        pr = e[1]
    assert pr < 1.002


def sec_d1():
    tab = {0.1: ("3.355e-2", "0.9078", "0.8500"), 0.05: ("2.776e-3", "0.9153", "0.9250"), 0.03: ("1.027e-4", "0.9491", "0.9550"),
           0.025: ("1.959e-5", "0.9585", "0.9625"), 0.02: ("1.623e-6", "0.9676", "0.9700")}
    lam = lambda D, B, h: fv(lambda g: (g**4 / 4 - g * g / 2) / D, -B, B, round(2 * B / h), 2)[1] * D
    for D, row in tab.items():
        l = (4 * lam(D, 2.5, 0.005) - lam(D, 2.5, 0.01)) / 3
        q = l / (math.sqrt(2) / math.pi * math.exp(-1 / (4 * D)))
        rd(l, row[0]), rd(q, row[1]), rd(1 - 1.5 * D, row[2])
        if D <= 0.05:
            assert abs(q - 1 + 1.5 * D) <= 6.6 * D * D, (D, q)
    v = [lam(0.05, 2.5, h) for h in (0.02, 0.01, 0.005)]
    for a, b in zip(v, ("2.7784e-3", "2.7767e-3", "2.7763e-3")):
        rd(a, b)
    assert 3.5 < (v[0] - v[1]) / (v[1] - v[2]) < 4.5
    assert abs(lam(0.05, 3.0, 0.005) / v[2] - 1) < 1e-6
    corr = lambda u2, u3, u4: sp.Rational(5 * u3**2, 24 * u2**3) - sp.Rational(u4, 8 * u2**2)
    assert corr(2, 6, 6) == corr(1, 0, -6) == sp.Rational(3, 4)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic", "DejaVu Sans"], "font.size": 10, "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "pdf.fonttype": 42})
    col, mk = ["#1F4E79", "#B35C00", "#2E6B30", "#5B3A8C"], ["o", "s", "^", "D"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    hs = np.array([0.4, 0.2, 0.1, 0.05])
    err = np.arange(5) - np.array([fv(OUU, -8, 8, round(16 / h)) for h in hs])
    for n in range(1, 5):
        ax[0].loglog(hs, err[:, n], color=col[n - 1], marker=mk[n - 1], ms=4.5, lw=1.2, label=f"$n={n}$")
    ax[0].loglog(hs, 0.045 * hs**2, "k--", lw=1)
    ax[0].text(0.115, 2.6e-4, "傾き 2")
    ax[0].set_xticks(hs, [str(h) for h in hs])
    ax[0].minorticks_off()
    ax[0].set(xlabel="格子幅 $h$", ylabel="$n-\\lambda_n$")
    ax[0].legend(frameon=False, fontsize=9)
    Rs = np.array([2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6])
    d = np.array([box(R) for R in Rs]) - np.arange(5)
    fine = np.linspace(2, 6, 101)
    for n in (1, 2, 4):
        ax[1].semilogy(Rs, d[:, n], color=col[n - 1], marker=mk[n - 1], ms=4.5, lw=0, label=f"$n={n}$")
        st = {1: 2.0, 2: 2.4, 4: 3.4}[n]  # 図の説明に書いた範囲
        g = fine[fine >= st - 1e-9]
        ax[1].semilogy(g, [approx(n, R) for R in g], color=col[n - 1], ls=":", lw=1.4)
    ax[1].set(xlabel="箱の半分の長さ $R$", ylabel="$\\lambda_n(R)-n$")
    ax[1].legend(frameon=False, fontsize=9)
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
        q.grid(alpha=0.25, lw=0.5)
    out = pathlib.Path(__file__).resolve().parent.parent / "figs" / "ch06_ou.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote figs/ch06_ou.pdf")


if __name__ == "__main__":
    print("python", platform.python_version(), "numpy", np.__version__, "scipy", scipy.__version__, "sympy", sp.__version__, "mpmath", mp.__version__)
    for fn in (sec_form, sec_sym, sec_bc, sec_flow, sec_exist, sec_gen, sec_ou, sec_num, sec_box, sec_ans, sec_d1):
        fn()
        print("ok", fn.__name__)
    if len(sys.argv) > 1 and sys.argv[1] == "figure":
        figure()
