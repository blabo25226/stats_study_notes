"""第4章の本文と解答の数値・恒等式・有限の反例を確かめる。不一致なら非0で終わる。"""
import sys

import sympy as sp

x, y, t, s, u, v, D, th, sig = sp.symbols("x y t s u v D theta sigma", real=True)


def zero(e):
    assert sp.simplify(e) == 0, e


def bracket(U, V):
    """[U,V] = (∇V)U - (∇U)V（本文の記号の約束）。"""
    z = sp.Matrix([x, y])
    return V.jacobian(z) * U - U.jacobian(z) * V


def main():
    # 1刻みの共分散（伊藤の公式で ∫W ds = ∫(Δ-u) dW）
    c = sp.Matrix([
        [sp.integrate(1, (u, 0, D)), sp.integrate(D - u, (u, 0, D))],
        [sp.integrate(D - u, (u, 0, D)), sp.integrate((D - u) ** 2, (u, 0, D))],
    ])
    assert c == sp.Matrix([[D, D**2 / 2], [D**2 / 2, D**3 / 3]])
    zero(c.det() - D**4 / 12)
    zero(c[1, 1] - c[0, 1] ** 2 / c[0, 0] - D**3 / 12)
    a1 = c.subs(D, sp.Rational(1, 4))
    assert a1 == sp.Matrix([[sp.Rational(1, 4), sp.Rational(1, 32)],
                            [sp.Rational(1, 32), sp.Rational(1, 192)]])
    assert a1.det() == sp.Rational(1, 3072)

    # OU の Q（積分の形と閉じた式、Δ→0 の先頭項、B1 の不等式の被積分関数）
    e = sp.exp(-th * s)
    qxx = sig**2 * sp.integrate(e**2, (s, 0, D), conds="none")
    qxj = sig**2 * sp.integrate(e * (1 - e) / th, (s, 0, D), conds="none")
    qjj = sig**2 * sp.integrate(((1 - e) / th) ** 2, (s, 0, D), conds="none")
    phi = sp.exp(-th * D)
    zero(qxx - sig**2 * (1 - phi**2) / (2 * th))
    zero(qxj - sig**2 * (1 - phi) ** 2 / (2 * th**2))
    zero(qjj - sig**2 / th**2 * (D - 2 * (1 - phi) / th + (1 - phi**2) / (2 * th)))
    for q, lead in ((qxx, D), (qxj, D**2 / 2), (qjj, D**3 / 3)):
        ser = sp.series(q, D, 0, 5).removeO()
        low = sp.expand(ser).coeff(D, sp.degree(lead, D))
        zero(low - sig**2 * sp.LC(lead, D))
        for d in (0.5, 0.05):
            assert float(q.subs({D: d, th: 1, sig: 1})) < float(lead.subs(D, d))

    # 括弧積（一般の b, σ, h）
    b, sg, h = (sp.Function(n)(x) for n in ("b", "sg", "h"))
    V1 = sp.Matrix([sg, 0])
    V0 = sp.Matrix([b - sg * sg.diff(x) / 2, h])
    U1 = bracket(V1, V0)
    zero(U1[1] - sg * h.diff(x))
    U = U1
    Dh = sg * h.diff(x)
    for k in range(2, 5):
        U = bracket(V1, U)
        Dh = sg * Dh.diff(x)
        zero(U[1] - Dh)
        # 最高階の係数は σ^k、ほかは低い階の導関数だけ
        rest = sp.expand(Dh - sg**k * h.diff(x, k))
        assert not rest.has(h.diff(x, k))
    zero(bracket(V1, U1)[1] - sg * (sg.diff(x) * h.diff(x) + sg * h.diff(x, 2)))

    # C2 と B2: h=x^3 は原点で3段目、h=x^2 は2段目
    for f, first in ((x**3, 3), (x**2, 2)):
        vals = [f.diff(x, k).subs(x, 0) for k in range(1, 4)]
        assert next(k for k, val in enumerate(vals, 1) if val != 0) == first

    # 反例: h≡1 では y 成分がすべて 0
    assert all(sp.diff(1, x, k) == 0 for k in (1, 2, 3))

    # ガウス・マルコフ条件の破れ
    inner = sp.integrate(v, (v, 0, u)) + sp.integrate(u, (v, u, t))
    K = sp.integrate(inner, (u, 0, s))
    zero(K - s**2 * (3 * t - s) / 6)
    k = lambda a, c_: K.subs({s: a, t: c_}, simultaneous=True)
    assert k(1, 3) * k(2, 2) == sp.Rational(32, 9)
    assert k(1, 2) * k(2, 3) == sp.Rational(35, 9)

    # C2: Var ∫W^3
    m = 9 * u**2 * v + 6 * u**3
    zero(2 * sp.integrate(sp.integrate(m, (u, 0, v)), (v, 0, t)) - sp.Rational(9, 5) * t**5)
    W1, Z = sp.symbols("W1 Z")
    poly = sp.Poly(sp.expand(W1**3 * (W1 + Z) ** 3), W1, Z)
    dfact = lambda n: 0 if n % 2 else sp.factorial2(n - 1) if n else 1
    mom = sum(cf * dfact(i) * u ** sp.Rational(i, 2) * dfact(j) * (v - u) ** sp.Rational(j, 2)
              for (i, j), cf in poly.terms())
    zero(mom - m)

    # A2
    f = x**2 + y
    Lf = -x * f.diff(x) + f.diff(x, 2) / 2 + x * f.diff(y)
    zero(Lf - (-2 * x**2 + 1 + x))

    # C1: チェビシェフ
    var, a = sp.Rational(1, 16), sp.Rational(1, 2)
    assert 1 - 2 * var / a**2 == sp.Rational(1, 2)

    # 反例（σ=0）: X_s=s, h=max(x-1,0) → Y_2=1/2
    assert sp.integrate(s - 1, (s, 1, 2)) == sp.Rational(1, 2)

    # 命題（滑らかな密度）: L* の定数 σ の形
    p = sp.Function("p")(t, x, y)
    bb, hh = sp.Function("b")(x), sp.Function("h")(x)
    lstar = sig**2 / 2 * p.diff(x, 2) - (bb * p).diff(x) - (hh * p).diff(y)
    P = sig**2 / 2 * p.diff(x, 2) - p.diff(t) - bb * p.diff(x) - hh * p.diff(y) - bb.diff(x) * p
    zero(lstar - p.diff(t) - P)

    # 応用: 隣り合う平均の差の分散 2σ²Δ/3（重みは三角形）
    var_diff = (sp.integrate((u / D) ** 2, (u, 0, D))
                + sp.integrate((1 - u / D) ** 2, (u, 0, D)))
    zero(var_diff - sp.Rational(2, 3) * D)

    # レポーターの分解 δ があっても [V1,V0]_y = σh'
    d = sp.symbols("delta")
    zero(bracket(V1, sp.Matrix([b, h - d * y]))[1] - sg * h.diff(x))

    # 数値実験の台形則: Var Y = Δ^3(1-1/(4M^2))/3
    for M in (1, 2, 7, 256):
        var_tr = sum((D / M) ** 2 * (j + sp.Rational(1, 2)) ** 2 for j in range(M)) * (D / M)
        zero(var_tr - D**3 / 3 * (1 - sp.Rational(1, 4 * M**2)))
    gap = float(sp.Rational(1, 4) ** 3 / (12 * 256**2))
    assert 1.9e-8 < gap < 2.1e-8 and gap < 5.3e-5 / 2000

    # D1: 区間平均のラグ1,2の共分散を2重積分から求め、式と比 e^{-θΔ} を確かめる
    thp, Dp = sp.symbols("thp Dp", positive=True)
    gm = []
    for lag in (1, 2):
        inner = sp.integrate(sp.exp(-thp * (lag * Dp + t - s)), (s, 0, Dp), conds="none")
        gm.append(sig**2 / (2 * thp) * sp.integrate(inner, (t, 0, Dp), conds="none") / Dp**2)
    zero(gm[0] - sig**2 / (2 * thp) * (1 - sp.exp(-thp * Dp)) ** 2 / (thp * Dp) ** 2)
    zero(gm[1] / gm[0] - sp.exp(-thp * Dp))

    print("check_ch04: all asserts passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
