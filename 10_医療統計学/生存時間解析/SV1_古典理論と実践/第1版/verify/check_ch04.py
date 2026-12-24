"""SV1 第4章「ノンパラメトリック推定」の検算。

本文・例題・演習の数値、有限の反例、恒等式を assert で確かめる。不一致なら非0で終わる。
証明の代わりではない。乱数は使わない（被覆確率の実験は sim_ch04.py。ここでは、その結果のファイルと本文の表を照合する）。

使い方: python check_ch04.py
"""
import json
import pathlib
from fractions import Fraction as Fr
from itertools import combinations_with_replacement, product
from math import exp, inf, log, log10, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

NCHECK = 0
Z = 1.96
HERE = pathlib.Path(__file__).resolve().parent
# 式(4.1) のデータ：(時点, イベントなら1)
D = [(2, 1), (3, 1), (3, 1), (4, 0), (5, 1), (5, 0), (8, 1), (10, 0), (11, 1), (14, 0)]


def ok(cond, msg):
    global NCHECK
    NCHECK += 1
    assert cond, msg


def near(a, b, tol, msg):
    ok(abs(a - b) <= tol, f"{msg}: {a} vs {b}")


# ------------------------------------------------------------ 推定量（定義どおり、分数で計算する）
def Y(data, s):
    return sum(x >= s for x, _ in data)


def dc(data, s):
    return sum(x == s and e == 1 for x, e in data), sum(x == s and e == 0 for x, e in data)


def km(data, t, left=False):
    """S^(t)。left=True なら S^(t-)"""
    S = Fr(1)
    for s in sorted({x for x, _ in data}):
        if s < t or (s == t and not left):
            S *= 1 - Fr(dc(data, s)[0], Y(data, s))
    return S


def G(data, t, left=False, wrong=False):
    """G^(t)。wrong=True は分母を Y(s) とした誤った式"""
    g = Fr(1)
    for s in sorted({x for x, _ in data}):
        d, c = dc(data, s)
        if c and (s < t or (s == t and not left)):
            g *= 1 - Fr(c, Y(data, s) - (0 if wrong else d))
    return g


def table(data):
    S, L, v, out = Fr(1), Fr(0), Fr(0), []
    for s in sorted({x for x, e in data if e}):
        n, d = Y(data, s), dc(data, s)[0]
        S, L = S * (1 - Fr(d, n)), L + Fr(d, n)
        v = v + Fr(d, n * (n - d)) if v is not None and n > d else None
        out.append((s, n, d, S, L, v))
    return out


def three(S, sig, z=Z):
    S, l = float(S), log(S)
    return ((S - z * S * sig, S + z * S * sig), (S * exp(-z * sig), S * exp(z * sig)),
            (S ** exp(-z * sig / l), S ** exp(z * sig / l)))


# ------------------------------------------------------------ 本文の計算例
def check_main_table():
    got = table(D)
    want = [(2, 10, 1, Fr(9, 10), .100, .905, .0111), (3, 9, 2, Fr(7, 10), .322, .725, .0429),
            (5, 6, 1, Fr(7, 12), .489, .613, .0762), (8, 4, 1, Fr(7, 16), .739, .478, .1595),
            (11, 2, 1, Fr(7, 32), 1.239, .290, .6595)]
    ok(len(got) == 5, "表4.1の行数")
    for (t, n, d, S, L, v), w in zip(got, want):
        ok((t, n, d, S) == w[:4], f"表4.1 t={t}")
        near(L, w[4], 6e-4, "NA")
        near(exp(-L), w[5], 6e-4, "exp(-NA)")
        near(v, w[6], 6e-5, "グリーンウッドの和")
        ok(exp(-L) >= S, "exp(-NA) >= KM")
    near(float(got[2][3]) * sqrt(got[2][5]), 0.161, 5e-4, "t=5 の標準誤差")


def check_ci_table():
    want = {2: ("0.105", (.714, 1.086), (.732, 1.107), (.473, .985)),
            3: ("0.207", (.416, .984), (.467, 1.050), (.329, .892)),
            5: ("0.276", (.268, .899), (.340, 1.002), (.230, .821)),
            8: ("0.399", (.095, .780), (.200, .957), (.119, .726)),
            11: ("0.812", (-.129, .567), (.045, 1.075), (.013, .587))}
    for t, _, _, S, _, v in table(D):
        s, *cis = want[t]
        ok(f"{sqrt(v):.3f}" == s, f"σ^ t={t}")
        for a, b in zip(three(S, sqrt(v)), cis):
            near(a[0], b[0], 5.1e-4, f"区間の下限 t={t}")
            near(a[1], b[1], 5.1e-4, f"区間の上限 t={t}")
    # 書き間違いの式 S^{exp(±zσ)}（t=2）
    sig = sqrt(1 / 90)
    lo, hi = 0.9 ** exp(Z * sig), 0.9 ** exp(-Z * sig)
    ok(f"{lo:.3f}" == "0.878" and f"{hi:.3f}" == "0.918", f"誤った log-log {lo} {hi}")
    near(1 / abs(log(.9)), 9.5, .05, "1/|log 0.9|")
    # 例題4.1 の付表を使う計算
    near((1.7160 + (1.7333 - 1.7160) * .1), exp(.541), 1e-4, "e^.541 の補間")
    near(log10(5.833) - 1, -.2341, 5e-5, "常用対数")
    tab = lambda x: round(exp(x), 4)  # 0.01 刻み・小数4桁の付表
    ip = lambda x: (lambda a: tab(a) + (tab(a + .01) - tab(a)) * (x - a) / .01)(np.floor(x * 100 + 1e-9) / 100)
    ok((tab(1), tab(1.01), tab(-1.47), tab(-1.48), tab(-.19), tab(-.20)) == (2.7183, 2.7456, .2299, .2276, .8270, .8187), "例題4.1 の付表の値")
    ok((tab(.87), tab(.88), tab(-.53), tab(-.54), tab(-.09), tab(-.10)) == (2.3869, 2.4109, .5886, .5827, .9139, .9048), "A2 の付表の値")
    ok(round(log10(5.83), 4) == .7657 and round(log10(5.84), 4) == .7664 and f"{.7657 + .3 * .0007:.4f}" == "0.7659", "常用対数の補間")
    ok(f"{2.3026 * (.7659 - 1):.4f}" == "-0.5390" and f"{Z * .2760 / .5390:.3f}" == "1.004", "log-log の指数")
    for x, w in ((1.004, "2.729"), (-1.471, "0.230"), (-.1975, "0.821"), (.8785, "2.407"), (-.5370, "0.584"), (-.0927, "0.911")):
        ok(f"{ip(x):.3f}" == w == f"{exp(x):.3f}", f"補間 {x} {ip(x)}")
    near(exp(1.004), 2.729, 6e-4, "e^1.004")
    near(exp(-.5390 * 2.729), .230, 5e-4, "下限")
    near(exp(-.5390 / 2.729), .821, 5e-4, "上限")


def lik(masses, data):
    """分布 {点: 確率}（inf を含む）の尤度"""
    r = Fr(1)
    for x, e in data:
        r *= masses.get(x, Fr(0)) if e else sum((p for s, p in masses.items() if s > x), Fr(0))
    return r


def check_npmle():
    q = {2: Fr(1, 10), 3: Fr(2, 10), 5: Fr(7, 60), 8: Fr(7, 48), 11: Fr(7, 32)}
    ok(sum(q.values()) == 1 - Fr(7, 32), "NPMLE の質量の合計")
    prev = Fr(1)
    for t, _, _, S, _, _ in table(D):
        ok(prev - S == q[t], f"質量 t={t}")
        prev = S
    # 残りをどこに置いても尤度は同じ
    vals = {lik({**q, w: Fr(7, 32)}, D) for w in (15, 100, inf)}
    ok(len(vals) == 1, "残りの置き場所によらない")
    mx = Fr(1)
    for _, n, d, _, _, _ in table(D):
        mx *= Fr(d, n) ** d * (1 - Fr(d, n)) ** (n - d)
    ok(vals == {mx}, "最大値の式")
    area = 2 + .9 + 2 * .7 + 3 * 7 / 12 + 3 * 7 / 16 + 3 * 7 / 32
    near(area, 8.02, 5e-3, "14か月までの面積")
    near(area + 86 * 7 / 32, 26.8, .05, "100か月に置いた平均")
    # 小さなデータで、格子上の分布の全探索と比べる（同時刻・最後が打ち切りの場合を含む）
    for data in ([(1, 1), (2, 0), (3, 1)], [(1, 1), (1, 0), (2, 1), (3, 0)], [(1, 0), (2, 1), (2, 1), (2, 0)]):
        best = Fr(1)
        for _, n, d, _, _, _ in table(data):
            best *= Fr(d, n) ** d * (1 - Fr(d, n)) ** (n - d)
        N, sup, pts = 24, Fr(0), (1, 1.5, 2, 3, inf)
        for cut in combinations_with_replacement(range(N + 1), 4):
            c = (0, *cut, N)
            sup = max(sup, lik({p: Fr(c[i + 1] - c[i], N) for i, p in enumerate(pts)}, data))
        ok(sup <= best, f"格子上の分布は上限を超えない {data}")
        ok(sup >= best * Fr(9, 10), f"格子上でも上限の近くまで届く {data} {float(sup)} {float(best)}")
    # 反例4.5 (H3)：密度をもつ分布では尤度がいくらでも大きくなる（g は率 0.1 の指数分布の密度）
    def L(eps):
        g, Sg = lambda x: .1 * exp(-.1 * x), lambda x: exp(-.1 * x)
        def f(x):
            return .5 * g(x) + (.25 / eps if abs(x - 2) < eps else 0)
        def S(x):
            return .5 * Sg(x) + .5 * min(1, max(0, (2 + eps - x) / (2 * eps)))
        r = 1
        for x, e in D:
            r *= f(x) if e else S(x)
        return r
    ok(L(1e-6) > 900 * L(1e-3) > 0, "尤度は 1/ε の速さで発散する")
    # 反例4.5 (H2)：p(1-p) の最大
    ok(max(Fr(k, 100) * (1 - Fr(k, 100)) for k in range(101)) == Fr(1, 4), "p(1-p)<=1/4")
    # イベントが0件（k=0）：最大値は1で、t_max まで S=1 の分布だけが達成する
    none = [(1, 0), (2, 0)]
    ok(km(none, 2) == 1 and lik({3: Fr(1)}, none) == lik({inf: Fr(1)}, none) == 1, "k=0 の最大値")
    ok(all(lik({p: Fr(1, 10), inf: Fr(9, 10)}, none) < 1 for p in (.5, 1, 1.5, 2)), "k=0：t_max までに確率を置くと小さくなる")
    # 尤度の比の説明：指数分布（率1と2）・t=1 のイベント1件では L は 0/0 だが、密度の比は 1.36
    ok(lik({}, [(1, 1)]) == 0 and f"{exp(-1) / (2 * exp(-2)):.2f}" == "1.36", "連続な分布では L で比べられない")


def check_logbound():
    for x in np.linspace(0, .99, 200):
        r = -log(1 - x) - x
        ok(-1e-15 <= r <= x * x / (2 * (1 - x)) + 1e-15, "式(4.5)")


def check_greenwood():
    """離散分布の T, C（独立）で、ξ の平均・分散・共分散を分数で計算する"""
    pT = {1: Fr(1, 5), 2: Fr(3, 10), 3: Fr(1, 4), 4: Fr(1, 4)}
    pC = {1: Fr(1, 6), 2: Fr(1, 3), 3: Fr(1, 4), 5: Fr(1, 4)}
    u = (1, 2, 3)
    lam = {s: pT[s] / sum(p for t, p in pT.items() if t >= s) for s in u}
    y = {s: sum(p * q for (t, p), (c, q) in product(pT.items(), pC.items()) if min(t, c) >= s) for s in u}
    xi = lambda t, c, s: (1 if t == s and t <= c else 0) - lam[s] * (1 if min(t, c) >= s else 0)
    E = lambda f: sum(p * q * f(t, c) for (t, p), (c, q) in product(pT.items(), pC.items()))
    for s in u:
        ok(E(lambda t, c: xi(t, c, s)) == 0, "E[ξ]=0")
        ok(E(lambda t, c: xi(t, c, s) ** 2) == lam[s] * (1 - lam[s]) * y[s], "Var ξ")
        for r in u:
            if r > s:
                ok(E(lambda t, c: xi(t, c, s) * xi(t, c, r)) == 0, "共分散 0")
    # デルタ法の分散：Σ 1/(1-λ)^2 · λ(1-λ)/y = Σ λ/{(1-λ)y}
    ok(sum(lam[s] * (1 - lam[s]) / y[s] / (1 - lam[s]) ** 2 for s in u)
       == sum(lam[s] / ((1 - lam[s]) * y[s]) for s in u), "v(t)")
    # 割合が確率に一致するデータでは nσ^2 = v
    n = 10 ** 6
    ok(sum(n * (n * y[s] * lam[s]) / (n * y[s] * (n * y[s] - n * y[s] * lam[s])) for s in u)
       == sum(lam[s] / ((1 - lam[s]) * y[s]) for s in u), "nσ^2=v")
    # 反例4.10：2回ずつ入力すると σ^2 が半分になり、S^ は変わらない
    for a, b in zip(table(D), table(D + D)):
        ok(a[3] == b[3] and a[5] == 2 * b[5], "2回入力")
    near(1 / sqrt(2), .71, .005, "0.71倍")
    # 打ち切りなしの v(t)=1/S-1（率1の指数分布、t=0.7）
    near(quad(lambda s: exp(s), 0, .7)[0], exp(.7) - 1, 1e-10, "打ち切りなしの v")


def check_median():
    inplain = {t: three(S, sqrt(v))[0][0] <= .5 <= three(S, sqrt(v))[0][1] for t, _, _, S, _, v in table(D)}
    inloglog = {t: three(S, sqrt(v))[2][0] <= .5 <= three(S, sqrt(v))[2][1] for t, _, _, S, _, v in table(D)}
    ok(inplain == {2: False, 3: True, 5: True, 8: True, 11: True}, "plain の列")
    ok(all(inloglog.values()), "log-log の列")
    ok(min(t for t, _, _, S, _, _ in table(D) if S <= Fr(1, 2)) == 8, "中央値の推定値")


def ou_stay(c, L, m=400):
    """定常 OU 過程（共分散 e^{-|s|}）が長さ L の間 [-c,c] にとどまる確率。生成作用素を差分で近似する"""
    x = np.linspace(-c, c, m + 2)[1:-1]
    h = x[1] - x[0]
    w, e = np.exp(-x * x / 2), np.exp(-(np.r_[x - h / 2, x[-1] + h / 2]) ** 2 / 2)
    A = np.diag(-(e[:-1] + e[1:]) / w / h ** 2)
    o = e[1:-1] / np.sqrt(w[:-1] * w[1:]) / h ** 2
    i = np.arange(m - 1)
    A[i, i + 1] = A[i + 1, i] = o
    lam, U = np.linalg.eigh(A)
    a = U.T @ (np.sqrt(w * h / sqrt(2 * pi)))
    return float((a * a * np.exp(lam * L)).sum())


def check_band():
    ks = lambda c: 1 - 2 * sum((-1) ** (k - 1) * exp(-2 * k * k * c * c) for k in range(1, 60))
    near(brentq(lambda c: ks(c) - .95, .5, 3), 1.358, 5e-4, "c_HW")
    # B0(u)/sqrt(u(1-u)) は時間 (1/2)log{u/(1-u)} の定常 OU 過程
    L = .5 * log(.9 * .9 / (.1 * .1))
    c = [brentq(lambda c: ou_stay(c, L, m) - .95, 2, 4) for m in (200, 400)]
    near(c[0], c[1], 1e-3, "差分の刻みによらない")
    near(c[1], 3.05, 5e-3, "c_EP")
    near(3.05 / 1.96, 1.56, 5e-3, "等精度の帯と各時点の区間の比")
    S, v = 7 / 12, float(table(D)[2][5])
    near(10 * v, .762, 5e-4, "nσ^2")
    hw = 1.358 / sqrt(10) * (1 + 10 * v) * S
    near(hw, .441, 6e-4, "HW 帯の幅")
    near(Z * S * sqrt(v), .316, 5e-4, "各時点の区間の幅")
    near(hw / (Z * S * sqrt(v)), 1.4, .01, "幅の比")
    # 打ち切りがなければ S^(1+nσ^2)=1
    for t, _, _, S, _, v in table([(x, 1) for x in (1, 2, 2, 4, 7)])[:-1]:
        ok(S * (1 + 5 * v) == 1, "打ち切りなしの帯の幅は一定")
    # K, 1-K, K/(1-K)
    for q in (Fr(1, 3), Fr(5, 2)):
        K = q / (1 + q)
        ok(1 - K == 1 / (1 + q) and K / (1 - K) == q, "K の変換")


def lt_km(data, t, t0=0):
    S, sizes = Fr(1), {}
    for s in sorted({x for _, x, e in data if e and t0 < x <= t}):
        n = sum(l < s <= x for l, x, _ in data)
        d = sum(x == s and e for _, x, e in data)
        sizes[s] = n
        S *= 1 - Fr(d, n)
    return S, sizes


def check_left_truncation():
    five = [(0, 1, 1), (2, 5, 1), (3, 6, 1), (2, 7, 1), (2.5, 9, 0)]
    S, sizes = lt_km(five, 9)
    ok(S == 0 and sizes == {1: 1, 5: 4, 6: 3, 7: 2}, "図4.4 のリスク集合")
    ok([lt_km(five, t, 2)[0] for t in (5, 6, 7)] == [Fr(3, 4), Fr(1, 2), Fr(1, 4)], "反例4.17")
    ok(not any(l < s <= x for l, x, _ in five for s in (1.2, 1.5, 2)), "1年から2年は空")
    # 反例4.17 (H2)：違う S(2)/S(1) から同じ観測の分布が出る
    def obs(pT, p2):
        out = {}
        for (t, p), (l, c, q) in product(pT.items(), ((0, 1, 1 - p2), (2, inf, p2))):
            if t > l:
                k = (l, min(t, c), t <= c)
                out[k] = out.get(k, 0) + p * q
        tot = sum(out.values())
        return {k: w / tot for k, w in out.items()}
    a = obs({1: Fr(1, 4), 2: Fr(1, 4), 3: Fr(1, 4), 4: Fr(1, 4)}, Fr(1, 2))
    b = obs({1: Fr(1, 4), 2: Fr(1, 2), 3: Fr(1, 8), 4: Fr(1, 8)}, Fr(2, 3))
    ok(a == b and sum(w for k, w in a.items() if k[0] == 2) == Fr(1, 3), "反例4.17 (H2) 観測の分布が同じ")
    ok(not any(l < s <= x for l, x, _ in a for s in (1.5, 2)), "反例4.17 (H2) y*=0")
    # 命題4.16：T と (L,C) が独立、L と C は従属な離散分布で厳密に
    pT = {1: Fr(1, 4), 2: Fr(1, 4), 3: Fr(1, 4), 4: Fr(1, 4)}
    pLC = {(0, 2): Fr(1, 4), (0, 5): Fr(1, 4), (1, 3): Fr(1, 4), (2, 6): Fr(1, 4)}
    joint = [(t, l, c, p * q) for (t, p), ((l, c), q) in product(pT.items(), pLC.items()) if t > l]
    pin = sum(j[3] for j in joint)
    ST = lambda t: sum(p for s, p in pT.items() if s > t)
    for t0 in (0, 1, 2):
        prod, haz, true = Fr(1), Fr(0), Fr(0)
        for s in range(t0 + 1, 4):
            y = sum(p for t, l, c, p in joint if l < s <= min(t, c)) / pin
            f = sum(p for t, l, c, p in joint if t == s and t <= c) / pin
            q = sum(p for (l, c), p in pLC.items() if l < s <= c)
            ok(y == ST(s - 1) * q / pin and f == q * pT[s] / pin, "y*, F1* の式")
            prod, haz, true = prod * (1 - f / y), haz + f / y, true + pT[s] / ST(s - 1)
            ok(prod == ST(s) / ST(t0) and haz == true, "S(t)/S(t0)")


def check_ipcw():
    # 全列挙：時点 1..3、n=1..5 のすべてのデータ（同時刻を含む）で (1)(2) が恒等式
    cells = [(t, e) for t in (1, 2, 3) for e in (0, 1)]
    count = 0
    for n in range(1, 6):
        for data in combinations_with_replacement(cells, n):
            tm = max(x for x, _ in data)
            for t in (1, 2, 3):
                if t <= tm:
                    ok(km(data, t, True) * G(data, t, True) == Fr(Y(data, t), n), f"(1) {data}")
                    ok(1 - km(data, t) == sum(Fr(1) / G(data, x, True) for x, e in data if e and x <= t) / n, f"(2) {data}")
            count += 1
    ok(count == 461, f"データの個数 {count}")
    # 例4.19・反例4.20
    w = [1 / G(D, x, True) for x, e in D if e]
    ok(w == [1, 1, 1, Fr(7, 6), Fr(35, 24), Fr(35, 16)], "重み")
    ok(sum(w[:5]) == Fr(45, 8) and 1 - sum(w[:5]) / 10 == Fr(7, 16), "8か月まで")
    ok(10 - sum(w) == Fr(35, 16) == 10 * km(D, 14), "重みの残り")
    ww = [1 / G(D, x, True, wrong=True) for x, e in D if e]
    ok(ww[4] == Fr(7, 5) and sum(ww[:5]) == Fr(167, 30), "誤った分母")
    near(sum(ww[:5]) / 10, .5567, 5e-5, "0.5567")
    ok(1 / G(D, 5) == Fr(35, 24), "G^(5) を使った重み")
    # (3)：離散分布で厳密に
    pT, pC = {1: Fr(1, 2), 2: Fr(1, 4), 3: Fr(1, 4)}, {1: Fr(1, 3), 2: Fr(1, 3), 4: Fr(1, 3)}
    Gl = lambda s: sum(p for c, p in pC.items() if c >= s)
    for t in (1, 2, 3):
        ok(sum(p * q / Gl(a) for (a, p), (c, q) in product(pT.items(), pC.items()) if a <= c and a <= t)
           == sum(p for a, p in pT.items() if a <= t), "期待値の式")
    # 反例4.20 (H1)：Z を区別しない G を重みにした期待値
    g = lambda s: .5 * (1 + exp(-.3 * s))
    e = quad(lambda s: (.05 * exp(-.1 * s) + .2 * exp(-.7 * s)) / g(s), 0, 5)[0]
    near(e, .587, 5e-4, "真の G を重みにした期待値")
    near(1 - .5 * (exp(-.5) + exp(-2)), .629, 5e-4, "真の値")
    # 反例4.20 (H2)：C=1。P(T>1) を保って T の分布を変えても観測の分布は同じで、1-S(2) は違う。1/G の重みは P(T<=1) を返す
    def ob(pT):
        out = {}
        for t, p in pT.items():
            k = (min(t, 1), t <= 1)
            out[k] = out.get(k, 0) + p
        return out
    p1, p2 = {1: Fr(1, 2), 2: Fr(1, 2)}, {1: Fr(1, 2), 3: Fr(1, 2)}
    ok(ob(p1) == ob(p2) and ob(p1)[1, True] == Fr(1, 2), "観測の分布は同じ")
    ok(sum(p for t, p in p1.items() if t <= 2) == 1 and sum(p for t, p in p2.items() if t <= 2) == Fr(1, 2), "1-S(2) は違う")


def check_sim_table():
    """本文の表4.3・本文中の数と、保存した実験結果の照合"""
    res = {(r["dist"], r["cens"], r["n"]): r for r in json.loads((HERE / "sim_ch04_result.json").read_text(encoding="utf-8"))}
    want = {(.2, 30): [(.95, .889, .857, .972), (1.00, .932, .940, .950), (.82, .988, .936, .974)],
            (.2, 100): [(1.00, .929, .929, .957), (1.00, .944, .945, .950), (1.00, .922, .957, .956)],
            (.5, 30): [(.95, .942, .901, .961), (1.00, .924, .937, .949), (.26, .881, .696, .830)],
            (.5, 100): [(1.00, .919, .920, .959), (1.00, .945, .948, .951), (.63, .948, .868, .919)]}
    for (p, n), rows in want.items():
        r = res["E", p, n]
        for k, row in enumerate(rows):
            near(r["valid"][k], row[0], 5.01e-3, f"可 {p},{n},{k}")
            for j in range(3):
                near(r["coverage"][k][j], row[j + 1], 5.01e-4, f"被覆 {p},{n},{k},{j}")
    big = [c for d in "EW" for p in (.2, .5) for c in res[d, p, 1000]["coverage"][1]]
    ok(len(big) == 12 and f"{min(big):.3f}" == "0.949" and f"{max(big):.3f}" == "0.952", f"n=1000 {min(big)} {max(big)}")
    wp = [res["W", p, 30]["coverage"][1] for p in (.2, .5)]
    ok(sorted(f"{a[0]:.3f}" for a in wp) == ["0.920", "0.934"], f"ワイブル plain {wp}")
    ok(sorted(f"{a[2]:.3f}" for a in wp) == ["0.949", "0.953"], f"ワイブル log-log {wp}")
    near(.82 * .988, .81, 5e-3, "失敗と数えた場合")
    near(sqrt(.95 * .05 / 20000), .0015, 5e-5, "MCSE")


# ------------------------------------------------------------ 演習
def check_A():
    a1 = [(1, 1), (2, 1), (2, 0), (4, 1), (4, 1), (6, 0), (7, 1), (9, 1)]
    T = table(a1)
    ok([(r[0], r[1], r[2]) for r in T] == [(1, 8, 1), (2, 7, 1), (4, 5, 2), (7, 2, 1), (9, 1, 1)], "A1 表")
    ok([r[3] for r in T] == [Fr(7, 8), Fr(3, 4), Fr(9, 20), Fr(9, 40), 0], "A1 推定値")
    ok(T[2][5] == Fr(7, 40), "A1 σ^2=0.175")
    near(.45 * sqrt(.175), .188, 5e-4, "A1 標準誤差")
    ok(T[4][5] is None and km(a1[:-1] + [(9, 0)], 9) == Fr(9, 40), "A1 (3)(4)")
    for g, w in zip(three(.8, .1), ((.643, .957), (.658, .973), (.584, .911))):
        near(g[0], w[0], 5.1e-4, "A2")
        near(g[1], w[1], 5.1e-4, "A2")
    near(1 / 1.196, .836, 5e-4, "A2 (2)")
    a3 = [(1, 1), (2, 0), (3, 1), (3, 0), (5, 1)]
    w = [1 / G(a3, x, True) for x, e in a3 if e]
    ok(w == [1, Fr(4, 3), Fr(8, 3)], "A3 重み")
    ok(sum(w[:2]) / 5 == Fr(7, 15) == 1 - km(a3, 3) and sum(w) / 5 == 1 == 1 - km(a3, 5), "A3 (2)")
    ok(sum(1 / G(a3, x, True, wrong=True) for x, e in a3 if e) / 5 == Fr(13, 15), "A3 (3)")
    a4 = [(0, 3, 1), (0, 7, 1), (1, 5, 0), (2, 5, 1), (4, 8, 1), (4, 9, 0)]
    ok([lt_km(a4, t)[0] for t in (3, 5, 7, 8)] == [Fr(3, 4), Fr(3, 5), Fr(2, 5), Fr(1, 5)], "A4 (1)")
    ok(lt_km(a4, 8)[1] == {3: 4, 5: 5, 7: 3, 8: 2}, "A4 リスク集合")
    b4 = [(0, x, e) for _, x, e in a4]
    ok([lt_km(b4, t)[0] for t in (3, 5, 7, 8)] == [Fr(5, 6), Fr(2, 3), Fr(4, 9), Fr(2, 9)], "A4 (2)")
    c4 = [(1, 3, 1), (1, 7, 1)] + a4[2:]
    ok(lt_km(c4, 8) == lt_km(a4, 8), "A4 (3) 値は同じ")


def check_B1():
    """不等式と等号条件を、時点 1..4・n<=5 の全データで確かめる"""
    cells = [(t, e) for t in (1, 2, 3, 4) for e in (0, 1)]
    neq = 0
    for n in range(1, 6):
        for data in combinations_with_replacement(cells, n):
            for t, _, _, S, _, v in table(data):
                if S > 0:
                    eq = not any(e == 0 and x < t for x, e in data)
                    lhs, rhs = S * S * v, S * (1 - S) / n
                    ok(lhs >= rhs and (lhs == rhs) == eq, f"B1 {data} t={t}")
                    neq += not eq
    ok(neq > 100, "等号でない場合も十分ある")
    S, v = 7 / 16, 1 / 90 + 2 / 63 + 1 / 30 + 1 / 12
    near(sqrt(v), .3994, 5e-5, "B1 σ^")
    near(S * sqrt(v), .175, 5e-4, "B1 グリーンウッド")
    near(sqrt(S * (1 - S) / 10), .157, 5e-4, "B1 二項")


def check_B2():
    tb = {1: (40, 2), 3: (37, 3), 4: (33, 3), 6: (29, 4), 7: (24, 2), 9: (21, 3), 10: (17, 2), 12: (14, 3), 15: (10, 2), 18: (7, 2), 22: (4, 1)}
    Sw = (".950", ".873", ".794", ".684", ".627", ".538", ".474", ".373", ".298", ".213", ".160")
    sw = (".036", ".061", ".082", ".111", ".127", ".155", ".178", ".226", ".276", ".365", ".466")
    ns = [n for n, _ in tb.values()]
    ds = [d for _, d in tb.values()]
    ok(ns[0] == 40 and all(a - d >= b for a, d, b in zip(ns, ds, ns[1:])), "B2 の表は実現できる")
    S = v = None
    S, v, inn = 1.0, 0.0, []
    B = {}
    for (t, (n, d)), a, b in zip(tb.items(), Sw, sw):
        S, v = S * (1 - d / n), v + d / (n * (n - d))
        ok(f"{S:.3f}"[1:] == a and f"{sqrt(v):.3f}"[1:] == b, f"B2 表 t={t} {S} {sqrt(v)}")
        u = -log(S)
        B[t] = u * abs(log(u / log(2))) / sqrt(v)
        lo, hi = three(S, sqrt(v))[2]
        ok((lo <= .5 <= hi) == (B[t] <= 1.96), "B2 同値")
        if lo <= .5 <= hi:
            inn.append(t)
    ok(inn == [7, 9, 10, 12], f"B2 区間 [7,15) {inn}")
    for t, u, l, b in ((6, .3797, -.602, 2.06), (7, .4667, -.395, 1.45), (12, .9862, .353, 1.54), (15, 1.2107, .558, 2.45)):
        Sr, sr = float("0" + Sw[list(tb).index(t)]), float("0" + sw[list(tb).index(t)])
        near(-log(Sr), u, 1.5e-4, "B2 u")
        near(log(-log(Sr) / log(2)), l, 5.1e-4, "B2 log(u/u0)（表の値から）")
        near(u * abs(l) / sr, b, 5.1e-3, "B2 B（表の値から）")
    for x, l10 in ((6.84, .8351), (6.27, .7973), (3.73, .5717), (2.98, .4742), (3.797, .5794), (6.931, .8408), (9.5, .9777)):
        near(log(x) / log(10), l10, 6e-5, f"B2・B4 で引く常用対数 {x}")
    ok(all(B[t] >= 3 for t in (1, 3, 4, 18, 22)) and B[9] < 1 and B[10] < 1, "B2 ほかの時点")


def check_B345():
    b3 = [(2, 1), (3, 0), (5, 1), (6, 0)]
    ok(lik({2: Fr(1, 4), 5: Fr(3, 8), 9: Fr(3, 8)}, b3) == Fr(27, 1024), "B3 最大値")
    ok(Fr(2, 4) + Fr(15, 8) + Fr(18, 8) == Fr(37, 8) and float(Fr(37, 8)) == 4.625, "B3 E[T∧6]")
    ok(Fr(19, 8) + Fr(30, 8) == Fr(49, 8) and float(Fr(49, 8)) == 6.125, "B3 上端")
    ok(lik({2: Fr(1, 4), 5: Fr(3, 8), 6: Fr(3, 8)}, b3) == 0, "B3 T<=6 で尤度0")
    # B4：n=1（λ=.7, ρ=.4, t=1.3）
    l, r, t = .7, .4, 1.3
    a = 1 - quad(lambda s: l * exp(-(l + r) * s), 0, t)[0]
    near(a, (r + l * exp(-(l + r) * t)) / (l + r), 1e-10, "B4 (1)")
    ok(a > exp(-l * t) > exp(-(l + r) * t), "B4 大小")
    near(.95 ** 30, .21, 5e-3, "B4 (3)")
    near(30 * -.0223, -.669, 1e-9, "B4 指数")
    near(10 ** .331, 2.14, 5e-3, "B4 付表")
    near(.95 ** 200, 3.5e-5, 5e-7, "B4 n=200")
    # B4 (2)：離散の格子で n=2 の上界（時点が重ならない場合だけ数える代わりに、式を直接確かめる）
    # E[Sa-Sb] = P(全員 t 以前に終了)×(最後の値の平均) <= {1-S G}^2 を数値積分で確かめる
    f1, h1 = (lambda s: l * exp(-(l + r) * s)), (lambda s: r * exp(-(l + r) * s))
    diff = 0
    for first, fac in ((f1, .5), (h1, 1.0)):  # 1人目（早いほう）がイベントなら S^=1/2、打ち切りなら 1。2人目は打ち切り
        diff += 2 * fac * quad(lambda s: h1(s) * quad(first, 0, s)[0], 0, t)[0]
    ok(0 < diff <= (1 - exp(-(l + r) * t)) ** 2, "B4 (2) n=2")
    # B5
    near(.5 * (1 - exp(-.5)) + .5 * 4 / 7 * (1 - exp(-3.5)), .474, 5e-4, "B5 重みなし")
    near(.5 * (1 - .6065) + .5 * (1 - .1353), .629, 5e-4, "B5 真の値")
    y = lambda s: .5 * exp(-.1 * s) + .5 * exp(-.7 * s)
    f = lambda s: .05 * exp(-.1 * s) + .2 * exp(-.7 * s)
    near(1 - exp(-quad(lambda s: f(s) / y(s), 0, 5)[0]), .561, 5e-4, "B5 KM の極限")
    near(.5 * quad(lambda s: .4 * exp(-.7 * s) / exp(-.3 * s), 0, 5)[0] + .5 * (1 - exp(-.5)),
         .5 * (1 - exp(-.5)) + .5 * (1 - exp(-2)), 1e-10, "B5 (1) の式")
    # B5 (3)：Z=1 の残りの確率 e^{-1.2}>0 を4年に置くか6年に置くかで P(T<=5) が変わる
    lo = .5 * (1 - exp(-.5)) + .5 * (1 - exp(-1.2))
    ok(f"{lo:.3f}" == "0.546" and f"{lo + .5 * exp(-1.2):.3f}" == "0.697", "B5 (3) の範囲")


def check_C1():
    """自己無撞着方程式：S^ が解であることと、前向きの漸化で得られる解が S^ に限ること"""
    cells = [(t, e) for t in (1, 2, 3) for e in (0, 1)]
    for n in range(1, 6):
        for data in combinations_with_replacement(cells, n):
            tm = max(x for x, _ in data)
            grid = [t for t in (Fr(1, 2), 1, Fr(3, 2), 2, Fr(5, 2), 3) if t <= tm]
            for t in grid:
                rhs = sum(x > t for x, _ in data) + sum(km(data, t) / km(data, x) for x, e in data if not e and x <= t)
                ok(n * km(data, t) == rhs, f"C1 (2) {data} t={t}")
            # 式だけから H を順に解く
            A, H = Fr(0), {}
            for s in sorted({x for x, _ in data}):
                d, c = dc(data, s)
                ok(n - A > 0, "C1 n-A(s-)>0")
                H[s] = Fr(Y(data, s) - d) / (n - A)
                if c:
                    A += c / H[s]
                ok(H[s] == km(data, s), "C1 (3)")
            if dc(data, tm)[1]:
                ok(n - A == 0 and H[tm] > 0, "C1 (4)")
    # C1 (1) の注意：定義3.4 の独立打ち切りでも、打ち切られた人の条件付き生存確率は S(t)/S(c) と限らない
    P = [(3, 1), (4, 2), (3, inf), (4, inf)]
    for s in (3, 4):
        r = [t for t, c in P if min(t, c) >= s]
        w = [t for t, _ in P if t >= s]
        ok(Fr(r.count(s), len(r)) == Fr(w.count(s), len(w)) == (Fr(1, 2) if s == 3 else 1), "観察中のハザード=全体のハザード")
    ok([t > 3 for t, c in P if c == 1] == [False] and Fr(sum(t > 3 for t, _ in P), 4) == Fr(1, 2), "0 と 1/2")


def check_C2():
    data = [(0, 1), (2, 4), (3, 5), (2, 6)]

    def L(h):  # h: 時点 1,4,5,6 のハザード
        ts, S, mass = (1, 4, 5, 6), 1, {}
        surv = {}
        for t, x in zip(ts, h):
            mass[t] = S * x
            S *= 1 - x
            surv[t] = S
        Sf = lambda l: 1 if l < 1 else surv[max(t for t in ts if t <= l)]
        r = 1
        for l, t in data:
            r *= mass[t] / Sf(l)
        return r
    e = Fr(1, 1000)
    ok(L((1 - e, Fr(1, 3), Fr(1, 2), Fr(1))) == (1 - e) / 27, "C2 (1-ε)/27")
    g = [Fr(k, 12) for k in range(1, 13)]
    ok(max(L(h) for h in product(g[:-1], g, g, g) if h[1] < 1 and h[2] < 1) < Fr(1, 27), "C2 上限に届かない")
    dd = [(l, t, 1) for l, t in data]
    ok(lt_km(dd, 6)[1] == {1: 1, 4: 3, 5: 2, 6: 1}, "C2 n_j")
    ok([lt_km(dd, t, 2)[0] for t in (4, 5, 6)] == [Fr(2, 3), Fr(1, 3), 0] and lt_km(dd, 1)[0] == 0, "C2 (4)")


def check_C3():
    l, r, t = .3, .2, 2.5
    V = exp(-2 * l * t) * quad(lambda s: l / exp(-(l + r) * s), 0, t)[0]
    near(V, exp(-2 * l * t) * l * (exp((l + r) * t) - 1) / (l + r), 1e-10, "C3 V")
    VE = t * t * exp(-2 * l * t) * l * (l + r)
    x = (l + r) * t
    near(VE / V, x * x / (exp(x) - 1), 1e-10, "C3 比")
    # δ-λT~ の分散 p
    p = l / (l + r)
    ET2 = 2 / (l + r) ** 2
    near(p + l * l * ET2 - 2 * l * p / (l + r), p, 1e-12, "C3 分散")
    m = minimize_scalar(lambda x: -x * x / (exp(x) - 1), bounds=(.5, 4), method="bounded", options={"xatol": 1e-10})
    root = brentq(lambda x: x - 2 * (1 - exp(-x)), .5, 4)
    near(m.x, root, 1e-5, "C3 最大点")
    near(root, 1.594, 5e-4, "C3 1.594")
    near(-m.fun, .648, 5e-4, "C3 0.648")
    for x in np.linspace(.01, 20, 400):
        ok(x * x / (exp(x) - 1) < 1, "C3 比<1")
        hh = 1e-5
        dnum = ((x + hh) ** 2 / (exp(x + hh) - 1) - (x - hh) ** 2 / (exp(x - hh) - 1)) / (2 * hh)
        near(dnum, x * exp(x) * (2 * (1 - exp(-x)) - x) / (exp(x) - 1) ** 2, 1e-5, "C3 微分")
    for c in (.6, .8, 1.0):
        near(c / quad(lambda s: 1 - s, 0, c)[0], 2 / (2 - c), 1e-10, "C3 (4)")
    near(exp(-1), .368, 5e-4, "C3 0.368")


def main():
    fs = [check_main_table, check_ci_table, check_npmle, check_logbound, check_greenwood, check_median, check_band,
          check_left_truncation, check_ipcw, check_sim_table, check_A, check_B1, check_B2, check_B345,
          check_C1, check_C2, check_C3]
    for f in fs:
        before = NCHECK
        f()
        print(f"{f.__name__:24s} {NCHECK - before:6d} 件")
    print(f"すべて一致（{NCHECK} 件）")


if __name__ == "__main__":
    main()
