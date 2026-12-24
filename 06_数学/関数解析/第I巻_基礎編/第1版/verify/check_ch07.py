"""第7章（弱収束・弱*収束・回帰性）の本文と演習の解答の検算。

使い方:
    PYTHONIOENCODING=utf-8 python check_ch07.py          # 検算（不一致なら非0で終了）
    PYTHONIOENCODING=utf-8 python check_ch07.py --rows   # 本文の表7.2と演習D1の表の行を表示

乱数は使わない（浮動小数点の一様凸性の不等式も、決まった格子点で調べる）。
有限個の n での計算は、極限の主張の証明ではない。証明は本文にある。
"""
import re
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import fresnel, iv

TEX = Path(__file__).resolve().parents[1] / "parts"
BODY = (TEX / "ch07.tex").read_text(encoding="utf-8")
ANS = (TEX / "ch07_ans.tex").read_text(encoding="utf-8")
PI = np.pi


def ok(name: str) -> None:
    print(f"ok  {name}")


def close(a, b, tol=1e-10):
    assert abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


# ---------- 表7.2：R_n(g) = ∫ sin(nx) g と Q_n(g) = ∫ sin^2(nx) g - (1/2)∫ g ----------
def ind_err(n):
    return (1 - np.cos(n)) / n, -np.sin(2 * n) / (4 * n)


def sing_err(n):
    """g = x^{-1/2}。x=t^2 とおくと ∫ sin(nx)x^{-1/2} = 2∫_0^{√2π} sin(n t^2) dt。"""
    s, _ = fresnel(2 * np.sqrt(n))
    _, c2 = fresnel(2 * np.sqrt(2 * n))
    return 2 * np.sqrt(PI / (2 * n)) * s, -np.sqrt(PI / (4 * n)) * c2


def smooth_err(n):
    """g = e^{cos(x-1)}。∫ e^{cos t} cos(kt) dt = 2π I_k(1)（I_k は変形ベッセル関数）。"""
    return 2 * PI * iv(n, 1) * np.sin(n), -PI * iv(2 * n, 1) * np.cos(2 * n)


def sci(v):
    if abs(v) < 1e-300:
        return r"\multicolumn{1}{c}{$\abs{\cdot}<10^{-300}$}"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0**e
    if abs(round(m, 1)) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


NS = (4, 16, 64, 256)


def num_rows():
    out = []
    for n in NS:
        v = [*ind_err(n), *sing_err(n), *smooth_err(n)]
        out.append(f"{n} & " + " & ".join(sci(x) for x in v) + r" \\")
    return out


def check_num():
    for n in (1, 4, 16):  # 公式を、数値積分と比べる
        lim = 60 * n + 200
        i, j = ind_err(n)
        close(quad(lambda x: np.sin(n * x), 0, 1, limit=lim)[0], i)
        close(quad(lambda x: np.sin(n * x) ** 2, 0, 1, limit=lim)[0] - 0.5, j)
        i, j = sing_err(n)
        up = np.sqrt(2 * PI)
        close(quad(lambda t: 2 * np.sin(n * t * t), 0, up, limit=lim)[0], i, 1e-8)
        close(quad(lambda t: 2 * np.sin(n * t * t) ** 2 - 1, 0, up, limit=lim)[0], j, 1e-8)
        i, j = smooth_err(n)
        g = lambda x: np.exp(np.cos(x - 1))
        close(quad(lambda x: np.sin(n * x) * g(x), 0, 2 * PI, limit=lim)[0], i, 1e-9)
        close(quad(lambda x: (np.sin(n * x) ** 2 - 0.5) * g(x), 0, 2 * PI, limit=lim)[0], j, 1e-9)
    for n in NS:  # 本文の評価 2T||f||/n
        i, j = ind_err(n)
        assert abs(i) <= 4 * PI / n and abs(j) <= 2 * PI / n
        close(sing_err(n)[0] / np.sqrt(PI / (2 * n)), 1, 0.2)
    r = sing_err(256)[0] / sing_err(64)[0]
    assert 0.48 < r < 0.54
    for row in num_rows():
        assert row in BODY, ("表7.2の行が本文と違う", row)
    ok("表7.2の公式（数値積分と比較）と、表の全行")

    for n in (3, 10, 50):  # g を n とともに動かすと pi のまま
        close(quad(lambda x: np.sin(n * x) ** 2, 0, 2 * PI, limit=500)[0], PI, 1e-9)
    for n in (5, 12):  # 格子の和：M が 2n を割り切るときだけ 0
        for M in range(1, 4 * n + 3):
            x = 2 * PI * np.arange(M) / M
            s = 2 * PI / M * np.sum(np.sin(n * x) ** 2)
            close(s, 0.0 if (2 * n) % M == 0 else PI, 1e-10)
    ok("失敗する条件（g=sin nx、格子点の和）")


# ---------- 有限の例・反例 ----------
def check_seq():
    for p in (1.5, 2.0, 3.0, 7.0):  # 演習A5(1)
        for N in (3, 10, 100):
            close(np.sum(np.full(N, 1 / N) ** p) ** (1 / p), N ** (1 / p - 1))
    for n in (3, 10, 1000):
        close(np.linalg.norm(np.full(n, n**-0.5)), 1)
        x = np.zeros(n + 1)
        x[0] = 1
        x[n] = 1 / n
        close(np.linalg.norm(x), np.sqrt(1 + 1 / n**2))
    # 演習B2(3)：山の和は 2 以下、x=2^{-i} で 2-2^{1-i}
    N = 12
    xs = [Fr(k, 2**15) for k in range(2**15 + 1)]
    f = lambda m, x: max(Fr(0), 1 - abs(m * x - 1))
    assert max(sum(f(2**j, x) for j in range(1, N + 1)) for x in xs[:: 7] + xs[-9:]) <= 2
    for i in range(2, N + 1):
        assert sum(f(2**j, Fr(1, 2**i)) for j in range(1, N + 1)) == 2 - Fr(2, 2**i)
    # 演習B3(3)：s_n/(1-2^{-n}) は拘束を満たす
    for n in (1, 5, 20):
        c = 1 / (1 - Fr(1, 2**n))
        assert sum(Fr(1, 2**k) * c for k in range(1, n + 1)) == 1
    # 演習C4(3)
    for k in range(0, 12):
        N = 2 ** (k + 1) - 1
        cnt = [0] * (k + 1)
        for n in range(1, N + 1):
            cnt[n.bit_length() - 1] += 1
        assert cnt == [2**j for j in range(k + 1)] and Fr(cnt[-1], N) > Fr(1, 2)
    ok("数列の例（演習A5、B2、B3、C4、本文の l^2 の列）")


def check_fun():
    close(quad(lambda x: 1 / (2 + np.sin(x)), 0, 2 * PI)[0], 2 * PI / np.sqrt(3))
    close(quad(lambda x: (2 + np.sin(x)) ** 2, 0, 2 * PI)[0] / (2 * PI), 4.5)
    for n in (1, 3, 8):
        pts = [k * PI / n for k in range(2 * n + 1)]
        s = sum(quad(lambda x: abs(np.sin(n * x)), a, b)[0] for a, b in zip(pts, pts[1:]))
        close(s, 4)
        close(quad(lambda x: 1 + np.sin(n * x), 0, 2 * PI, limit=200)[0], 2 * PI)
        close(s / (2 * PI), 2 / PI)  # 演習B7(4)
        # 演習C5：三角波 y_n の ∫y^2 = 1/(12 n^2)
        y = lambda x: (lambda t: min(t, 1 - t) / n)((n * x) % 1.0)
        pts = [k / (2 * n) for k in range(2 * n + 1)]
        close(sum(quad(lambda x: y(x) ** 2, a, b)[0] for a, b in zip(pts, pts[1:])), 1 / (12 * n * n))
    # 複素数値の振動 f=e^{ix}：f^2 の平均は m^2=0 に等しいが、|f|^2 の平均は 1。差の式は |f|^2 で成り立つ
    t = 2 * PI * np.arange(64) / 64
    f = np.exp(1j * t)
    assert abs(f.mean()) < 1e-14 and abs((f**2).mean()) < 1e-14
    for f in (f, 0.3 - 0.2j + np.exp(1j * t) + 0.5 * np.cos(3 * t)):
        close((abs(f) ** 2).mean() - abs(f.mean()) ** 2, (abs(f - f.mean()) ** 2).mean())
    # L^∞(0,1) の min(1,nx)：∫ f_n g → ∫ g（g=x^{-1/2}。差は (4/3)n^{-1/2}）
    for n in (4, 100, 2500):
        v = quad(lambda s: 2 * (1 - n * s * s), 0, n**-0.5)[0]  # x=s^2 とおいた ∫(1-f_n)x^{-1/2}
        close(v, 4 / 3 / np.sqrt(n))
    # 集中：||n^{1/p} eta(nx)||_p は一定、∫u_n g の上からの評価（eta は三角形、g=1/(1+x^2) を使う）
    eta = lambda x: max(0.0, 1 - abs(x))
    for p in (1.5, 2.0, 4.0):
        for n in (1, 4, 32):
            nrm = quad(lambda x: (n ** (1 / p) * eta(n * x)) ** p, -1 / n, 1 / n, points=[0])[0]
            close(nrm, 2 / (p + 1), 1e-9)
            v = quad(lambda x: n ** (1 / p) * eta(n * x) / (1 + x * x), -1 / n, 1 / n, points=[0])[0]
            assert 0 < v <= n ** (1 / p - 1) * 1.0 + 1e-12
    ok("関数の例（演習A2、反例7.32の L^1、B7、C5、集中の評価）")


def check_reidai():
    # 例題7.1：u = (8/3) max(0, 1-4x/3)
    a, c = Fr(8, 3), Fr(3, 4)
    assert a * c / 2 == 1 and a * c * c / 6 == Fr(1, 4)
    assert a * (1 - Fr(1, 4) / c) == a * a * c / 3 == Fr(16, 9)
    # 制約を満たす別の v（階段関数、連立1次方程式で作る）のノルムは 16/9 以上
    for b in (0.3, 0.45):
        A2 = np.array([[b, 1 - b], [b * b / 2, (1 - b * b) / 2]])
        v = np.linalg.solve(A2, [1, 0.25])
        if np.all(v >= 0):
            assert v[0] ** 2 * b + v[1] ** 2 * (1 - b) >= 16 / 9
    # 例題7.2：∫u_n^2 g と極限（g = cos x + x + 2）。誤差が n^{-1/2} の速さで減ることも見る
    g = lambda x: np.cos(x) + x + 2
    lim = quad(lambda x: (x * x + 0.5) * g(x), -PI, PI)[0] + 2 / 3 * g(0)
    err = []
    for n in (16, 64, 256):
        u = lambda x: x + np.sin(n * x) + np.sqrt(n) * max(0.0, 1 - abs(n * x))
        pts = np.unique(np.concatenate([np.linspace(-PI, PI, 2 * n + 1), [-1 / n, 0, 1 / n]]))
        z, wt = np.polynomial.legendre.leggauss(20)
        s = s2 = 0.0
        for lo, hi in zip(pts, pts[1:]):
            x = (hi - lo) / 2 * z + (hi + lo) / 2
            ux = np.array([u(t) for t in x])
            s += (hi - lo) / 2 * np.sum(wt * ux**2 * g(x))
            s2 += (hi - lo) / 2 * np.sum(wt * (ux - x) ** 2)
        close(s2, PI + 2 / 3, 1e-9)
        err.append(abs(s - lim))
    assert err[0] > err[1] > err[2] and err[2] < 0.05, err
    ok("例題7.1（最小点）と例題7.2（振動と集中）")


def check_convex():
    # 式(7.x)：|(z+w)/2|^p+|(z-w)/2|^p <= (|z|^p+|w|^p)/2（p>=2）を複素数の格子で確かめる
    g = np.linspace(-2, 2, 17)
    z = (g[:, None] + 1j * g[None, :]).ravel()
    Z, W = z[:, None], z[None, :]
    for p in (2.0, 2.5, 3.0, 6.0):
        lhs = abs((Z + W) / 2) ** p + abs((Z - W) / 2) ** p
        rhs = (abs(Z) ** p + abs(W) ** p) / 2
        assert np.all(lhs <= rhs + 1e-9 * (1 + rhs))
    p = 1.5  # p<2 では同じ不等式は成り立たない
    assert abs((1 + 0) / 2) ** p * 2 > (1 + 0) / 2
    # 複素数の場合の帰着：∫|Re(e^{iθ}z)|^p dθ = |z|^p / c_p（c_p は z によらない）
    th = 2 * np.pi * np.arange(20000) / 20000
    for p in (1.2, 1.5, 1.9):
        r = [np.mean(abs((np.exp(1j * th) * zz).real) ** p) / abs(zz) ** p for zz in (1, 2j, 1 - 3j, -0.3 + 0.1j)]
        assert max(r) - min(r) < 1e-5
    # 図7.2：2点 (0.8,±0.6)
    close(np.hypot(0.8, 0.6), 1)
    # 一様可積分性の2つの定義の比較
    f = np.linspace(-10, 10, 4001)
    for M in (0.5, 1.0, 3.0):
        plus = np.maximum(abs(f) - M, 0)
        assert np.all(plus <= abs(f) * (abs(f) > M))
        assert np.all(abs(f) * (abs(f) > 2 * M) <= 2 * plus + 1e-12)
    ok("p>=2 の不等式、図7.2の点、一様可積分性の2つの定義の不等式")


def check_schur():
    # 演習C1：重い列でなく、裾が重なる具体例で (2)(3) の選び方を実行する（極限の証明ではない）
    K = 4000
    k = np.arange(1, K + 1)
    X = lambda n: np.where(k >= n, (-1.0) ** k * 0.02 * 0.98 ** (k - n), 0.0)  # ||X(n)||_1 ≒ 1
    c, m, n, a, picks = 0.99, 0, 1, np.zeros(K), []
    for _ in range(6):
        while np.sum(abs(X(n))[:m]) > c / 8:
            n += 1
        x = X(n)
        tail = np.cumsum(abs(x)[::-1])[::-1]
        m2 = int(np.argmax(tail <= c / 8))
        a[m:m2] = np.sign(x[m:m2])
        picks.append(n)
        m, n = m2, n + 1
    for n in picks:
        assert abs(np.dot(a, X(n))) >= c / 2
    ok("シューアの定理の構成（6段）")


# ---------- 演習D1 ----------
A = [(9 / 16, 0), (0.5, 1), (1 / 16, 2)]


def box(z):
    return np.sinc(np.asarray(z) / (2 * PI))


def hann(z):
    t = np.asarray(z) / (2 * PI)
    with np.errstate(all="ignore"):
        r = np.sinc(t) / (1 - t**2)
    return np.where(abs(t**2 - 1) < 1e-7, 0.5, r)


XX = np.linspace(0, PI, 361)
PER = np.arange(145) / 48  # x=0 と x=π の近くに加える点（cos 2nx の3周期分、1周期48等分）


def grid(n):
    """n（縦ベクトル）ごとの x の点。粗い等分点だけでは cos 2nx の山と谷を取りこぼす。"""
    near = PER[None, :] * PI / n
    return np.concatenate([np.broadcast_to(XX, (len(n), len(XX))), near, PI - near], axis=1)


def avg(n, h, W, x):
    out = sum(c * W(k * h) * np.cos(k * x) for c, k in A)
    for c, k in A:
        out = out - c / 2 * (W((2 * n + k) * h) * np.cos((2 * n + k) * x)
                             + W((2 * n - k) * h) * np.cos((2 * n - k) * x))
    return out


def w(x):
    return sum(c * np.cos(k * x) for c, k in A)


def emax(N, h, W):
    n = np.arange(N, 2 * N + 1)[:, None]
    x = grid(n)
    return abs(avg(n, h, W, x) - w(x)).max()


def d1():
    res = {}
    for name, W, al in (("a", box, 1 / 3), ("b", hann, 3 / 5)):
        prev = None
        for N in (32, 128, 512, 2048):
            c = np.geomspace(0.8, 12, 40)
            E = [emax(N, x * N**-al, W) for x in c]
            i = int(np.argmin(E))
            assert 0 < i < len(c) - 1
            res[name, N] = (c[i] * N**-al, E[i], None if prev is None else np.log(E[i] / prev) / np.log(4))
            prev = E[i]
    return res


def d1_rows(res):
    out = []
    for N in (32, 128, 512, 2048):
        cells = []
        for name in "ab":
            h, e, s = res[name, N]
            cells += [f"${h:.3f}$", sci(e), "--" if s is None else f"${s:.2f}$"]
        out.append(f"{N} & " + " & ".join(cells) + r" \\")
    return out


def check_d1():
    x = np.linspace(0, 2 * PI, 200)
    close(abs(w(x) - (1 + np.cos(x) / 2) ** 2 / 2).max(), 0)
    # 窓平均の公式を数値積分と比べる
    u2 = lambda t, n: ((1 + np.cos(t) / 2) * np.sin(n * t)) ** 2
    for n, h in ((3, 0.7), (11, 0.4)):
        for x0 in (0.0, 1.1):
            v = quad(lambda s: u2(x0 + s, n) / h, -h / 2, h / 2, limit=300)[0]
            close(avg(n, h, box, x0), v)
            v = quad(lambda s: u2(x0 + s, n) * (1 + np.cos(2 * PI * s / h)) / h, -h / 2, h / 2, limit=300)[0]
            close(avg(n, h, hann, x0), v)
    close(emax(20, 1e-6, box), 9 / 8, 1e-6)
    # u_n^2 の0でない周波数は、定数と7個（n=9 なら 0,1,2,16,...,20）
    F = np.fft.rfft(u2(2 * PI * np.arange(256) / 256, 9)) / 256
    assert list(np.flatnonzero(abs(F) > 1e-12)) == [0, 1, 2, 16, 17, 18, 19, 20]
    # (1)：n→∞ の極限の値と、小さい h での近似
    for W, coef in ((box, 1 / 32), (hann, 0.0123)):
        limit = lambda h: 0.5 * (1 - W(h)) + (1 - W(2 * h)) / 16
        for h in (0.5, 1.5, 4.0):
            xs = np.linspace(0, 2 * PI, 2001)
            close(abs(sum(c * (W(k * h) - 1) * np.cos(k * xs) for c, k in A)).max(), limit(h))
            assert abs(abs(avg(10**6, h, W, xs) - w(xs)).max() - limit(h)) < 1e-5
        close(limit(0.01) / 0.01**2, coef, 5e-3)
    res = d1()
    for N in (128, 512, 2048):
        assert abs(res["a", N][2] + 2 / 3) < 0.1 and abs(res["b", N][2] + 6 / 5) < 0.1
    for row in d1_rows(res):
        assert row in ANS, ("演習D1の表の行が解答と違う", row)
    h = (18 / 2048) ** (1 / 3)
    close(round(h, 3), 0.206)
    close(round((h * h / 32 + 9 / (8 * 2048 * h)) * 1e3, 2), 3.99)
    # 間隔 pi/n の格子では u_n^2 のまま
    n, h, x0 = 4000, 0.05, 0.0
    j = np.arange(-int(h * n / PI / 2), int(h * n / PI / 2) + 1)
    assert np.mean(u2(x0 + j * PI / n, n)) < 1e-12
    for n in (10, 1000):  # x=0 では、格子点の値が（丸め誤差を除いて）すべて 0
        assert u2(np.arange(-n, n + 1) * PI / n, n).max() < 1e-20
    close(w(0.0), 9 / 8)
    ok("演習D1（w、窓平均の公式、極限の順序、傾き、表、格子の失敗）")


def main():
    if "--rows" in sys.argv:
        print("\n".join(num_rows()))
        print("\n".join(d1_rows(d1())))
        return
    check_num()
    check_seq()
    check_fun()
    check_reidai()
    check_convex()
    check_schur()
    check_d1()
    print(f"all checks passed (python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__})")


if __name__ == "__main__":
    main()
