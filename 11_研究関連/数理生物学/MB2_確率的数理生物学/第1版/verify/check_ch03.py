"""MB2 第3章「分枝過程」の本文・解答の数値と恒等式の検算。不一致なら非0で終わる。

本文の式を写すだけでなく、確率の畳み込み（総当たり）、固有値、ルンゲ・クッタ法、数値積分など別の方法と比べる。
"""
import math
import sys

import numpy as np
from scipy.integrate import quad

fails = []


def check(name, cond):
    if not cond:
        fails.append(name)
        print("NG", name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def gen_dist(off, n, size):
    """子の数の確率の列 off から、Z_n の分布を畳み込みで作る。"""
    cur = np.zeros(size)
    cur[1] = 1.0
    for _ in range(n):
        new = np.zeros(size)
        power = np.zeros(size)
        power[0] = 1.0
        for j in range(size):
            if cur[j] > 0:
                new += cur[j] * power
            power = np.convolve(power, off)[:size]
        cur = new
    return cur


# 定理(平均と分散) と 演習A1、例題3.1
for off in ([1 / 3, 1 / 6, 1 / 2], [1 / 4, 1 / 4, 1 / 2], [5 / 8, 1 / 4, 1 / 8]):
    k = np.arange(3)
    m = float(k @ off)
    s2 = float(k**2 @ off) - m * m
    for n in (1, 2, 3, 4):
        d = gen_dist(np.array(off), n, 2**n + 1)
        x = np.arange(d.size)
        mean = float(x @ d)
        var = float(x**2 @ d) - mean**2
        check("mean", close(mean, m**n))
        check("var", close(var, s2 * m ** (n - 1) * sum(m**i for i in range(n))))
d = gen_dist(np.array([1 / 3, 1 / 6, 1 / 2]), 3, 9)
x = np.arange(9)
check("A1 var", close(float(x**2 @ d - (x @ d) ** 2), 180467 / 46656))


def ext(G, it=200000):
    q = 0.0
    for _ in range(it):
        new = G(q)
        if abs(new - q) < 1e-15:
            return new
        q = new
    return q


check("A1 q", close(ext(lambda s: 1 / 3 + s / 6 + s * s / 2), 2 / 3))
check("ex3.1 q", close(ext(lambda s: .25 + .25 * s + .5 * s * s), .5))
check("ex3.1 var", close(9 / 4 - (5 / 4) ** 2, 11 / 16))


# 臨界の過程
def it(G, s, n):
    for _ in range(n):
        s = G(s)
    return s


GP = lambda s: math.exp(s - 1)
GG = lambda s: 1 / (2 - s)
for G, s2 in ((GP, 1.0), (GG, 2.0)):
    for n in (1000, 100000):
        g0 = it(G, 0.0, n)
        check("Kolmogorov", abs(n * (1 - g0) - 2 / s2) < 30 / n * math.log(n) + 1e-6)
        for th in (0.5, 1.0, 3.0):
            lap = (it(G, math.exp(-th / n), n) - g0) / (1 - g0)
            check("Yaglom", abs(lap - 1 / (1 + th * s2 / 2)) < 20 * math.log(n) / n)
for n in (1, 2, 7, 30):
    for s in (0.0, 0.3, 0.9):
        check("B1 G_n", close(it(GG, s, n), (n - (n - 1) * s) / (n + 1 - n * s)))

# 反例(分散無限大): 係数が非負で和が1、u_n の漸近形、条件つきラプラス変換 -> 0
for al in (0.3, 0.5, 0.8):
    coef = [1.0]
    for k in range(1, 5000):
        coef.append(coef[-1] * (k - 2 - al) / k)  # (-1)^k binom(1+al, k)
    p = np.array(coef) / (1 + al)
    p[1] += 1.0
    check("cex p>=0", p.min() > -1e-15)
    check("cex p1=0", abs(p[1]) < 1e-12)
    check("cex sum", abs(p.sum() - 1) < 0.01)
    G = lambda s: s + (1 - s) ** (1 + al) / (1 + al)
    check("cex series", close(float(np.polyval(p[::-1], 0.6)), G(0.6), 1e-9))
    # u_n = 1 - G_n(0) は u の漸化式で計算する
    step = lambda u: u - u ** (1 + al) / (1 + al)
    N = 10**6
    u = it(step, 1.0, N)
    check("cex u_n", abs(u ** (-al) / N - al / (1 + al)) < 0.01)
al = 0.5
step = lambda u: u - u ** (1 + al) / (1 + al)
laps = []
for n in (10**3, 10**4, 10**5):
    v = it(step, -math.expm1(-1.0 / n), n)
    laps.append(1 - v / it(step, 1.0, n))
check("cex Laplace->0", laps[0] > laps[1] > laps[2] and laps[2] < 0.02)

# 亜臨界の上下の評価と演習B2
off_b2 = lambda s: 5 / 8 + s / 4 + s * s / 8
for n in range(0, 25):
    pr = 1 - it(off_b2, 0.0, n)
    check("sub bounds", 0.5**n / 3 - 1e-15 <= pr <= 0.5**n + 1e-15)
check("B2 range", 1 - it(off_b2, 0, 5) > 0.01 and 1 - it(off_b2, 0, 7) <= 0.01)
for lam in (0.5,):
    G = lambda s: math.exp(lam * (s - 1))
    for n in range(15):
        pr = 1 - it(G, 0, n)
        check("sub Poisson", lam**n / (1 + lam / (lam * (1 - lam))) - 1e-15 <= pr <= lam**n + 1e-15)


# 連続時間: RK4
def rk4(rhs, y, t, n=4000):
    h = t / n
    for _ in range(n):
        k1 = rhs(y)
        k2 = rhs(y + h / 2 * k1)
        k3 = rhs(y + h / 2 * k2)
        k4 = rhs(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


for lam, mu in ((1.0, 0.6), (0.6, 1.0), (1.0, 1.0)):
    for s in (0.0, 0.4, 0.95):
        for t in (0.5, 2.0):
            F = rk4(lambda y: mu - (lam + mu) * y + lam * y * y, s, t)
            if lam != mu:
                e = math.exp((lam - mu) * t)
                p0 = mu * (e - 1) / (lam * e - mu)
                qq = lam * (e - 1) / (lam * e - mu)
            else:
                p0 = qq = lam * t / (1 + lam * t)
            check("BD pgf", close(F, p0 + (1 - p0) * (1 - qq) * s / (1 - qq * s), 1e-8))
# 線形出生死滅を行列指数関数（状態の切断）とも比べる
from scipy.linalg import expm

N = 200
Q = np.zeros((N, N))
for n in range(1, N - 1):
    Q[n, n + 1] = 0.6 * n
    Q[n, n - 1] = 1.0 * n
    Q[n, n] = -1.6 * n
row = expm(2.0 * Q)[1]
check("BD matrix", close(float(row @ (0.4 ** np.arange(N))), rk4(lambda y: 1.0 - 1.6 * y + 0.6 * y * y, 0.4, 2.0), 1e-8))
# 平均: B3
F = lambda s, t: rk4(lambda y: 0.5 * (1 + y**3) - y, s, t)
h = 1e-5
check("B3 mean", close((F(1.0, 1.0) - F(1 - h, 1.0)) / h, math.exp(0.5), 1e-4))
check("B3 q", close(F(0.0, 80.0), (math.sqrt(5) - 1) / 2, 1e-8))
# 爆発の反例
for s in (0.2, 0.9):
    a = 1.3
    num = rk4(lambda y: a * ((1 - math.sqrt(1 - y)) - y), s, 2.0)
    check("explode ODE", close(num, 1 - (1 - (1 - math.sqrt(1 - s)) * math.exp(-a)) ** 2, 1e-8))

# 感染: 幾何分布は指数の感染期間の積分
beta, gam = 2.0, 0.8
for k in range(6):
    val = quad(lambda t: gam * math.exp(-(gam + beta) * t) * (beta * t) ** k / math.factorial(k), 0, 80)[0]
    r = beta / gam
    check("geom", close(val, (1 / (1 + r)) * (r / (1 + r)) ** k, 1e-8))
qP = ext(lambda s: math.exp(-2 * (1 - s)))
check("Poisson q~0.20", round(qP, 2) == 0.20)
Gk = lambda k: (lambda s: (1 + 2 * (1 - s) / k) ** (-k))
qs = [ext(Gk(k)) for k in (0.02, 0.1, 0.5, 1, 2, 10, 100, 1000)]
check("q_k decreasing", all(a > b for a, b in zip(qs, qs[1:])) and qs[-1] > qP and qs[-1] - qP < 2e-3)
check("q_1", close(ext(Gk(1)), 0.5))
check("B5 q_half", close(ext(Gk(0.5)), (1 + math.sqrt(17)) / 8))
check("A2", close(0.4**3, 0.064))


# 多タイプ
def ext2(G, it_=5000):
    q = np.zeros(2)
    for _ in range(it_):
        q = G(q)
    return q


p, R1, R2 = 1 / 6, 4.0, 1.0
G = lambda s: np.array([1 / (1 + R * (1 - p * s[0] - (1 - p) * s[1])) for R in (R1, R2)])
check("two q", np.allclose(ext2(G), [0.5, 0.8]))
M = np.array([[R1 * p, R1 * (1 - p)], [R2 * p, R2 * (1 - p)]])
check("two rho", close(max(abs(np.linalg.eigvals(M))), 1.5))
Gred = lambda s: np.array([math.exp(2 * (s[0] - 1)), math.exp(0.5 * (s[1] - 1))])
qr = ext2(Gred)
check("reducible", qr[0] < 0.9 and close(qr[1], 1.0, 1e-9))
# 周期的だが既約で特異でない臨界の例は絶滅する（定理は既約で述べた）
Gper = lambda s: np.array([s[1] ** 2, 0.5 + 0.5 * s[0]])
qp = ext2(Gper, 200000)
check("periodic critical", np.all(qp > 0.999))
Gsup = lambda s: np.array([s[1] ** 3, 0.5 + 0.5 * s[0]])
check("periodic supercritical", np.all(ext2(Gsup) < 0.99))
# 演習B4
GB4 = lambda s: np.array([0.5 + 0.5 * ((s[0] + s[1]) / 2) ** 2, 0.25 + 0.75 * s[1] ** 2])
check("B4", np.allclose(ext2(GB4), [(11 - 2 * math.sqrt(21)) / 3, 1 / 3]))


# ルリア・デルブリュック
def a_R(j, R):
    w = 1 - 1 / R
    return R / (R - 1) * (w**j / j - w ** (j + 1) / (j + 1))


for R in (10.0, 1000.0):
    for j in (1, 2, 5, 20):
        num = R / (R - 1) * quad(lambda x: x * (1 - x) ** (j - 1), 1 / R, 1)[0]
        check("a_R", close(a_R(j, R), num, 1e-8))
    tot = sum(abs(a_R(j, R) - 1 / (j * (j + 1))) for j in range(1, 200000))
    check("TV bound", tot <= 2 / (R - 1) + 1e-9)


def panjer(mm, a, n):
    p = [math.exp(-mm)]
    for i in range(1, n + 1):
        p.append(mm / i * sum(j * a(j) * p[i - j] for j in range(1, i + 1)))
    return np.array(p)


def direct(mm, a, n):
    av = np.array([0.0] + [a(j) for j in range(1, n + 1)])
    out = np.zeros(n + 1)
    power = np.zeros(n + 1)
    power[0] = 1
    for k in range(n + 1):
        out += math.exp(-mm) * mm**k / math.factorial(k) * power
        power = np.convolve(power, av)[: n + 1]
    return out


lim = lambda j: 1 / (j * (j + 1))
pl = panjer(2.0, lim, 12)
check("recursion vs direct", np.allclose(pl, direct(2.0, lim, 12), atol=1e-12))
check("ex3.4", close(pl[1], math.exp(-2)) and round(pl[2], 4) == 0.1128)
# PH12 の有限の培養の母関数 (1-phi z)^{(m/phi)(1-z)/z} との一致
R, mm = 50.0, 2.0
phi = 1 - 1 / R
pR = panjer(mm, lambda j: a_R(j, R), 200)
# PH12 の m は mu_m (N_f - N_0) で、ここの m_R と同じ量
for z in (0.3, 0.7):
    check("PH12 pgf", close(float(np.polyval(pR[::-1], z)), (1 - phi * z) ** (mm / phi * (1 - z) / z), 1e-9))
    h = sum(z**j / (j * (j + 1)) for j in range(1, 400))
    check("h(z)", close(h, 1 + (1 / z - 1) * math.log(1 - z), 1e-9))
# 演習A3 と p0 法の例題
mh = math.log(5)
pa = panjer(mh, lim, 2)
check("A3", abs(pa[1] - 0.1609) < 5e-5 and abs(pa[2] - 0.118) < 5e-4 and abs(math.sqrt(4 / 50) - 0.283) < 5e-4)
check("ex p0", close(math.sqrt((math.exp(mh) - 1) / 100), 0.2) and abs(mh - 1.6095) < 1e-3)

# 推定: 尤度の最大を数値で
rng = np.random.default_rng(1)
xi = rng.geometric(1 / 2.7, 50) - 1
A, B = xi.size, xi.sum()
grid = np.linspace(0.01, 10, 200001)
ll = B * np.log(grid) - (A + B) * np.log1p(grid)
check("C3 mle", abs(grid[ll.argmax()] - B / A) < 1e-4)
for m in (0.5, 2.0):
    j = np.arange(400)
    pj = (1 / (1 + m)) * (m / (1 + m)) ** j
    score = j / m - (j + 1) / (1 + m)
    check("C3 info", close(float(pj @ score**2), 1 / (m * (1 + m)), 1e-9))

# 演習C1: 総個体数の分布を漸化式で
m = 0.6
G = lambda s: 1 / (1 + m * (1 - s))
NS = 600
pk = (1 / (1 + m)) * (m / (1 + m)) ** np.arange(NS)
H = np.zeros(NS)
for _ in range(NS):
    comp = np.zeros(NS)
    comp[0] = pk[-1]
    for c in pk[::-1][1:]:  # ホーナー法で G(H) の級数を作る
        comp = np.convolve(comp, H)[:NS]
        comp[0] += c
    new = np.concatenate([[0.0], comp[:-1]])
    done = np.max(np.abs(new - H)) < 1e-14
    H = new
    if done:
        break
x = np.arange(NS)
ES = float(x @ H)
check("C1 P1", close(H[1], 1 / (1 + m)) and close(H[2], m / (1 + m) ** 3))
check("C1 mean", close(ES, 1 / (1 - m), 1e-6))
check("C1 var", close(float(x**2 @ H) - ES**2, m * (1 + m) / (1 - m) ** 3, 1e-5))

# 演習C2
for t in (10.0, 1000.0):
    lam = 0.7
    q = lam * t / (1 + lam * t)
    check("C2", abs(q ** math.floor(t * 1.3) - math.exp(-1.3 / lam)) < 3 / t)

# 例題3.2: 第100世代を、単位円上の母関数の値の逆フーリエ変換で求める
NF = 2**14
zz = np.exp(2j * np.pi * np.arange(NF) / NF)
for _ in range(100):
    zz = np.exp(zz - 1)
p100 = np.fft.fft(zz).real / NF
surv = 1 - p100[0]
cmean = float(np.arange(NF) @ p100) / surv
tail = float(p100[101:].sum()) / surv
check("ex3.2 surv", close(surv, 1 - it(lambda s: math.exp(s - 1), 0.0, 100), 1e-9))
check("ex3.2 values", abs(surv - 0.019353) < 5e-6 and abs(cmean - 51.672) < 5e-3 and abs(tail - 0.14019) < 5e-5)
# 本文の値は n→∞ の主項。第100世代の値との相対差 5% 以内を許容する
for shown, exact in ((0.02, surv), (50, cmean), (math.exp(-2), tail)):
    check("ex3.2 main term within 5%", abs(shown / exact - 1) < 0.05)

# 例題3.3: 型の混合と、同質の模型
G33 = lambda s: np.array([1 / (1 + R * (1 - s[0] / 6 - 5 * s[1] / 6)) for R in (4.0, 1.0)])
check("ex3.3 mix", close(float(np.array([1 / 6, 5 / 6]) @ ext2(G33)), 0.75) and close(ext(lambda s: 1 / (1 + 1.5 * (1 - s))), 2 / 3))

# 例題3.4: ポアソン側の確率と、100を超える確率
po = [math.exp(-2) * 2**j / math.factorial(j) for j in range(101)]
check("ex3.4 Poisson side", round(po[1], 4) == 0.2707 and round(po[2], 4) == 0.2707)
tail_ld = 1 - float(panjer(2.0, lim, 100).sum())
check("ex3.4 tail>100", abs(tail_ld - 0.0215095) < 5e-7 and round(100 * tail_ld) == 2)
check("ex3.4 Poisson tail", 1 - sum(po) < 1e-12)

# 演習A4
GA4 = lambda s: np.array([math.exp(0.8 * (s[0] - 1) + 0.5 * (s[1] - 1)), math.exp(0.4 * (s[0] - 1) + 0.7 * (s[1] - 1))])
check("A4", close(max(abs(np.linalg.eigvals(np.array([[0.8, 0.5], [0.4, 0.7]])))), 1.2) and np.all(ext2(GA4) < 0.99))

# 演習B2: 漸化式と最小の n
u, us = 1.0, []
for n in range(1, 8):
    u = u / 2 - u * u / 8
    us.append(u)
    check("B2 recursion", close(u, 1 - it(off_b2, 0.0, n)))
check("B2 min n", us[4] > 0.01 >= us[5] and [round(v, 4) for v in us[1:]][:5] == [0.1699, 0.0814, 0.0398, 0.0197, 0.0098])

# 次世代行列: R0 の値は分け方で変わるが、1との大小は J の固有値の実部の最大値の符号と合う
rg = np.random.default_rng(3)
for _ in range(500):
    Fm = rg.random((3, 3))
    Vm = -rg.random((3, 3))
    np.fill_diagonal(Vm, -Vm.sum(axis=1) + np.diag(Vm) + rg.random(3) * 3 + 0.05)
    J = Fm - Vm
    s_J = max(np.linalg.eigvals(J).real)
    for extra in (0.0, 1.0):  # F と V に同じ対角行列を加えても J は変わらない
        F2, V2 = Fm + extra * np.eye(3), Vm + extra * np.eye(3)
        rho = max(abs(np.linalg.eigvals(F2 @ np.linalg.inv(V2))))
        check("NGM threshold", (rho - 1) * s_J > 0)

# 打ち切り500の後に絶滅する確率の上界と、培養の分散/平均の比
check("cap bound", max(ext(Gk(k)) for k in (0.1, 0.5, 1, 10)) ** 500 < 1e-25)
check("PH12 ratio", abs(2 * 0.01 / math.log(1.01) - 1 - 1.00998) < 1e-5)

print("checks done; failures:", len(fails))
sys.exit(1 if fails else 0)
