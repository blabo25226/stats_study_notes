"""第12章の数値実験F4：1次元のイー格子（乱数は使わない決定論の計算）。

単位：c=1、真空の波数。格子は E を整数点 x_j=jh、B を半整数点に置き、時刻は E が n dt、B が (n+1/2) dt。
  B^{n+1/2}_{j+1/2} = B^{n-1/2}_{j+1/2} - C (E^n_{j+1} - E^n_j)
  E^{n+1}_j         = E^n_j - (C/eps_j) (B^{n+1/2}_{j+1/2} - B^{n+1/2}_{j-1/2}),   C = dt/h
端は1次の吸収条件（ムル）：E_0^{n+1} = E_1^n + (vC-1)/(vC+1) (E_1^{n+1}-E_0^n)、v=1/sqrt(eps)。

合否の基準（結果を見る前に決めた。格子は h = h0, h0/2, h0/4 の3段階、次数は log2(誤差の比)）
  P1 真空、C=1：進行波2つの和の厳密解との最大誤差が 1e-12 以下。
  P2 真空、C=0.5：最大誤差の次数が 1.8〜2.2。
  P3 誘電体の境界（左 eps=1、右 eps=4、境界の格子点を x=0）。境界の格子点の値を
     A: (1+4)/2、B: 4 とする。振幅の反射率 |r| の |r|-1/3 の次数は A, B とも 1.8〜2.2。
  P4 複素数の r（境界の格子点を基準面とする）の |r-(-1/3)| の次数は、A が 1.8〜2.2、B が 0.8〜1.2。
  P5 時間領域で測った r と、離散の式（本文の式(12.yee-r)）の差が 1e-6 以下。
  F  失敗条件：真空で C=1.01 とし、幅が数格子の山を与えると、400ステップで最大値が初めの 1e3 倍を超える。
  M  端の吸収条件の反射：C=1 の真空で 1e-12 以下（C<1 では値を報告するだけで、合否はつけない）。
"""
import sys
import numpy as np

OK = []


def judge(name, cond, info):
    OK.append(bool(cond))
    print(f"[{'合格' if cond else '不合格'}] {name}: {info}")


def yee(E, B, eps, C, steps, probe=None):
    """E (長さ N+1)、B (長さ N) を steps ステップ進める。probe の格子点の E の時系列を返す。"""
    rec = np.empty(steps + 1) if probe is not None else None
    if probe is not None:
        rec[0] = E[probe]
    a0 = (C / np.sqrt(eps[0]) - 1) / (C / np.sqrt(eps[0]) + 1)
    a1 = (C / np.sqrt(eps[-1]) - 1) / (C / np.sqrt(eps[-1]) + 1)
    k = C / eps[1:-1]
    for n in range(steps):
        B -= C * (E[1:] - E[:-1])
        e0, e1, em, en = E[0], E[1], E[-1], E[-2]
        E[1:-1] -= k * (B[1:] - B[:-1])
        E[0] = e1 + a0 * (E[1] - e0)
        E[-1] = en + a1 * (E[-2] - em)
        if probe is not None:
            rec[n + 1] = E[probe]
    return E, B, rec


def f(s):
    return np.exp(-((s + 1.5) / 0.3) ** 2)


def g(s):
    return 0.5 * np.exp(-((s - 1.0) / 0.4) ** 2)


def vacuum_error(h, C, T=2.0, L=8.0):
    N = int(round(2 * L / h))
    x = -L + h * np.arange(N + 1)
    xm = x[:-1] + h / 2
    dt = C * h
    steps = int(round(T / dt))
    E = f(x) + g(x)
    B = f(xm + dt / 2) - g(xm - dt / 2)          # t=-dt/2 の厳密な値
    E, B, _ = yee(E, B, np.ones(N + 1), C, steps)
    t = steps * dt
    return np.max(np.abs(E - (f(x - t) + g(x + t))))


def orders(errs):
    return [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]


# ---------- P1, P2 ----------
h0 = 0.05
e1 = [vacuum_error(h0 / 2 ** i, 1.0) for i in range(3)]
judge("P1 真空 C=1", max(e1) <= 1e-12, ["%.1e" % v for v in e1])
e2 = [vacuum_error(h0 / 2 ** i, 0.5) for i in range(3)]
o2 = orders(e2)
judge("P2 真空 C=0.5 の次数", all(1.8 <= v <= 2.2 for v in o2), (["%.3e" % v for v in e2], ["%.2f" % v for v in o2]))


# ---------- P3-P5：境界 ----------
W = 6.0          # 調べる角振動数（波長 2pi/W は約1.05）
C = 0.5


def measure(h, mode):
    """probe は境界の格子点。入射（真空だけの計算）と全体の時系列の、振動数 W の成分の比から r を求める。"""
    T = 14.0
    L = 16.0                      # 端からの反射が T までに戻らない長さ
    N = int(round(2 * L / h))
    x = -L + h * np.arange(N + 1)
    j0 = N // 2                   # x=0
    xm = x[:-1] + h / 2
    dt = C * h
    steps = int(round(T / dt))

    def pulse(s):
        return np.exp(-((s + 4.0) / 0.35) ** 2)

    ones = np.ones(N + 1)
    eps = np.where(x > h / 4, 4.0, 1.0)
    eps[j0] = 2.5 if mode == "A" else 4.0
    recs = []
    for ep in (ones, eps):
        E = pulse(x)
        B = pulse(xm + dt / 2)    # 右へ進む波（初めは境界から遠い）
        _, _, rec = yee(E, B, ep, C, steps, probe=j0)
        recs.append(rec)
    t = dt * np.arange(steps + 1)
    ph = np.exp(1j * W * t)
    r = np.sum(recs[1] * ph) / np.sum(recs[0] * ph) - 1
    # 離散の式
    S = np.sin(W * dt / 2)
    th1, th2 = (np.arccos(1 - 2 * S ** 2 * e / C ** 2) for e in (1.0, 4.0))
    if mode == "A":
        r_th = (np.sin(th1) - np.sin(th2)) / (np.sin(th1) + np.sin(th2))
    else:
        r_th = 2j * np.sin(th1) / (np.cos(th1) - np.cos(th2) + 1j * (np.sin(th1) + np.sin(th2))) - 1
    tail = max(np.abs(recs[0][-200:]).max(), np.abs(recs[1][-200:]).max())
    return r, r_th, tail


hs = [0.04, 0.02, 0.01]
for mode in ("A", "B"):
    res = [measure(h, mode) for h in hs]
    amp = [abs(abs(r) - 1 / 3) for r, _, _ in res]
    cpx = [abs(r + 1 / 3) for r, _, _ in res]
    diff = max(abs(r - rt) for r, rt, _ in res)
    oa, oc = orders(amp), orders(cpx)
    print(f"{mode}: |r|=", ["%.6f" % abs(r) for r, _, _ in res], "R=", ["%.6f" % abs(r) ** 2 for r, _, _ in res])
    print(f"{mode}: |r|-1/3 の誤差", ["%.2e" % v for v in amp], "次数", ["%.2f" % v for v in oa])
    print(f"{mode}: |r+1/3| の誤差", ["%.2e" % v for v in cpx], "次数", ["%.2f" % v for v in oc])
    print(f"{mode}: 時間窓の端の残り", "%.1e" % max(t for _, _, t in res))
    judge(f"P3({mode}) |r| の次数", all(1.8 <= v <= 2.2 for v in oa), oa)
    lo, hi = (1.8, 2.2) if mode == "A" else (0.8, 1.2)
    judge(f"P4({mode}) r の次数", all(lo <= v <= hi for v in oc), oc)
    judge(f"P5({mode}) 離散の式との差", diff <= 1e-6, "%.1e" % diff)

# ---------- F ----------
N = 400
h = 0.05
x = h * np.arange(N + 1) - 10
E = np.exp(-(x / (3 * h)) ** 2)
B = np.zeros(N)
m0 = np.abs(E).max()
E, B, _ = yee(E, B, np.ones(N + 1), 1.01, 400)
judge("F C=1.01 で増える", np.abs(E).max() > 1e3 * m0, "%.1e" % (np.abs(E).max() / m0))


# ---------- M：端の反射 ----------
def mur_reflect(C, h=0.02):
    L = 4.0
    N = int(round(2 * L / h))
    x = -L + h * np.arange(N + 1)
    xm = x[:-1] + h / 2
    dt = C * h
    steps = int(round(8.0 / dt))
    E = np.exp(-(x / 0.35) ** 2)
    B = np.exp(-((xm + dt / 2) / 0.35) ** 2)
    E, B, _ = yee(E, B, np.ones(N + 1), C, steps)
    return np.abs(E[x < L - 0.1]).max() if C == 1.0 else np.abs(E).max()


m1, m5 = mur_reflect(1.0), mur_reflect(0.5)
judge("M 端の反射 C=1", m1 <= 1e-12, "%.1e" % m1)
print("参考: C=0.5 で端の反射の後に残る最大値（入射の高さ1）= %.2e" % m5)

print("全体:", "すべて合格" if all(OK) else "不合格あり")
sys.exit(0 if all(OK) else 1)
