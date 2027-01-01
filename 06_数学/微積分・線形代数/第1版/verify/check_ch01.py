"""第1章（実数の連続性と級数）の数値検算。

使い方: python verify/check_ch01.py   （失敗があれば非0で終了）
浮動小数点の確認のみ。証明の代わりにはしない。
"""
import math
import sys

fails = []


def check(name, cond, detail=""):
    status = "OK  " if cond else "FAIL"
    print(f"{status} {name} {detail}")
    if not cond:
        fails.append(name)


# 1. 交代調和級数の和は log 2（偶数番目の部分和と全体の部分和）
for N in (10, 1000, 100000):
    s_even = sum((-1) ** (n + 1) / n for n in range(1, 2 * N + 1))
    err = abs(s_even - math.log(2))
    check(f"alt harmonic partial sum 2N={2*N}", err < 1.0 / (2 * N) + 1e-12, f"err={err:.3e}")

# 2. 並べ替え（正2個、負1個の順）の和は (3/2) log 2
def rearranged_partial(m):
    s = 0.0
    for k in range(1, m + 1):
        s += 1.0 / (4 * k - 3) + 1.0 / (4 * k - 1) - 1.0 / (2 * k)
    return s

for m in (1000, 100000):
    err = abs(rearranged_partial(m) - 1.5 * math.log(2))
    check(f"rearranged 3m partial sum m={m}", err < 2.0 / m, f"err={err:.3e} (about 1/(4m))")

# 3. 3m 項目までの部分和の閉形式 H_{4m} - H_{2m}/2 - H_m/2 の確認
def H(n):
    return sum(1.0 / k for k in range(1, n + 1))

for m in (5, 50, 500):
    lhs = rearranged_partial(m)
    rhs = H(4 * m) - H(2 * m) / 2 - H(m) / 2
    check(f"closed form of rearranged partial sum m={m}", abs(lhs - rhs) < 1e-12, f"diff={lhs-rhs:.2e}")

# 4. 貪欲法の並べ替え（alpha=0.5）の部分和が alpha に近づくこと（交代調和級数）
def greedy(alpha, steps):
    pos = (n for n in range(1, 10**9, 2))      # 正の項 1/n（n 奇数）
    neg = (n for n in range(2, 10**9, 2))      # 負の項 -1/n（n 偶数）
    s = 0.0
    last_dev = []
    for _ in range(steps):
        if s <= alpha:
            s += 1.0 / next(pos)
        else:
            s -= 1.0 / next(neg)
        last_dev.append(abs(s - alpha))
    return max(last_dev[-2000:])

for alpha in (0.5, -0.3, 2.0):
    dev = greedy(alpha, 400000)
    check(f"greedy rearrangement to alpha={alpha}", dev < 1e-3, f"max dev tail={dev:.2e}")

# 5. Cauchy 積の例：c_n の絶対値 >= 2(n+1)/(n+2) >= 1、符号は (-1)^n
for n in range(0, 60):
    c = sum(((-1) ** k) / math.sqrt(k + 1) * ((-1) ** (n - k)) / math.sqrt(n - k + 1) for k in range(n + 1))
    ok = abs(c) >= 2 * (n + 1) / (n + 2) - 1e-12 and abs(c) >= 1 - 1e-12 and (c * (-1) ** n) > 0
    if not ok:
        check(f"cauchy square n={n}", False, f"c={c}")
        break
else:
    check("cauchy square |c_n|>=1 for n<60", True)

# 6. 演習 B4 の評価 |c_n| >= (n+1)(2/(n+2))^{2p} >= 1 （0<p<=1/2）
for p in (0.1, 0.25, 0.4, 0.5):
    good = True
    for n in range(0, 200):
        c = sum(((-1) ** k) * (k + 1) ** (-p) * ((-1) ** (n - k)) * (n - k + 1) ** (-p) for k in range(n + 1))
        lb = (n + 1) * (2.0 / (n + 2)) ** (2 * p)
        if not (abs(c) >= lb - 1e-9 and lb >= 1 - 1e-12):
            good = False
            break
    check(f"B4 bound p={p}", good)

# 7. 上極限の例 x_n=(-1)^n(1+1/n)：u_n の計算と L=1, liminf=-1
def x(n):
    return (-1) ** n * (1 + 1.0 / n)

for n in range(1, 40):
    un = max(x(k) for k in range(n, n + 400))
    expected = 1 + 1.0 / n if n % 2 == 0 else 1 + 1.0 / (n + 1)
    if abs(un - expected) > 1e-12:
        check(f"u_n formula n={n}", False)
        break
else:
    check("u_n formula for the limsup example", True)

# 8. 根判定の例 a_n=2^{-n} (n奇数), 4^{-n} (n偶数): |a_n|^{1/n} は 1/2 と 1/4
vals_odd = {round(abs(2.0 ** (-n)) ** (1.0 / n), 12) for n in range(1, 60, 2)}
vals_even = {round(abs(4.0 ** (-n)) ** (1.0 / n), 12) for n in range(2, 60, 2)}
check("root example values", vals_odd == {0.5} and vals_even == {0.25})

# 9. 比の例：奇数 n で a_{n+1}/a_n = 2^{-n-2}、偶数 n で 2^{n-1}
for n in (3, 5, 10):
    r_odd = 4.0 ** (-(n + 1)) / 2.0 ** (-n)
    check(f"ratio odd n={n}", abs(r_odd - 2.0 ** (-n - 2)) < 1e-30)
for n in (2, 4, 10):
    r_even = 2.0 ** (-(n + 1)) / 4.0 ** (-n)
    check(f"ratio even n={n}", abs(r_even - 2.0 ** (n - 1)) < 1e-6 * 2.0 ** (n - 1))

# 10. オイラー定数：d_n = H_n - log n は減少、正、d_n -> gamma（約 0.5772）
d = [H(n) - math.log(n) for n in range(1, 2001)]
check("d_n decreasing", all(d[i] > d[i + 1] for i in range(len(d) - 1)))
check("d_n positive", all(v > 0 for v in d))
gamma_est = d[-1]
check("gamma approx 0.5772", abs(gamma_est - 0.5772156649) < 1e-3, f"d_2000={gamma_est:.6f}")

# 11. 演習 C2：F(N+1) = 1 - d_{N+1} を直接の数値積分で確かめる（区間 [n,n+1] の積分）
def F_partial(N):
    total = 0.0
    for n in range(1, N + 1):
        m = 2000
        h = 1.0 / m
        s = 0.0
        for i in range(m):
            t = n + (i + 0.5) * h
            s += (t - n) / t ** 2 * h
        total += s
    return total

for N in (5, 20):
    check(f"F({N+1}) = 1 - d_{N+1}", abs(F_partial(N) - (1 - (H(N + 1) - math.log(N + 1)))) < 1e-5,
          f"num={F_partial(N):.7f}")

# 12. 演習 B3：部分和の有界性 |sum_{k<=n} sin k| <= 1/sin(1/2)
bound = 1.0 / math.sin(0.5)
s = 0.0
mx = 0.0
for k in range(1, 20000):
    s += math.sin(k)
    mx = max(mx, abs(s))
check("sum sin k bounded by 1/sin(1/2)", mx <= bound + 1e-12, f"max={mx:.4f} bound={bound:.4f}")

# 13. 演習 A2：a_{n+1} = sqrt(2+a_n) は 2 に収束し、単調増加で 2 未満
a = 1.0
prev = 0.0
ok = True
for n in range(1, 200):
    if not (a <= 2 + 1e-12 and a >= prev):
        ok = False
    prev, a = a, math.sqrt(2 + a)
check("A2 monotone and bounded by 2", ok and abs(prev - 2) < 1e-12)

# 14. 演習 A4(2)：n^{1/n}->1 の収束は遅いが確かめる。a_n^{1/n} = n^{3/n}*3/4
for n in (10, 10**6):
    v = math.exp((3 * math.log(n) + n * math.log(0.75)) / n)
    check(f"A4 root value n={n}", (v < 1) if n > 100 else (v > 1), f"v={v:.4f}")

# 15. 演習 A3(3)：sum (-1)^n/n = -log 2
s = sum((-1) ** n / n for n in range(1, 200001))
check("A3(3) sum is -log 2", abs(s + math.log(2)) < 1.0 / 200000, f"s={s:.7f}")

# 16. 反例（有界を外す）：x_k=k+1/k, y_k=k で x_k^2-y_k^2 = 2+1/k^2
ok = all(abs((k + 1 / k) ** 2 - k ** 2 - (2 + 1 / k ** 2)) < 1e-6 for k in range(1, 1000))
check("x^2 is not uniformly continuous on R (identity)", ok)

print()
if fails:
    print(f"FAILED: {len(fails)} checks")
    sys.exit(1)
print("ALL CHECKS PASSED")
