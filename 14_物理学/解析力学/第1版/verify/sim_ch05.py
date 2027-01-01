"""第5章の数値実験。

合否の基準（計算の前に決めた。結果を見た後で変えない）
 (i) べき乗の中心力 U=x^α/α（α=1,2,4）、U=-x^(-a)/a（a=0.5,1,1.5）。長さは円軌道の半径が1になる単位。
     I1 軌道を数値的に解いて測った近点の角Φと、積分の式の値の差が 1e-7 未満（各6通り×エネルギー2個）。
     I2 円に近いエネルギー（最小値+1e-6）で、Φ が 2π/√(α+2)（a では 2π/√(2-a)）と 1e-3 以内。
     I3 端の極限（α: E=1e2,1e4,1e6 でπ、a: E=-1e-2,-1e-4,-1e-6,-1e-8 で 2π/(2-a)）との差が単調に減る。
        α は最後の差が 1e-2 未満、a は最後の差が最初の差の半分未満。
     I4 Φ のエネルギーによる幅（最大-最小）は、α=2 と a=1 で 1e-8 未満、ほかでは 0.02 超。
     失敗の条件：α=2、a=1 以外で幅が0に近いなら、式か解法の誤り。
 (ii) U=κ/r^n（n=1,2,3）。λ=κ/(E b^n)=0.08,0.04,0.02,0.01 で、軌道の微分方程式を解いた曲がる角と C_n λ の差。
     II1 差の傾き（両対数）が 1.9 以上。II2 λ=0.01 で相対差が 0.02 未満。
 (iii) 衝突径数を円板の上で一様に選ぶ（1試行 100000 個、種 1,2,3）。
     III1 κ/r：軌道を数値的に解いて作った θ(b) の度数（θ<20°と、20°〜180°の8区間）が、
          ラザフォードの公式の立体角積分と合う。カイ2乗（自由度8）< 26.12（上側0.1%）。
     III2 負の対照・剛体球：反射の法則で作った方向の cosθ の10区間の度数が一様。カイ2乗（自由度9）< 27.88。
     III3 剛体球の度数を III1 の期待比と比べると合わない（カイ2乗 > 1000）。
     失敗の条件：III1 が不合格なら公式か軌道計算の誤り。III3 が合格側（<1000）なら検定に力がない。
 不合格が出ても基準は変えず、そのまま報告して終了コード1にする。

実行の後の記録：初回は、円に近いエネルギーで e-W(u) の引き算が桁落ちし、積分の値の誤差が
1e-5 ほどになって 31 項目のうち 5 項目が不合格だった。端からの差を直接計算する形に直した
（基準は変えていない）。
"""
import pathlib
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
results = []


def judge(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


# ---------- (i) 近点の角 ----------
def W(u, kind, p):
    """u=1/x の関数としての有効ポテンシャル（x=r/r0）。"""
    return u ** (-p) / p + u * u / 2 if kind == "al" else -u ** p / p + u * u / 2


def turning(e, kind, p):
    f = lambda u: W(u, kind, p) - e
    u1 = brentq(f, 1e-300 if kind == "a" else 1e-12, 1.0, xtol=1e-300, rtol=1e-15, maxiter=2000)
    u2 = brentq(f, 1.0, 1e4, xtol=1e-15, rtol=1e-15)
    return u1, u2


def dW(uk, d, kind, p):
    """W(uk+d)-W(uk) を桁落ちなしで計算する。"""
    t = np.expm1((-p if kind == "al" else p) * np.log1p(d / uk))
    return (uk ** (-p) * t if kind == "al" else -(uk ** p) * t) / p + d * (2 * uk + d) / 2


def phi_quad(e, kind, p):
    u1, u2 = turning(e, kind, p)
    half = (u2 - u1) / 2

    def g(s):  # u = (u1+u2)/2 - half cos s。端からの差 d を直接作る
        uk, d = (u1, 2 * half * np.sin(s / 2) ** 2) if s < np.pi / 2 else (u2, -2 * half * np.cos(s / 2) ** 2)
        gap = -dW(uk, d, kind, p)  # e-W(u)
        return half * np.sin(s) / np.sqrt(2 * gap) if gap > 0 else 0.0

    # 端に寄った急な変化があるので、区間を分ける
    pts = [0, 1e-6, 1e-4, 1e-2, 0.3, np.pi / 2, np.pi - 0.3, np.pi - 1e-2, np.pi - 1e-4, np.pi]
    return 2 * sum(quad(g, a, b, limit=200, epsabs=1e-12, epsrel=1e-12)[0] for a, b in zip(pts, pts[1:]))


def phi_ode(e, kind, p):
    """運動方程式 x''=1/x^3 - x^(α-1)（または -x^(-a-1)）、φ'=1/x^2 を近点から次の近点まで解く。"""
    u1, u2 = turning(e, kind, p)
    force = (lambda x: 1 / x**3 - x ** (p - 1)) if kind == "al" else (lambda x: 1 / x**3 - x ** (-p - 1))
    rhs = lambda t, y: [y[1], force(y[0]), 1 / y[0] ** 2]
    peri = lambda t, y: y[1]
    peri.direction = 1
    peri.terminal = True
    # 近点を少し過ぎた所から始めないために、まず遠点まで進めてから次の近点を探す
    apo = lambda t, y: y[1]
    apo.direction = -1
    apo.terminal = True
    s1 = solve_ivp(rhs, (0, 1e5), [1 / u2, 0.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-13, events=apo)
    y = s1.y_events[0][0]
    s2 = solve_ivp(rhs, (0, 1e5), y, method="DOP853", rtol=1e-12, atol=1e-13, events=peri)
    return s2.y_events[0][0][2]


cases = [("al", 1.0), ("al", 2.0), ("al", 4.0), ("a", 0.5), ("a", 1.0), ("a", 1.5)]
worst = 0.0
for kind, p in cases:
    emin = W(1.0, kind, p)
    es = [emin + 0.3, emin + 3.0] if kind == "al" else [0.7 * emin, 0.2 * emin]
    for e in es:
        worst = max(worst, abs(phi_ode(e, kind, p) - phi_quad(e, kind, p)))
judge("I1 ODE と積分", worst < 1e-7, f"最大の差 {worst:.1e}")

table = {}
for kind, p in cases:
    emin = W(1.0, kind, p)
    circ = 2 * np.pi / np.sqrt(p + 2 if kind == "al" else 2 - p)
    near = phi_quad(emin + 1e-6, kind, p)
    judge(f"I2 {kind}={p} 円の近く", abs(near - circ) < 1e-3, f"{near:.6f} vs {circ:.6f}")
    if kind == "al":
        lim, es = np.pi, [1e2, 1e4, 1e6]
    else:
        lim, es = 2 * np.pi / (2 - p), [-1e-2, -1e-4, -1e-6, -1e-8]
    vals = [phi_quad(e, kind, p) for e in es]
    err = [abs(v - lim) for v in vals]
    if p == (2.0 if kind == "al" else 1.0):
        ok = max(err) < 1e-8
    else:
        mono = all(x > y for x, y in zip(err, err[1:]))
        ok = mono and (err[-1] < 1e-2 if kind == "al" else err[-1] < 0.5 * err[0])
    judge(f"I3 {kind}={p} 端の極限", ok, f"極限 {lim:.5f} 値 " + " ".join(f"{v:.5f}" for v in vals))
    sample = [near] + vals + ([phi_quad(emin + d, kind, p) for d in (0.3, 3.0)] if kind == "al"
                              else [phi_quad(c * emin, kind, p) for c in (0.7, 0.2)])
    spread = max(sample) - min(sample)
    const = (kind, p) in (("al", 2.0), ("a", 1.0))
    judge(f"I4 {kind}={p} 幅", spread < 1e-8 if const else spread > 0.02, f"{spread:.2e}")
    mid = phi_quad(emin + 1.0, kind, p) if kind == "al" else phi_quad(0.5 * emin, kind, p)
    table[(kind, p)] = (circ, mid, vals[-1], lim)
for k, v in table.items():
    print("table", k, " ".join(f"{x / np.pi:.4f}π" for x in v))


# ---------- (ii) 小角の散乱 ----------
def theta_ode(lam, n):
    """s=b/r。s''+s = -(n λ/2) s^(n-1)、s(0)=0, s'(0)=1 を s'=0 まで解く。θ=π-2φ。"""
    rhs = lambda ph, y: [y[1], -y[0] - 0.5 * n * lam * y[0] ** (n - 1)]
    ev = lambda ph, y: y[1]
    ev.terminal = True
    ev.direction = -1
    s = solve_ivp(rhs, (0, 10), [0.0, 1.0], method="DOP853", rtol=1e-13, atol=1e-14, events=ev)
    return np.pi - 2 * s.t_events[0][0]


Cn = {1: 1.0, 2: np.pi / 2, 3: 2.0}
lams = np.array([0.08, 0.04, 0.02, 0.01])
for n in (1, 2, 3):
    th = np.array([theta_ode(l, n) for l in lams])
    diff = np.abs(th - Cn[n] * lams)
    slope = np.polyfit(np.log(lams), np.log(diff), 1)[0]
    rel = diff[-1] / th[-1]
    judge(f"II n={n}", slope >= 1.9 and rel < 0.02, f"傾き {slope:.3f} 相対差 {rel:.2e}")

# ---------- (iii) 乱数の実験。長さは κ/(2E)=1 の単位 ----------
N, bmax, th0 = 100000, 8.0, np.deg2rad(20)
grid = np.concatenate([np.geomspace(1e-4, 0.5, 120)[:-1], np.linspace(0.5, bmax, 300)])
th_grid = np.array([theta_ode(2.0 / b, 1) for b in grid])  # λ=κ/(E b)=2/b
edges = np.linspace(th0, np.pi, 9)
# 公式 dσ/dΩ=(κ/4E)^2/sin^4(θ/2)、κ/(4E)=1/2 を立体角で積分し、円板の面積で割る
p_ruth = np.array([quad(lambda t: 2 * np.pi * np.sin(t) * 0.25 / np.sin(t / 2) ** 4, a, b)[0]
                   for a, b in zip(edges, edges[1:])]) / (np.pi * bmax**2)
p_ruth = np.concatenate([[1 - p_ruth.sum()], p_ruth])
bins = np.concatenate([[0.0], edges])
bins[-1] = np.pi + 1e-9


def chi2(obs, prob):
    exp = prob * obs.sum()
    return float(((obs - exp) ** 2 / exp).sum())


for seed in (1, 2, 3):
    rng = np.random.default_rng(seed)
    b = bmax * np.sqrt(rng.random(N))
    th = np.interp(b, grid, th_grid)
    c = chi2(np.histogram(th, bins)[0], p_ruth)
    judge(f"III1 seed={seed}", c < 26.12, f"chi2={c:.2f}")
    # 剛体球（半径1）。当たる点の法線 n で速度 v=(1,0,0) を反射する
    r = np.sqrt(rng.random(N))
    ang = 2 * np.pi * rng.random(N)
    nrm = np.stack([-np.sqrt(1 - r**2), r * np.cos(ang), r * np.sin(ang)], axis=1)
    v = np.array([1.0, 0.0, 0.0])
    out = v - 2 * (nrm @ v)[:, None] * nrm
    cos = out[:, 0]
    c2 = chi2(np.histogram(cos, np.linspace(-1, 1, 11))[0], np.full(10, 0.1))
    judge(f"III2 seed={seed}", c2 < 27.88, f"chi2={c2:.2f}")
    c3 = chi2(np.histogram(np.arccos(np.clip(cos, -1, 1)), bins)[0], p_ruth)
    judge(f"III3 seed={seed}", c3 > 1000, f"chi2={c3:.0f}")

# ---------- 図のための軌道（合否の対象外） ----------
FIGS.mkdir(exist_ok=True)


def orbit(a, e, periods, name):
    u1, u2 = turning(e, "a", a)
    rhs = lambda t, y: [y[1], 1 / y[0] ** 3 - y[0] ** (-a - 1), 1 / y[0] ** 2]
    end = lambda t, y: y[2] - periods
    end.terminal = True
    s = solve_ivp(rhs, (0, 1e5), [1 / u2, 0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-12,
                  events=end, dense_output=True)
    t = np.linspace(0, s.t[-1], 4000)
    x, _, ph = s.sol(t)
    rmax = 1 / u1
    keep = np.concatenate([[0], np.where(np.diff((ph / 0.04).astype(int)) > 0)[0] + 1])
    pts = np.stack([x * np.cos(ph), x * np.sin(ph)], axis=1)[keep] / rmax
    np.savetxt(FIGS / name, pts, fmt="%.4f")
    return phi_quad(e, "a", a)


def e_for_ratio(a, ratio):
    """r+/r- が ratio になるエネルギー。"""
    emin = W(1.0, "a", a)
    return brentq(lambda e: np.divide(*turning(e, "a", a)[::-1]) - ratio, emin + 1e-9, -1e-3)


eK, eH = e_for_ratio(1.0, 4.0), e_for_ratio(0.5, 4.0)
pK = orbit(1.0, eK, 2 * np.pi, "ch05_closed.dat")
pH = orbit(0.5, eH, 7 * phi_quad(eH, "a", 0.5), "ch05_rosette.dat")
print(f"figure Φ: a=1 {np.rad2deg(pK):.2f}deg, a=0.5 {np.rad2deg(pH):.2f}deg")

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
