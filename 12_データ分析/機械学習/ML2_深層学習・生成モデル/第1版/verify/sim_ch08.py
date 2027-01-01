"""第8章の数値実験（GAN と確率測度の距離）。実行: python sim_ch08.py

実行の前に決めた内容（結果を見て変えない）。

(ア) データ P = (N(-2, 0.25) + N(2, 0.25))/2、生成分布 Q_t は P を t だけずらしたもの。
     理論: W1 = |t|。d(2JS)/dt = ∫ (dq/dt) log(2q/(p+q))。t が大きいと JS は log 2 に近づき傾きは 0。
     合否: 数値積分の W1 と t の差 <= 1e-6。2JS の傾きは上の式と中心差分の差 <= 1e-5。
           0 <= JS <= log2 + 1e-9。JS(10) >= log2 - 1e-6。
           二つの山の片方が重なる t=4 の付近で JS が極小になる（JS(4) < JS(3), JS(4) < JS(5)）。
(イ) min_x max_y xy を刻み 0.1 で 200 回。初期点は半径1の円上で、シード 3 個。
     理論: 同時更新の距離は (1+h^2)^{k/2}、交互更新は x^2+y^2-hxy が不変、
           外勾配法の距離は (1-h^2+h^4)^{k/2}（h は刻み）。
     合否: 相対誤差 <= 1e-9。
(ウ) 5 点の有限集合。データ p はディリクレ(2,...,2)、生成器は q = softmax(t)、t ~ N(0, I)。シード 3 個。
     識別器は点ごとのロジットを持つ表で、ニュートン法で最大化する（D* の公式は使わない）。
     合否: |max V - (2JS - log4)| <= 1e-10。識別器を止めた生成器の勾配と 2JS の中心差分の相対誤差 <= 1e-6。
           刻み h=0.01 の1歩で、2JS の変化 d が |d + h|g|^2| <= 0.1 h|g|^2。
           標本 n=200000 ずつの V の推定値は |V^ - V| <= 3.14 SE（3 比較、両側 0.005/3）かつ SE <= 0.02|V|。
     失敗条件: 上のどれかが外れること。外れても乱数の種や基準は変えない。

出力は sim_ch08_output.txt（版と数値）と ../figs/ の3枚の図。
"""
import pathlib
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
FIGS.mkdir(exist_ok=True)
LOG2 = np.log(2.0)
lines = []
failed = []


def out(s=""):
    print(s)
    lines.append(s)


def check(name, ok):
    out(f"  [{'合格' if ok else '不合格'}] {name}")
    if not ok:
        failed.append(name)


out(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}")

# ---------- (ア) ----------
out("(ア) 2つの分布を離す")
SD = 0.5
x = np.linspace(-14.0, 24.0, 190001)
dx = x[1] - x[0]


def dens(z):
    c = 1.0 / (SD * np.sqrt(2 * np.pi))
    return 0.5 * c * (np.exp(-0.5 * ((z + 2) / SD) ** 2) + np.exp(-0.5 * ((z - 2) / SD) ** 2))


def ddens(z):
    c = 1.0 / (SD * np.sqrt(2 * np.pi))
    return 0.5 * c * sum(-(z - m) / SD**2 * np.exp(-0.5 * ((z - m) / SD) ** 2) for m in (-2, 2))


def integral(f):
    return float((f.sum() - 0.5 * (f[0] + f[-1])) * dx)


def xlog(a, b):
    """a*log(b)（a=0 なら 0）"""
    r = np.zeros_like(a)
    m = a > 0
    r[m] = a[m] * np.log(b[m])
    return r


def js(t):
    p, q = dens(x), dens(x - t)
    s = p + q
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (integral(xlog(p, 2 * p / s)) + integral(xlog(q, 2 * q / s)))


def w1(t):
    F = np.concatenate([[0.0], np.cumsum(0.5 * (dens(x)[1:] + dens(x)[:-1]) * dx)])
    G = np.concatenate([[0.0], np.cumsum(0.5 * (dens(x - t)[1:] + dens(x - t)[:-1]) * dx)])
    return integral(np.abs(F - G))


def dJS2(t):
    p, q = dens(x), dens(x - t)
    dq = -ddens(x - t)
    m = (q > 0) & (p + q > 0)
    f = np.zeros_like(x)
    f[m] = dq[m] * np.log(2 * q[m] / (p[m] + q[m]))
    return integral(f)


ts = np.round(np.arange(0.0, 10.01, 0.1), 10)
J = np.array([js(t) for t in ts])
W = np.array([w1(t) for t in ts])
for t in (0.5, 1, 2, 3, 4, 5, 6, 8, 10):
    i = int(round(t * 10))
    out(f"  t={t:4.1f}  JS={J[i]:.6f}  W1={W[i]:.6f}  d(2JS)/dt={dJS2(t):+.6f}")
check("W1 = t", np.max(np.abs(W - ts)) <= 1e-6)
fd = [abs((2 * js(t + 1e-4) - 2 * js(t - 1e-4)) / 2e-4 - dJS2(t)) for t in (0.5, 1, 2, 3, 4.5, 6)]
out(f"  2JS の傾きの式と中心差分の差の最大 {max(fd):.2e}")
check("2JS の傾きの式", max(fd) <= 1e-5)
check("0 <= JS <= log2", J.min() >= -1e-9 and J.max() <= LOG2 + 1e-9)
check("JS(10) は log2", js(10.0) >= LOG2 - 1e-6)
check("t=4 付近で JS が極小", js(4) < js(3) and js(4) < js(5))

fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.5))
ax[0].plot(ts, J, color="#1F4E79")
ax[0].axhline(LOG2, color="gray", ls=":", lw=1)
ax[0].text(0.2, LOG2 - 0.07, r"$\log 2$", color="gray")
ax[0].set_title(r"$\mathrm{JS}(P,Q_\theta)$")
ax[1].plot(ts, W, color="#B35C00")
ax[1].set_title(r"$W_1(P,Q_\theta)$")
for a in ax:
    a.set_xlabel(r"$\theta$")
fig.tight_layout()
fig.savefig(FIGS / "ch08_jsw1.pdf")
plt.close(fig)

# 最適な識別器の図（t=3）
xx = np.linspace(-4.5, 7.0, 600)
p, q = dens(xx), dens(xx - 3.0)
fig, ax = plt.subplots(figsize=(6.4, 2.4))
ax.plot(xx, p, color="#1F4E79", label=r"$p$")
ax.plot(xx, q, color="#B35C00", ls="--", label=r"$q$")
ax.plot(xx, p / (p + q), color="#2E6B30", lw=2, label=r"$D^*=p/(p+q)$")
ax.set_xlabel(r"$x$")
ax.set_ylim(0, 1.08)
ax.legend(frameon=False, fontsize=9, loc="center right")
fig.tight_layout()
fig.savefig(FIGS / "ch08_dstar.pdf")
plt.close(fig)

# ---------- (イ) ----------
out("(イ) 双線形ゲームの3つの更新")
h, K = 0.1, 200
A_sim = np.array([[1, -h], [h, 1]])
A_alt = np.array([[1, -h], [h, 1 - h * h]])
A_ext = np.array([[1 - h * h, -h], [h, 1 - h * h]])
errs = []
traj = None
for ss in np.random.SeedSequence(801).spawn(3):
    rng = np.random.default_rng(ss)
    ang = rng.uniform(0, 2 * np.pi)
    z0 = np.array([np.cos(ang), np.sin(ang)])
    paths = {}
    for name, A in (("sim", A_sim), ("alt", A_alt), ("ext", A_ext)):
        z = [z0]
        for _ in range(K):
            xk, yk = z[-1]
            if name == "sim":
                z.append(np.array([xk - h * yk, yk + h * xk]))
            elif name == "alt":
                xn = xk - h * yk
                z.append(np.array([xn, yk + h * xn]))
            else:
                xm, ym = xk - h * yk, yk + h * xk
                z.append(np.array([xk - h * ym, yk + h * xm]))
        paths[name] = np.array(z)
    k = np.arange(K + 1)
    r = {n: np.linalg.norm(v, axis=1) for n, v in paths.items()}
    errs.append(np.max(np.abs(r["sim"] / (1 + h * h) ** (k / 2) - 1)))
    I = (paths["alt"] ** 2).sum(1) - h * paths["alt"].prod(1)
    errs.append(np.max(np.abs(I / I[0] - 1)))
    errs.append(np.max(np.abs(r["ext"] / (1 - h * h + h**4) ** (k / 2) - 1)))
    out(f"  最終の距離  同時 {r['sim'][-1]:.4f}  交互 {r['alt'][-1]:.4f}  外勾配 {r['ext'][-1]:.4f}")
    if traj is None:
        traj = paths
out(f"  相対誤差の最大 {max(errs):.2e}")
check("3つの更新が理論と一致", max(errs) <= 1e-9)

fig, ax = plt.subplots(figsize=(3.6, 3.6))
for name, col, ls, lab in (("sim", "#A12A2A", "-", "simultaneous"), ("alt", "#1F4E79", "--", "alternating"),
                           ("ext", "#2E6B30", "-", "extragradient")):
    ax.plot(traj[name][:, 0], traj[name][:, 1], color=col, ls=ls, lw=1.1, label=lab)
ax.plot(*traj["sim"][0], "ko", ms=4)
ax.plot(0, 0, "k+", ms=9)
ax.set_aspect("equal")
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-3.2, 3.9)
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig(FIGS / "ch08_game.pdf")
plt.close(fig)

# ---------- (ウ) ----------
out("(ウ) 5点の GAN")


def softmax(t):
    e = np.exp(t - t.max())
    return e / e.sum()


def js_d(p, q):
    m = (p + q) / 2
    return 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))


def best_table(p, q):
    a = np.zeros_like(p)
    for _ in range(100):
        s = 1 / (1 + np.exp(-a))
        g = p * (1 - s) - q * s
        a += np.clip(g / ((p + q) * s * (1 - s)), -1, 1)
    return a


def value(p, q, a):
    return float(np.sum(p * -np.logaddexp(0, -a)) + np.sum(q * -np.logaddexp(0, a)))


for i, ss in enumerate(np.random.SeedSequence(802).spawn(3)):
    rng = np.random.default_rng(ss)
    p = rng.dirichlet(np.full(5, 2.0))
    t = rng.standard_normal(5)
    q = softmax(t)
    a = best_table(p, q)
    V = value(p, q, a)
    theory = 2 * js_d(p, q) - np.log(4)
    f = -np.logaddexp(0, a)  # log(1-D)
    g = q * (f - q @ f)  # D を止めた生成器の勾配
    gfd = np.array([(2 * js_d(p, softmax(t + 1e-5 * e)) - 2 * js_d(p, softmax(t - 1e-5 * e))) / 2e-5
                    for e in np.eye(5)])
    rel = np.linalg.norm(g - gfd) / np.linalg.norm(gfd)
    step = 0.01
    q1 = softmax(t - step * g)
    V1 = value(p, q1, best_table(p, q1))
    d = V1 - V
    pred = -step * np.dot(g, g)
    n = 200000
    u = -np.logaddexp(0, -a)[rng.choice(5, n, p=p)]
    v = f[rng.choice(5, n, p=q)]
    Vhat = u.mean() + v.mean()
    se = np.sqrt(u.var(ddof=1) / n + v.var(ddof=1) / n)
    out(f"  seed{i}: V={V:.10f}  理論={theory:.10f}  勾配の相対差={rel:.1e}  1歩の変化={d:.6e} (予測 {pred:.6e})")
    out(f"         標本推定 {Vhat:.5f} ± {se:.5f}（差 {abs(Vhat - V) / se:.2f} SE）")
    check(f"seed{i} 最大値", abs(V - theory) <= 1e-10)
    check(f"seed{i} 勾配", rel <= 1e-6)
    check(f"seed{i} 1歩", abs(d - pred) <= 0.1 * abs(pred) and abs(V1 - 2 * js_d(p, q1) + np.log(4)) <= 1e-10)
    check(f"seed{i} 標本", abs(Vhat - V) <= 3.14 * se and se <= 0.02 * abs(V))

out("結果: " + ("すべて合格" if not failed else f"不合格 {failed}"))
(HERE / "sim_ch08_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.exit(1 if failed else 0)
