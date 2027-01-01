"""第7章の数値実験（剛体の回転）。乱数は使わない。NumPy だけで計算する。

目的と比べる理論値、合否の基準（実行の前に固定し、結果を見て変えない）
(i) 自由な剛体 I=(1,2,3)、初期値 Ω=(0.001, 1, 0.001)、t<=150。
    a. 運動エネルギー K と |M|^2 の相対的なずれの最大 < 1e-8。
    b. Ω2 の符号が変わる間隔の平均と、楕円積分の式の半周期との相対差 < 1e-4。
    c. 初めの立ち上がりで sqrt(Ω1^2+Ω3^2) の対数の傾きと λ の相対差 < 1e-2
       （当てはめる範囲は 0.02 以上 0.05 以下）。
(ii) 重いこま I=1, I3=0.5, mgl=1（境目は M3=2）。傾き θ0=0.01 と 0.0025 で、
    こまを鉛直軸のまわりの歳差なしで放す。M3=1.9, 2.0, 2.1、t<=600。
    a. 傾きの最大から出した 1-cosθ と、3次式の根の相対差 < 1e-3。
    b. M3=1.9 では θ の最大 > 0.5 rad、M3=2.1 では θ の最大 < 0.05 rad。
    c. M3=2.0 では、θ0 を 1/4 にすると θ の最大は約 1/2 倍（0.45〜0.55）。
(iii) 負の対照：最大・最小の軸の近く Ω=(1,0.001,0.001)、(0.001,0.001,1) から
    始めると、t<=150 で |Ω - e_k| は初めの値の5倍を超えない。
失敗条件：上のどれかを外せば不合格で、非 0 で終わる。
中間の軸では (iii) の性質は成り立たない（これは合わなくて正しい対照である）。
向きの更新は回転行列の指数写像を使う4次の方法（ルンゲ・クッタ・ムンテカース法）で行い、
R^T R - E の大きさを報告する。

図のデータ（角運動量の球面の軌道）も ../figs に書き出す。
"""
import pathlib
import sys

import numpy as np

FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
Z = np.array([0.0, 0.0, 1.0])
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("pass " if cond else "FAIL ") + name)


def expso3(v):
    """回転ベクトル v（形 (n,3)）の指数写像（ロドリゲスの公式）。"""
    th = np.linalg.norm(v, axis=1)
    small = th < 1e-4
    t = np.where(small, 1.0, th)
    a = np.where(small, 1 - th**2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - th**2 / 24, (1 - np.cos(t)) / t**2)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + a[:, None, None] * K + b[:, None, None] * (K @ K)


def cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def back_rotate(v, g):
    """exp([v])^T g を行列を作らずに計算する。"""
    th2 = (v * v).sum(axis=1, keepdims=True)
    th = np.sqrt(th2)
    t = np.where(th < 1e-4, 1.0, th)
    a = np.where(th < 1e-4, 1 - th2 / 6, np.sin(t) / t)
    b = np.where(th < 1e-4, 0.5 - th2 / 24, (1 - np.cos(t)) / t**2)
    return (1 - b * th2) * g - a * cross(v, g) + b * v * (v * g).sum(axis=1, keepdims=True)


def run(R0, W0, I, mgl, h, n):
    """I Ω' + Ω×(IΩ) = mgl γ×e3、R' = R[Ω]×、γ = R^T z。n ステップの履歴を返す。"""
    R, W = R0.copy(), W0.copy()
    hist_W = np.empty((n + 1,) + W.shape)
    hist_g = np.empty_like(hist_W)
    hist_W[0], hist_g[0] = W, R[:, 2, :]
    e3 = np.broadcast_to(Z, W.shape)
    for k in range(n):
        g0 = R[:, 2, :]  # R^T z は R の第3行

        def f(v, w):
            g = back_rotate(v, g0) if mgl else g0
            dw = (mgl * cross(g, e3) - cross(w, I * w)) / I
            dv = w + 0.5 * cross(v, w) + cross(v, cross(v, w)) / 12
            return dv, dw

        v0 = np.zeros_like(W)
        a1, b1 = f(v0, W)
        a2, b2 = f(h / 2 * a1, W + h / 2 * b1)
        a3, b3 = f(h / 2 * a2, W + h / 2 * b2)
        a4, b4 = f(h * a3, W + h * b3)
        R = R @ expso3(h / 6 * (a1 + 2 * a2 + 2 * a3 + a4))
        W = W + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        hist_W[k + 1], hist_g[k + 1] = W, R[:, 2, :]
    ortho = np.abs(R.transpose(0, 2, 1) @ R - np.eye(3)).max()
    return hist_W, hist_g, R, ortho


def ellipk(k2):
    """第1種完全楕円積分 K(k)（k2=k^2）。算術幾何平均による。"""
    a, b = 1.0, np.sqrt(1 - k2)
    while abs(a - b) > 1e-15 * a:
        a, b = (a + b) / 2, np.sqrt(a * b)
    return np.pi / (2 * a)


print("numpy", np.__version__, "python", sys.version.split()[0])

# ---- (i), (iii) 自由な剛体 ----
I = np.array([1.0, 2.0, 3.0])
eps, h, n = 1e-3, 0.01, 15000
W0 = np.array([[eps, 1.0, eps], [1.0, eps, eps], [eps, eps, 1.0]])
R0 = np.tile(np.eye(3), (3, 1, 1))
W, _, R, ortho = run(R0, W0, I, 0.0, h, n)
t = h * np.arange(n + 1)
K = 0.5 * (I * W**2).sum(axis=2)
M2 = ((I * W) ** 2).sum(axis=2)
dK = np.abs(K / K[0] - 1).max()
dM = np.abs(M2 / M2[0] - 1).max()
print(f"drift K {dK:.2e}  |M|^2 {dM:.2e}  |R^TR-E| {ortho:.2e}")
space = np.einsum("nij,nj->ni", R, I * W[-1])
print(f"空間の角運動量 R M の t=150 でのずれ {np.abs(space - I * W0).max():.2e}")
check("(i-a) conservation", dK < 1e-8 and dM < 1e-8)

k_, m2 = K[0, 0], M2[0, 0]
A = (2 * k_ * I[2] - m2) / (I[1] * (I[2] - I[1]))
B = (m2 - 2 * k_ * I[0]) / (I[1] * (I[1] - I[0]))
mu = np.sqrt((I[2] - I[1]) * (I[1] - I[0]) / (I[0] * I[2]))
half = 2 * ellipk(A / B) / (mu * np.sqrt(B))
y = W[:, 0, 1]
idx = np.nonzero(np.sign(y[1:]) != np.sign(y[:-1]))[0]
zeros = t[idx] - y[idx] * h / (y[idx + 1] - y[idx])
gaps = np.diff(zeros)
print(f"half period: numeric {gaps.mean():.6f} (count {len(gaps)}), formula {half:.6f}; "
      f"approx {2 / mu * np.log(4 / np.sqrt(1 - A / B)):.6f}")
check("(i-b) half period", len(gaps) >= 2 and abs(gaps.mean() / half - 1) < 1e-4)

lam = mu * 1.0
r = np.hypot(W[:, 0, 0], W[:, 0, 2])
first = np.argmax(r > 0.05)
sel = (r[:first] >= 0.02)
slope = np.polyfit(t[:first][sel], np.log(r[:first][sel]), 1)[0]
print(f"growth rate: numeric {slope:.6f}, formula {lam:.6f}")
check("(i-c) growth rate", abs(slope / lam - 1) < 1e-2)

for col, axis in ((1, 0), (2, 2)):
    e = np.zeros(3)
    e[axis] = 1
    d = np.linalg.norm(W[:, col] - e, axis=1)
    print(f"axis e{axis + 1}: max distance {d.max():.4e}, initial {d[0]:.4e}")
    check(f"(iii) axis e{axis + 1}", d.max() <= 5 * d[0])

# ---- (ii) 重いこま ----
I = np.array([1.0, 1.0, 0.5])
mgl, h, n = 1.0, 0.02, 30000
cases = [(M3, th0) for M3 in (1.9, 2.0, 2.1) for th0 in (0.01, 0.0025)]
R0 = np.array([[[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]] for _, a in cases])
W0 = np.array([[0.0, 0.0, M3 / I[2]] for M3, _ in cases])
W, g, R, ortho = run(R0, W0, I, mgl, h, n)
xmax = (1 - g[:, :, 2]).max(axis=0)
thmax = {}
rel_all = []
for i, (M3, th0) in enumerate(cases):
    lam = M3**2 / (2 * I[0] * mgl)
    u0 = np.cos(th0)
    u1 = (lam - np.sqrt(lam**2 - 4 * lam * u0 + 4)) / 2
    rel = xmax[i] / (1 - u1) - 1
    rel_all.append(abs(rel))
    thmax[(M3, th0)] = np.arccos(1 - xmax[i])
    print(f"M3={M3} th0={th0}: theta_max {thmax[(M3, th0)]:.5f} "
          f"theory {np.arccos(u1):.5f} rel {rel:.1e}")
print(f"|R^TR-E| {ortho:.2e}")
check("(ii-a) turning point", max(rel_all) < 1e-3)
check("(ii-b) below/above", all(thmax[(1.9, a)] > 0.5 and thmax[(2.1, a)] < 0.05 for a in (0.01, 0.0025)))
ratio = thmax[(2.0, 0.0025)] / thmax[(2.0, 0.01)]
print(f"M3=2.0 ratio {ratio:.4f}")
check("(ii-c) sqrt scaling", 0.45 < ratio < 0.55)

# ---- 図のデータ：角運動量の球面 |M|=1 の上の軌道 (I=1,2,3) ----
az, el = np.radians(35), np.radians(22)
view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
right = np.array([-np.sin(az), np.cos(az), 0.0])
up = np.cross(view, right)
inv = 1 / np.array([1.0, 2.0, 3.0])
s = np.linspace(0, 2 * np.pi, 361)


def write(name, curves):
    """見える側の点だけを書く。曲線の切れ目は空行にする。"""
    lines = ["x y"]
    for P in curves:
        vis = P @ view >= -1e-9
        for p, v in zip(P, vis):
            lines.append(f"{p @ right:.4f} {p @ up:.4f}" if v else "nan nan")
        lines.append("nan nan")
    (FIGS / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def loop(axis, level, sign):
    """2K=level の軌道（主軸 axis のまわり、sign の側）。"""
    i, j = [k for k in range(3) if k != axis]
    c = level - inv[axis]
    P = np.zeros((len(s), 3))
    P[:, i] = np.sqrt(c / (inv[i] - inv[axis])) * np.cos(s)
    P[:, j] = np.sqrt(c / (inv[j] - inv[axis])) * np.sin(s)
    P[:, axis] = sign * np.sqrt(np.clip(1 - P[:, i]**2 - P[:, j]**2, 0, None))
    assert np.allclose((P**2 * inv).sum(axis=1), level)
    return P


write("ch07_sphere_min.dat", [loop(0, lv, sg) for lv in (0.95, 0.82, 0.65) for sg in (1, -1)])
write("ch07_sphere_max.dat", [loop(2, lv, sg) for lv in (0.35, 0.39, 0.45) for sg in (1, -1)])
sep = []
for sg in (1, -1):
    # M1^2 (1/I1-1/I2) = M3^2 (1/I2-1/I3)
    u = np.array([np.sqrt(inv[1] - inv[2]), 0, sg * np.sqrt(inv[0] - inv[1])])
    u /= np.linalg.norm(u)
    sep.append(np.cos(s)[:, None] * u + np.sin(s)[:, None] * np.array([0.0, 1.0, 0.0]))
    assert np.allclose((sep[-1]**2 * inv).sum(axis=1), inv[1])
write("ch07_sphere_sep.dat", sep)
for i, name in enumerate(("e1", "e2", "e3")):
    e = np.eye(3)[i]
    print(name, "screen", np.round([e @ right, e @ up, e @ view], 3))

print("OK" if ok else "NG")
sys.exit(0 if ok else 1)
