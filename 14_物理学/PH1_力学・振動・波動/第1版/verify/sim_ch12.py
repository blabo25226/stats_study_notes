"""第12章の数値実験と図（決定論的。乱数は使わない）。

目的: 深水波の分散関係 ω=sgn(q)√(g|q|)（g=1 の無次元量）の波束を FFT で時間発展させ、
      重心と幅を本文の定理（重心と分散の公式）とガウス波束の近似公式に比べる。
      停留位相法の主要項も比べる。
理論値: 重心 = t<ω'>、分散 = Δx(0)^2 + t^2 Var(ω')（本文の定理12.4）、
        近似 Δx(t)^2 = l^2 + (B t/(2 l))^2（B=ω''(q0)=-1/4、l=8）。
離散化: 時間方向は Fourier 側で厳密（時間刻みなし）。空間は L=2048, N=2^14。
合否（結果を見る前に決めた）:
  (1) 重心と幅が定理の値と相対差 1e-6 以内。
  (2) dx を半分、L を2倍にしても重心と幅の変化が相対 1e-8 以内。
  (3) 停留位相法: 誤差×t が、最初の t の値を超えない（定理は O(1/t) を保証する）。
失敗条件の再現: L=512 の周期領域では t=600 で波束が回り込み、重心が定理と合わなくなる。
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = pathlib.Path(__file__).resolve().parent.parent / "figs"
L0, Q0, ELL = 2048.0, 1.0, 8.0
print("python", sys.version.split()[0], "numpy", np.__version__)


def omega(q):
    return np.sign(q) * np.sqrt(np.abs(q))


def evolve(L, N, t):
    x = (np.arange(N) - N // 2) * (L / N)
    q = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    f = np.exp(-x**2 / (4 * ELL**2)) * np.exp(1j * Q0 * x)
    u = np.fft.ifft(np.fft.fft(f) * np.exp(-1j * omega(q) * t))
    return x, u


def moments(x, u):
    p = np.abs(u) ** 2
    p = p / p.sum()
    m = (x * p).sum()
    return m, np.sqrt(((x - m) ** 2 * p).sum())


def theory(t):
    """|f^|^2 は平均 Q0、標準偏差 1/(2l) の正規密度の形。"""
    s = 1 / (2 * ELL)
    q = np.linspace(Q0 - 9 * s, Q0 + 9 * s, 20001)
    w = np.exp(-((q - Q0) ** 2) / (2 * s**2))
    w /= w.sum()
    v = 0.5 / np.sqrt(q)
    mv = (v * w).sum()
    return t * mv, np.sqrt(ELL**2 + t**2 * ((v - mv) ** 2 * w).sum())


ok = True
rows = []
for t in [0, 250, 500, 1000]:
    m, d = moments(*evolve(L0, 2**14, t))
    mt, dt = theory(t)
    approx = np.sqrt(ELL**2 + (0.25 * t / (2 * ELL)) ** 2)
    m2, d2 = moments(*evolve(L0, 2**15, t))
    m3, d3 = moments(*evolve(2 * L0, 2**15, t))
    ok &= abs(m - mt) <= 1e-6 * max(1, mt) and abs(d - dt) <= 1e-6 * dt
    ok &= max(abs(m2 - m), abs(m3 - m)) <= 1e-8 * max(1, mt) and max(abs(d2 - d), abs(d3 - d)) <= 1e-8 * d
    rows.append((t, m, mt, 0.5 * t, d, dt, approx))
    print(f"t={t:5d} center={m:.4f} theory={mt:.4f} vg*t={0.5*t:.1f} width={d:.4f} theory={dt:.4f} approx={approx:.4f}")

# 失敗条件の再現
m_bad, _ = moments(*evolve(512.0, 2**12, 600))
print(f"L=512,t=600: center={m_bad:.2f} theory={theory(600)[0]:.2f}")
ok &= abs(m_bad - theory(600)[0]) > 50

# 停留位相法（f^ はコンパクトな台の滑らかな関数）
qq = np.linspace(0.5, 1.5, 400001)[1:-1]
fh = np.exp(-1 / (1 - ((qq - 1) / 0.5) ** 2))
dq = qq[1] - qq[0]
v = 0.5  # q*=1
ts = [100, 200, 400, 800, 1600]
sp = []
for t in ts:
    exact = (fh * np.exp(1j * (qq * v - np.sqrt(qq)) * t)).sum() * dq / (2 * np.pi)
    w2 = -0.25
    lead = np.exp(-1.0) / np.sqrt(2 * np.pi * t * abs(w2)) * np.exp(1j * ((v - 1.0) * t) - 1j * np.sign(w2) * np.pi / 4)
    err = abs(exact - lead)
    sp.append((t, abs(exact), abs(lead), err))
    print(f"SP t={t:5d} |u|={abs(exact):.6e} lead={abs(lead):.6e} err={err:.3e} err*t={err*t:.3e} rel={err/abs(lead):.2e}")
ok &= all(e * t <= sp[0][3] * sp[0][0] for t, _, _, e in sp)

# 図1: 波束の動き（山と包み）
plt.rcParams.update({"font.size": 9, "font.family": ["Yu Gothic", "MS Gothic"], "axes.unicode_minus": False,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})
fig, ax = plt.subplots(3, 1, figsize=(6.3, 3.6), sharex=True)
for a, t, lab in zip(ax, [0.0, 2 * np.pi * 4, 2 * np.pi * 8], ["0", r"8\pi", r"16\pi"]):
    x, u = evolve(L0, 2**15, t)
    sel = (x > -25) & (x < 60)
    a.plot(x[sel], u.real[sel], color="#1F4E79", lw=1)
    a.plot(x[sel], np.abs(u)[sel], color="#B35C00", lw=1, ls="--")
    a.plot(x[sel], -np.abs(u)[sel], color="#B35C00", lw=1, ls="--")
    # 初めに x=0 にあった山（位相速度1で進む）を追う
    near = (x > t - 2.5) & (x < t + 2.5)
    xc = x[near][np.argmax(u.real[near])]
    a.plot([xc], [u.real[near].max()], "o", color="#A12A2A", ms=5)
    m, _ = moments(x, u)
    a.axvline(m, color="#555555", lw=0.8, ls=":")
    a.set_ylim(-1.15, 1.25)
    a.set_yticks([])
    a.text(0.99, 0.82, rf"$t={lab}$", transform=a.transAxes, ha="right")
    print(f"fig t={t:.2f} crest={xc:.2f} center={m:.2f}")
ax[-1].set_xlabel("x")
fig.tight_layout()
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "ch12_packet.pdf")

# 図2: 重心と幅（回り込みの失敗例を含む）
tt = np.linspace(0, 1000, 41)
a1 = [moments(*evolve(L0, 2**14, t)) for t in tt]
a2 = [moments(*evolve(512.0, 2**12, t)) for t in tt]
th = [theory(t) for t in tt]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.3))
ax[0].plot(tt, [r[0] for r in th], color="#555555", label="定理")
ax[0].plot(tt, [r[0] for r in a1], "o", ms=2.5, color="#1F4E79", label="L=2048")
ax[0].plot(tt, [r[0] for r in a2], "x", ms=3, color="#A12A2A", label="L=512")
ax[0].set_title("重心")
ax[0].legend(fontsize=7, frameon=False)
ax[1].plot(tt, [r[1] for r in th], color="#555555")
ax[1].plot(tt, [r[1] for r in a1], "o", ms=2.5, color="#1F4E79")
ax[1].plot(tt, np.sqrt(ELL**2 + (tt / 64) ** 2), ls="--", color="#B35C00", label="ガウス近似")
ax[1].set_title("幅")
ax[1].legend(fontsize=7, frameon=False)
ax[2].loglog(ts, [r[3] for r in sp], "o-", color="#1F4E79", label="誤差")
ax[2].loglog(ts, [r[2] for r in sp], "s-", color="#555555", label="主要項の大きさ")
ax[2].set_title("停留位相法")
ax[2].set_ylabel("大きさ（無次元）")
ax[2].legend(fontsize=7, frameon=False)
for a in ax:
    a.set_xlabel("t")
fig.tight_layout()
fig.savefig(FIG / "ch12_numerics.pdf")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
