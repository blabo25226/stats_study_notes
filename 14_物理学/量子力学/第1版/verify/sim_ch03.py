"""第3章の数値実験。numpy と scipy だけを使う。

合格基準と失敗条件（実行する前に書いた。結果を見て変えない）
(i) 区間 [0,1] の -i d/dx を、境界条件 psi(1)=e^{i theta} psi(0) を入れた中点差分
    -i(psi_{j+1}-psi_j)/h = lambda (psi_{j+1}+psi_j)/2 で近似する。theta = 0, 1, 2.5、
    分割数 N = 65, 129, 257, 513, 1025（奇数にして -1 がずらし行列の固有値にならないようにする）。
    |theta+2 pi n| の小さい5個の固有値について、
    合格：隣り合う N の誤差の比から求めた次数がすべて 1.9〜2.1（厳密な値が 0 の固有値は次数を除く）、
          かつ N=1025 の最大誤差が 5e-4 未満。行列はエルミート。
    失敗条件：次数が 2 からずれる、偽の固有値が小さい方に混じる。
(ii) ガウス波束で |sigma_x sigma_k - 1/2| < 1e-8。ガウスでない波束（sech、x e^{-x^2/4}、
    2つの山の重ね合わせ、エルミート関数のランダムな重ね合わせ〔シード 1,2,3、各200個〕）では
    sigma_x sigma_k >= 1/2 - 1e-8。sech は pi/6、x e^{-x^2/4} は 3/2 と 1e-6 以内で一致する。
(iii) 負の対照：psi_m = e^{i m phi}/sqrt(2 pi) では sigma_phi が pi/sqrt(3) と 1e-6 以内、
    sigma_L < 1e-8 で、積は 1/2 より小さい。ランダムな周期状態（シード 1,2,3、各200個）では
    sigma_phi sigma_L >= |1 - 2 pi |psi(0)|^2| / 2 - 1e-8。
"""
import math
import sys

import numpy as np
import scipy
from scipy.special import eval_hermite, factorial, roots_legendre

PI = math.pi


def lattice(theta, N):
    h = 1.0 / N
    S = np.diag(np.ones(N - 1, complex), 1)
    S[-1, 0] = np.exp(1j * theta)
    I = np.eye(N)
    M = (2 / h) * (-1j) * (S - I) @ np.linalg.inv(S + I)
    assert np.abs(M - M.conj().T).max() < 1e-7 * np.abs(M).max(), "not hermitian"
    return np.linalg.eigvalsh((M + M.conj().T) / 2)


def part_i():
    Ns = [65, 129, 257, 513, 1025]
    for theta in (0.0, 1.0, 2.5):
        exact = sorted((theta + 2 * PI * n for n in range(-6, 7)), key=abs)[:5]
        errs = []
        for N in Ns:
            ev = lattice(theta, N)
            small = sorted(ev, key=abs)[:5]
            assert np.allclose(sorted(small), sorted(exact), atol=0.2), (theta, N, small)
            errs.append([abs(ev[np.argmin(abs(ev - lam))] - lam) for lam in exact])
        errs = np.array(errs)
        nz = [i for i, lam in enumerate(exact) if lam != 0]
        orders = np.log(errs[:-1, nz] / errs[1:, nz]) / np.log(np.array(Ns[1:]) / np.array(Ns[:-1]))[:, None]
        print(f"theta={theta}: order {orders.min():.3f}..{orders.max():.3f}, max err(N=1025)={errs[-1].max():.2e}")
        assert orders.min() >= 1.9 and orders.max() <= 2.1
        assert errs[-1].max() < 5e-4


L, NX = 40.0, 2 ** 14
X = np.linspace(-L, L, NX, endpoint=False)
DX = X[1] - X[0]
K = 2 * PI * np.fft.fftfreq(NX, DX)


def widths(psi):
    psi = psi / math.sqrt(np.sum(abs(psi) ** 2) * DX)
    px = abs(psi) ** 2 * DX
    mx = np.sum(X * px)
    sx = math.sqrt(np.sum((X - mx) ** 2 * px))
    pk = abs(np.fft.fft(psi)) ** 2
    pk /= pk.sum()
    mk = np.sum(K * pk)
    sk = math.sqrt(np.sum((K - mk) ** 2 * pk))
    return sx, sk


def hermite_fn(n, x):
    return eval_hermite(n, x) * np.exp(-x ** 2 / 2) / math.sqrt(2.0 ** n * factorial(n) * math.sqrt(PI))


def part_ii():
    g = np.exp(-(X - 0.3) ** 2 / 4 + 1.2j * X)
    sx, sk = widths(g)
    print(f"gauss: product {sx * sk:.12f}")
    assert abs(sx * sk - 0.5) < 1e-8
    for name, psi, exact in (("sech", 1 / np.cosh(X), PI / 6),
                             ("x gauss", X * np.exp(-X ** 2 / 4), 1.5)):
        sx, sk = widths(psi)
        print(f"{name}: product {sx * sk:.9f}")
        assert sx * sk >= 0.5 - 1e-8 and abs(sx * sk - exact) < 1e-6
    cat = np.exp(-(X - 3) ** 2 / 2) + np.exp(-(X + 3) ** 2 / 2)
    sx, sk = widths(cat)
    print(f"two peaks: product {sx * sk:.6f}")
    assert sx * sk >= 0.5 - 1e-8
    basis = np.array([hermite_fn(n, X) for n in range(6)])
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        low = min(np.prod(widths((rng.normal(size=6) + 1j * rng.normal(size=6)) @ basis)) for _ in range(200))
        print(f"seed {seed}: min product over 200 = {low:.6f}")
        assert low >= 0.5 - 1e-8


NODES, WEIGHTS = roots_legendre(200)
PHI = PI * (NODES + 1)
W = PI * WEIGHTS
M = np.arange(-5, 6)
E = np.exp(1j * np.outer(PHI, M)) / math.sqrt(2 * PI)


def angle_widths(c):
    c = c / np.linalg.norm(c)
    psi = E @ c
    dens = abs(psi) ** 2 * W
    mean = np.sum(PHI * dens)
    s_phi = math.sqrt(np.sum((PHI - mean) ** 2 * dens))
    p = abs(c) ** 2
    s_L = math.sqrt(max(np.sum(M ** 2 * p) - np.sum(M * p) ** 2, 0.0))
    psi0 = abs(c.sum()) ** 2 / (2 * PI)
    return s_phi, s_L, abs(1 - 2 * PI * psi0) / 2


def part_iii():
    for m in (0, 2, -3):
        c = np.zeros(len(M), complex)
        c[m + 5] = 1
        s_phi, s_L, bound = angle_widths(c)
        assert abs(s_phi - PI / math.sqrt(3)) < 1e-6 and s_L < 1e-8 and s_phi * s_L < 0.5
        assert bound < 1e-12
    print(f"psi_m: sigma_phi={s_phi:.6f}, sigma_L={s_L:.1e}: naive bound 1/2 violated")
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        gap = []
        for _ in range(200):
            s_phi, s_L, bound = angle_widths(rng.normal(size=11) + 1j * rng.normal(size=11))
            gap.append(s_phi * s_L - bound)
        print(f"seed {seed}: min (lhs - rhs) over 200 = {min(gap):.4f}")
        assert min(gap) >= -1e-8


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}")
    part_i()
    part_ii()
    part_iii()
    print("sim_ch03: ALL PASS")
