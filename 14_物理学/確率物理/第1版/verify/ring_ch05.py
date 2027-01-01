"""第5章の環の模型（一定の力と周期ポテンシャル）の共通部分。

単位は k_BT=1、γ=1（したがって D=1）、長さは角度（周期 2π）。
dX = f(X) dt + sqrt(2D) dW、f = F + U0 sin x（U = U0 cos x）。
生成作用素 L g = f g' + D g'' を、フーリエ基底 e^{inx}（|n|<=N）の行列にする。
速度の相関の滑らかな部分 c(τ) と応答の滑らかな部分 r(τ) は、本文の定理の定義どおり
    r(τ) = <(P_τ f)'>_π / γ,  c(τ) = Cov(f(X_τ), f(X_0)) + 2 k_BT r(τ)。
"""
import numpy as np

D, G, KT = 1.0, 1.0, 1.0


class Ring:
    def __init__(self, F, U0, N=32):
        self.F, self.U0, self.N = F, U0, N
        n = np.arange(-N, N + 1)
        M = len(n)
        self.n = n
        L = np.zeros((M, M), complex)
        for j, m in enumerate(n):          # g = e^{imx}
            L[j, j] += 1j * m * F - D * m**2
            # sin x * i m e^{imx} = (m/2)(e^{i(m+1)x} - e^{i(m-1)x})
            if j + 1 < M:
                L[j + 1, j] += U0 * m / 2
            if j - 1 >= 0:
                L[j - 1, j] -= U0 * m / 2
        self.L = L
        # mu_m = ∫π e^{imx} dx。全ての m で (mu^T L)_m = 0、mu_0 = 1
        A = L.T.copy()
        b = np.zeros(M, complex)
        A[N, :] = 0
        A[N, N] = 1
        b[N] = 1
        self.mu = np.linalg.solve(A, b)
        f = np.zeros(M, complex)           # f の係数
        f[N] = F
        f[N + 1] += U0 / 2j
        f[N - 1] -= U0 / 2j
        self.f = f
        self.vs = float(np.real(self.mu @ f))
        self.g0 = f.copy()
        self.g0[N] -= self.vs

    def mean(self, h):
        return self.mu @ h

    def _cr(self, h):
        """h = (P g0 またはその積分) の係数から c, r を作る。"""
        N = self.N
        r = self.mean(1j * self.n * h) / G
        cov = 0.0
        for j in range(len(self.n)):
            # h_m g0_k は e^{i(m+k)x}
            for k in (-1, 0, 1):
                idx = j + k + N - N
                if 0 <= idx < len(self.n):
                    cov += h[j] * self.g0[N + k] * self.mu[idx]
        return cov + 2 * KT * r, r

    def cr_hat(self, w):
        """∫0^∞ c(τ)e^{iωτ}dτ と ∫0^∞ r(τ)e^{iωτ}dτ（ω≠0 または平均0の部分で解く）。"""
        M = len(self.n)
        A = self.L + 1j * w * np.eye(M)
        b = -self.g0.copy()
        if abs(w) < 1e-9:                  # ω=0 は平均0の解を選ぶ
            A = np.vstack([A, self.mu])
            b = np.append(b, 0)
            h = np.linalg.lstsq(A, b, rcond=None)[0]
        else:
            h = np.linalg.solve(A, b)
            h[self.N] -= self.mean(h)
        return self._cr(h)

    def spectra(self, w):
        """両側の速度スペクトル C~(ω) と 2 k_BT Re R~(ω)。"""
        ch, rh = self.cr_hat(w)
        return 2 * D + 2 * ch.real, 2 * KT * (1 / G + rh.real)

    def heat_rate(self):
        return self.F * self.vs
