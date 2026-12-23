# -*- coding: utf-8 -*-
"""設計書 S6（PR9 第4章）命題4.1 で可積分性の仮定を外した反例の数値確認。

dX = (1+X^2) dW、phi(x) = x は L phi = 0 を満たす（固有値 0）。
定常分布は密度が (1+x^2)^{-2} に比例し、phi は L^2(mu) に属するが
int (phi')^2 sigma^2 dmu = int dx = infinity で仮定が破れる。
E_x[X_t] が x から 0 に向かって減ることを、2通りで確かめる。
(1) 後退方程式を y = arctan x の座標で陰的に解く（x = +-infinity は流入境界）。
(2) y = arctan X の SDE  dy = -tan(y) dt + dW  を刻み幅を変えて Euler 法で進める。
"""
import numpy as np
from scipy.linalg import solve_banded


def pde(x0=1.0, times=(0.25, 0.5, 1.0, 2.0), m=1200, dt=1e-3):
    # Y = arctan X の生成作用素: (1/2) d^2/dy^2 - tan(y) d/dy、速度測度の密度 2 cos^2 y。
    # 有限体積: (1/(2 cos^2 y)) d/dy( cos^2 y du/dy )。端の面では cos^2 = 0（流束 0）。
    # 初期値 tan(y) は端で発散するので、|x| <= K で切断し K を増やして極限を見る。
    h = np.pi / m
    y = -np.pi / 2 + (np.arange(m) + 0.5) * h
    yf = -np.pi / 2 + np.arange(m + 1) * h
    c = np.cos(y) ** 2
    cf = np.cos(yf) ** 2
    cf[0] = cf[-1] = 0.0
    lo = cf[:-1] / (2 * c * h * h)
    up = cf[1:] / (2 * c * h * h)
    ab = np.zeros((3, m))
    ab[0, 1:] = -dt * up[:-1]
    ab[1] = 1 + dt * (lo + up)
    ab[2, :-1] = -dt * lo[1:]
    out = {}
    for K in (10.0, 100.0, 1000.0):
        u = np.clip(np.tan(y), -K, K)
        t = 0.0
        res = []
        for T in times:
            while t < T - 1e-12:
                u = solve_banded((1, 1), ab, u)
                t += dt
            res.append(float(np.interp(np.arctan(x0), y, u)))
        out[K] = res
    return out


def mc(x0=1.0, T=1.0, n=20_000, seed=20261224):
    res = []
    for k, h in enumerate((4e-3, 2e-3)):
        rng = np.random.default_rng([seed, k])
        y = np.full(n, np.arctan(x0))
        for _ in range(int(round(T / h))):
            # 端点 +-pi/2 の近くの強いドリフトは半陰的に扱う（反発項 -tan y）
            z = y + np.sqrt(h) * rng.standard_normal(n)
            w = z.copy()
            for _ in range(6):   # w + h tan(w) = z を Newton 法で解く
                w = np.clip(w, -np.pi / 2 + 1e-9, np.pi / 2 - 1e-9)
                w = w - (w + h * np.tan(w) - z) / (1 + h / np.cos(w) ** 2)
            y = np.clip(w, -np.pi / 2 + 1e-9, np.pi / 2 - 1e-9)
        s = np.sin(y)            # 有界な汎関数で両者を照合する
        res.append((h, s.mean(), s.std() / np.sqrt(n)))
    return res


def pde_sin(x0=1.0, T=1.0, m=1200, dt=1e-3):
    h = np.pi / m
    y = -np.pi / 2 + (np.arange(m) + 0.5) * h
    yf = -np.pi / 2 + np.arange(m + 1) * h
    c = np.cos(y) ** 2
    cf = np.cos(yf) ** 2
    cf[0] = cf[-1] = 0.0
    lo = cf[:-1] / (2 * c * h * h)
    up = cf[1:] / (2 * c * h * h)
    ab = np.zeros((3, m))
    ab[0, 1:] = -dt * up[:-1]
    ab[1] = 1 + dt * (lo + up)
    ab[2, :-1] = -dt * lo[1:]
    u = np.sin(y)
    for _ in range(int(round(T / dt))):
        u = solve_banded((1, 1), ab, u)
    return float(np.interp(np.arctan(x0), y, u))


if __name__ == '__main__':
    print('E_1[X_t] (t=0.25,0.5,1,2), truncation K:')
    for K, r in pde().items():
        print(f'  K={K:6.0f}', ['%.4f' % v for v in r])
    print('check with sin(arctan X_1): pde %.4f' % pde_sin(), 'mc',
          ['h=%g %.4f+-%.4f' % r for r in mc()])
