"""第5章の演習 D1(4) の数値実験。外力を加えた系の位相と、位相だけの模型を比べる。
    python sim_ch05.py

系は演習 C2 の平面の部分（c=1）に eps*(0, sin t) を加えたもの。出発点は (1,0)。
もとの系の位相は theta + c*log r、模型は Theta' = 1 + eps * Z(Theta)・g(t)、Theta(0)=0。
合否の基準（実行の前に決めた）: eps=0.1,0.05,0.025、0<=t<=1/eps の位相の差の最大値の、
両対数の傾きが 1±0.3 なら「この時間幅で誤差は eps の1次」と書く。
乱数は使わない。刻みは 4次のルンゲ・クッタ法で h<=0.01。刻みを半分にして差の最大値の変化も確かめる。
基準をみたさないときは非0で終了する。
"""
import numpy as np

C, NU = 1.0, 1.0


def rhs(t, u, eps):
    x, y, th = u
    r2 = x * x + y * y
    w = 1 + C * (r2 - 1)
    f = np.sin(NU * t)
    return np.array([
        x * (1 - r2) - y * w,
        y * (1 - r2) + x * w + eps * f,
        1 + eps * (C * np.sin(th) + np.cos(th)) * f,
    ])


def max_gap(eps, h):
    n = int(np.ceil(1 / eps / h))
    h = 1 / eps / n
    u = np.array([1.0, 0.0, 0.0])
    t, angle, prev, gap = 0.0, 0.0, 0.0, 0.0
    for _ in range(n):
        k1 = rhs(t, u, eps)
        k2 = rhs(t + h / 2, u + h / 2 * k1, eps)
        k3 = rhs(t + h / 2, u + h / 2 * k2, eps)
        k4 = rhs(t + h, u + h * k3, eps)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        a = np.arctan2(u[1], u[0])
        angle += (a - prev + np.pi) % (2 * np.pi) - np.pi  # 偏角を連続につなぐ
        prev = a
        phase = angle + C * 0.5 * np.log(u[0] ** 2 + u[1] ** 2)
        gap = max(gap, abs(phase - u[2]))
    return gap


eps_list = [0.1, 0.05, 0.025]
gaps = []
for eps in eps_list:
    g1, g2 = max_gap(eps, 0.01), max_gap(eps, 0.005)
    print("eps=%.3f max gap=%.6e (half step %.6e)" % (eps, g1, g2))
    assert abs(g1 - g2) < 0.01 * g2
    gaps.append(g2)
slope = np.polyfit(np.log(eps_list), np.log(gaps), 1)[0]
print("slope", slope)
assert abs(slope - 1) <= 0.3
print("sim_ch05: OK")
