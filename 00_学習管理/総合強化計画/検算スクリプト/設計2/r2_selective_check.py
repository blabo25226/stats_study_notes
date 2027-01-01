# ST1 第16章「選択後の推論」に書いた式と数値の検算。乱数シード 20261224。
#  1 最小のp値を選ぶときの過誤  2 上位を選ぶときの過大評価  3 予備検定で検定を切り替える手順の水準
#  4 選択した変数の通常の区間の被覆率(2変数の回帰。1次元の数値積分)  5 選択を条件とする区間(切断正規分布)
#  6 同時推論の分位点とその被覆率  7 標本分割の被覆率
import io, sys
import numpy as np
from scipy import stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
rng = np.random.default_rng(20261224)
N = stats.norm
ng = 0
def check(name, est, se, target, tol=0.0):
    global ng
    ok = abs(est - target) <= 4 * se + tol
    ng += not ok
    print(f"{'OK' if ok else 'NG'} {name}: 推定 {est:.4f} (SE {se:.4f}) 理論 {target:.4f}")
prop = lambda b: (b.mean(), np.sqrt(b.mean() * (1 - b.mean()) / b.size))

# 1. 独立な帰無仮説10個
b = rng.random((400000, 10)).min(1) < .05
check('最小のp値、K=10', *prop(b), 1 - .95**10)

# 2. 2個の最大値の期待値、および正規の事前分布の下での縮小(40候補から上位5件、tau=sigma=0.5)
x = rng.standard_normal((400000, 2)).max(1)
check('2個の最大値の期待値', x.mean(), x.std() / np.sqrt(x.size), 1 / np.sqrt(np.pi))
th = .5 * rng.standard_normal((50000, 40)); s = th + .5 * rng.standard_normal(th.shape)
ix = np.argsort(-s, 1)[:, :5]
S = np.take_along_axis(s, ix, 1).mean(1); T = np.take_along_axis(th, ix, 1).mean(1)
print('   上位5件: スコアの平均 %.3f、真値の平均 %.3f、縮小した値の平均 %.3f' % (S.mean(), T.mean(), S.mean() / 2))
d = T - S / 2
check('縮小した値と真値の差', d.mean(), d.std() / np.sqrt(d.size), 0)

# 3. 等分散の予備検定(両側F、5%)でStudentとWelchを切り替える。n=(10,40)、標準偏差(2,1)
R = 400000; n1, n2 = 10, 40
m1 = 2 / np.sqrt(n1) * rng.standard_normal(R); m2 = rng.standard_normal(R) / np.sqrt(n2)
v1 = 4 * rng.chisquare(n1 - 1, R) / (n1 - 1); v2 = rng.chisquare(n2 - 1, R) / (n2 - 1)
sp = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
rs = np.abs(m1 - m2) / np.sqrt(sp * (1 / n1 + 1 / n2)) > stats.t.isf(.025, n1 + n2 - 2)
se2 = v1 / n1 + v2 / n2; df = se2**2 / ((v1 / n1)**2 / (n1 - 1) + (v2 / n2)**2 / (n2 - 1))
rw = np.abs(m1 - m2) / np.sqrt(se2) > stats.t.isf(.025, df)
F = v1 / v2
pre = (F > stats.f.isf(.025, n1 - 1, n2 - 1)) | (F < stats.f.ppf(.025, n1 - 1, n2 - 1))
check('予備検定つき', *prop(np.where(pre, rw, rs)), .073, .001)
check('常にWelch', *prop(rw), .051, .001)
check('常にStudent', *prop(rs), .18, .003)

# 4. y=b1 x1+b2 x2+e、分散既知、x1とx2の相関 rho。|t2|>c なら2変数、そうでなければ x1 だけのモデルで b1 の95%区間を作る
z = N.isf(.025)
def cover(h, rho, c):                       # h は t2 の平均。(T1,T2) は相関 -rho の2変量正規
    r = np.sqrt(1 - rho**2); m = rho * h / r
    small = (N.cdf(c - h) - N.cdf(-c - h)) * (N.cdf(z - m) - N.cdf(-z - m))
    t = np.linspace(c, c + 12, 1201)
    f = lambda t: N.pdf(t - h) * (N.cdf((z + rho * (t - h)) / r) - N.cdf((-z + rho * (t - h)) / r))
    w = f(t) + f(-t); big = (t[1] - t[0]) * (w.sum() - (w[0] + w[-1]) / 2)
    return small + big
g = np.linspace(0, 6, 121)
for rho in (.5, .7, .9):
    for c, nm in ((np.sqrt(2), 'AIC'), (z, '5%検定')):
        v = [cover(h, rho, c) for h in g]; i = int(np.argmin(v))
        print(f'   相関 {rho} {nm}: 最小の被覆率 {v[i]:.3f} (h={g[i]:.2f})、h=0 で {v[0]:.3f}')
rho, c, h = .7, np.sqrt(2), 2.0              # モンテカルロで式を確かめる
t2 = h + rng.standard_normal(R); t1 = -rho * (t2 - h) + np.sqrt(1 - rho**2) * rng.standard_normal(R)
r = np.sqrt(1 - rho**2)
b1r = (t1 + rho * t2) / r                    # 小さいモデルの推定量を、その標準誤差で割ったもの(b1=0)
check('2変数の回帰の被覆率の式', *prop(np.where(np.abs(t2) > c, np.abs(t1) <= z, np.abs(b1r) <= z)), cover(h, rho, c))

# 5. 平均0の独立な正規10個から |y| が最大のものを選ぶ。通常の区間と、選択を条件とする p 値
K = 10; y = rng.standard_normal((200000, K)); j = np.abs(y).argmax(1); a = np.abs(y); top = a[np.arange(len(y)), j]
check('通常の区間の被覆率', *prop(top <= z), .95**10)
sec = np.partition(a, -2, 1)[:, -2]          # 2番目の絶対値。符号も条件に入れると [sec, inf) への切断
p = N.sf(top) / N.sf(sec)
check('条件つきp値の平均', p.mean(), p.std() / np.sqrt(p.size), .5)
check('条件つきp値の5%点以下の割合', *prop(p < .05), .05)
# 真の平均が (2,1,0,...) の場合に、選ばれた平均に対する条件つきの量が一様になること
mu = np.r_[2., 1., np.zeros(K - 2)]; y = mu + rng.standard_normal((200000, K)); a = np.abs(y); j = a.argmax(1)
row = np.arange(len(y)); sg = np.sign(y[row, j]); top = a[row, j]; sec = np.partition(a, -2, 1)[:, -2]; m = sg * mu[j]
u = N.sf(top - m) / N.sf(sec - m)
check('平均が0でない場合の一様性(下側5%)', *prop(u < .05), .05)
check('同、上側5%', *prop(u > .95), .05)

# 6. 2変数の全部分モデルの同時推論(分散既知、相関0.7)。4つの t の最大値の95%点
rho = .7; r = np.sqrt(1 - rho**2)
def tmax(R):
    e1 = rng.standard_normal(R); e2 = rho * e1 + r * rng.standard_normal(R)   # x1'e, x2'e
    return np.max(np.abs([e1, e2, (e1 - rho * e2) / r, (e2 - rho * e1) / r]), 0)
q = np.quantile(tmax(1000000), .95)
print(f'   同時推論の定数 {q:.3f}、Scheffeの定数 {np.sqrt(stats.chi2.isf(.05, 2)):.3f}、Bonferroni(4個) {N.isf(.05 / 8):.3f}')
# x1 を必ず入れ、AIC で x2 を選ぶ場合の最小の被覆率(部分モデルの係数が対象)
def pos(h, c, q):                             # 小さいモデルの対象は b1+rho*b2
    t2 = h + rng.standard_normal(R); t1 = -rho * (t2 - h) + r * rng.standard_normal(R)
    e = (t1 + rho * (t2 - h)) / r
    return np.where(np.abs(t2) > c, np.abs(t1) <= q, np.abs(e) <= q)
for h in (0, 1, 2, 3):
    m1_, s1_ = prop(pos(h, np.sqrt(2), q)); m2_, _ = prop(pos(h, np.sqrt(2), z))
    ok = m1_ >= .95 - 4 * s1_; ng += not ok
    print(f"{'OK' if ok else 'NG'} 部分モデルの係数の被覆率 h={h}: 同時推論 {m1_:.4f}、通常 {m2_:.4f}")

# 7. 標本分割: 前半で |平均| が最大の変数を選び、後半で95%区間を作る
Y = rng.standard_normal((100000, K, 2)); j = np.abs(Y[:, :, 0]).argmax(1)
check('標本分割の被覆率', *prop(np.abs(Y[np.arange(len(Y)), j, 1]) <= z), .95)
print('NG', ng); sys.exit(ng > 0)
