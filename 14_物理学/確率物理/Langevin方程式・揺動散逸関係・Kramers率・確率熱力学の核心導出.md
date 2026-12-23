---
tags:
  - Langevin方程式
  - 揺動散逸関係
  - Kramers率
  - 確率熱力学
  - Fokker–Planck方程式
  - 非平衡定常状態
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# Langevin方程式・揺動散逸関係・Kramers率・確率熱力学の核心導出

> [!note] 状態
> 先行執筆ノート（PH7「確率物理学」の中核）。設計書ではなく、最難関部分の数理的核心を先に書いたもの。検算の範囲は §11、章への展開方法は §12 を参照。

## 0. 位置づけ・ラベル規約・記法と次元

**位置づけ.** 数学側（PR4〜PR6: Itô解析、Girsanov、Feynman–Kac、FP方程式）は「与えられたSDEの性質」を扱う。物理側が答えるべき問いは逆で、「どのSDEを書くべきか」である。数学だけでは決まらない点が3つあり、本ノートはこの3点を一貫した係数で導く。

1. 摩擦とノイズ強度の関係（揺動散逸関係）。熱浴が1つなら、摩擦 $\gamma$ を決めるとノイズ強度 $\sqrt{2\gamma k_B T}$ は自由に選べない。
2. 乗法的ノイズの解釈（Itô・Stratonovich・反Itô）。これは数学の規約の問題ではなく、どの物理的極限を取ったかで決まる。
3. 熱・仕事・エントロピー生成という「道ごとの量」の定義。これらは道測度の比（Girsanov）として定式化される。

**前提.** Itôの公式、Itô–Stratonovich変換、FP方程式、Gauss積分、Laplace法。Girsanovの定理とFeynman–Kacの公式は結果を使う（PR5）。

**ラベル.** 【証明】は記載した仮定の下で各ステップを示したもの。【形式的導出】は物理的・発見的議論で、厳密化に必要な条件を付記する。【引用】は文献の定理で、証明は書かない。

**記法と次元.** $M, L, T$ は質量・長さ・時間の次元（生成作用素 $L$、§5.4 の係数行列 $L$ とは文脈で区別する。温度と紛れる箇所では時間の次元を $[\text{時間}]$ と書く）。

| 量 | 記号 | 次元 |
|---|---|---|
| 摩擦係数 | $\gamma$ | $M T^{-1}$ |
| 移動度 | $1/\gamma$（専用の文字は置かない。$\mu$ は粘性率に使う） | $M^{-1} T$ |
| 熱エネルギー | $k_B T = 1/\beta$ | $M L^2 T^{-2}$ |
| 拡散係数 | $D = k_B T/\gamma$ | $L^2 T^{-1}$ |
| Brown運動 | $W_t$ | $T^{1/2}$ |
| 速度緩和時間 | $\tau_v = m/\gamma$ | $T$ |
| 確率密度（1次元） | $p(x,t)$ | $L^{-1}$ |
| 確率流（1次元） | $J$ | $T^{-1}$ |

基準となる方程式は次の2つである。

$$
\gamma\, dX_t = -\nabla U(X_t)\, dt + \sqrt{2\gamma k_B T}\, dW_t \qquad \text{（過減衰）}
$$

$$
dX_t = V_t\, dt, \qquad m\, dV_t = -\gamma V_t\, dt - \nabla U(X_t)\, dt + \sqrt{2\gamma k_B T}\, dW_t \qquad \text{（低減衰）}
$$

次元の確認（過減衰）: $\gamma\,dX$ は $MT^{-1}\cdot L$、$\nabla U\,dt$ は $ML T^{-2}\cdot T$、$\sqrt{2\gamma k_BT}\,dW$ は $(MT^{-1}\cdot ML^2T^{-2})^{1/2}\cdot T^{1/2} = MLT^{-1}$ で一致する。

共通記法との対応は $b = -\nabla U/\gamma$、$\sigma = \sqrt{2D}$、$a = \sigma\sigma^{\top} = 2D$ である。したがって共通記法の確率流 $J = bp - \tfrac12\nabla\cdot(ap)$ は $J = bp - \nabla\cdot(Dp)$ と書ける。**因子2は必ず $a = 2D$ で吸収する**（$a = D$ とする文献もあるので、文献の式を写すときは最初に確認する）。既存ノート「フォッカープランク方程式調査_1021」のドリフト $a(x,t)$ は本ノートの $b$、拡散 $b^2(x,t)$ は本ノートの $a = 2D$ に当たる。§7・§8・§10 では $k_B = 1$ とする。

## 1. 熱浴模型からLangevin方程式へ

### 1.1 模型

**定義（Kac–Zwanzig／Caldeira–Leggett型の調和振動子熱浴）.** 着目粒子 $(x, p)$（質量 $m$）と $N$ 個の調和振動子 $(q_j, p_j)$（質量 $m_j$、角振動数 $\omega_j$）が結合定数 $c_j$ で双線形に結合した Hamilton 系

$$
H = \frac{p^2}{2m} + U(x) + \sum_{j=1}^{N}\left[\frac{p_j^2}{2m_j} + \frac{m_j\omega_j^2}{2}\left(q_j - \frac{c_j}{m_j\omega_j^2}\,x\right)^2\right]
$$

を考える。完全平方の形にしてあるのは、結合 $-c_j q_j x$ だけを入れると粒子のポテンシャルが $U(x) - \tfrac12\sum_j \frac{c_j^2}{m_j\omega_j^2}x^2$ に繰り込まれてしまうのを打ち消すためである（相殺項）。

### 1.2 一般化Langevin方程式

**定理1【証明】.** $U \in C^1$ で、Hamilton 方程式の解が $[0, t]$ で存在するとする。このとき次が恒等的に成り立つ。

$$
m\ddot x(t) = -U'(x(t)) - \int_0^t \Gamma(t-s)\,\dot x(s)\,ds + \xi(t)
$$

$$
\Gamma(t) = \sum_j \frac{c_j^2}{m_j\omega_j^2}\cos\omega_j t, \qquad
\xi(t) = \sum_j c_j\left[\left(q_j(0) - \frac{c_j x(0)}{m_j\omega_j^2}\right)\cos\omega_j t + \frac{p_j(0)}{m_j\omega_j}\sin\omega_j t\right]
$$

（記憶核 $\Gamma(t)$ は文献で $\gamma(t)$ と書かれることが多い。本ノートでは定数の摩擦係数 $\gamma$ と区別するため $\Gamma$ を使う。）

*証明.* 運動方程式は

$$
m\ddot x = -U'(x) + \sum_j c_j\left(q_j - \frac{c_j x}{m_j\omega_j^2}\right), \qquad m_j\ddot q_j = -m_j\omega_j^2 q_j + c_j x
$$

である。第2式は $x(\cdot)$ を既知の外力とみた強制振動で、定数変化法により

$$
q_j(t) = q_j(0)\cos\omega_j t + \frac{p_j(0)}{m_j\omega_j}\sin\omega_j t + \frac{c_j}{m_j\omega_j}\int_0^t \sin\omega_j(t-s)\,x(s)\,ds
$$

となる。$\frac{d}{ds}\cos\omega_j(t-s) = \omega_j\sin\omega_j(t-s)$ を使って部分積分すると

$$
\int_0^t \sin\omega_j(t-s)\,x(s)\,ds = \frac{x(t)}{\omega_j} - \frac{x(0)\cos\omega_j t}{\omega_j} - \frac{1}{\omega_j}\int_0^t \cos\omega_j(t-s)\,\dot x(s)\,ds
$$

である。これを代入すると $x(t)$ に比例する項が相殺項とちょうど打ち消し合い、

$$
q_j(t) - \frac{c_j x(t)}{m_j\omega_j^2} = \left(q_j(0) - \frac{c_j x(0)}{m_j\omega_j^2}\right)\cos\omega_j t + \frac{p_j(0)}{m_j\omega_j}\sin\omega_j t - \frac{c_j}{m_j\omega_j^2}\int_0^t\cos\omega_j(t-s)\,\dot x(s)\,ds
$$

を得る。$c_j$ を掛けて $j$ で和を取り、第1式に代入すれば主張の式になる。$\blacksquare$

この段階では確率は一切現れていない。$\xi(t)$ は浴の初期条件の決定論的な関数である。

### 1.3 第2種揺動散逸関係

**定理2【証明】.** $x(0)$ を与えたとき、浴の初期値が条件つきカノニカル分布（密度が $\exp(-\beta H_B)$ に比例。$H_B$ は $H$ の和の部分で $x = x(0)$ としたもの）に従うとする。このとき $\xi$ は平均0の定常Gauss過程で、

$$
E[\xi(t)\xi(s)] = k_B T\,\Gamma(t-s)
$$

が成り立つ。

*証明.* 仮定より $\tilde q_j := q_j(0) - c_j x(0)/(m_j\omega_j^2)$ と $p_j(0)$ は互いに独立な平均0のGauss変数で、$\mathrm{Var}(\tilde q_j) = k_BT/(m_j\omega_j^2)$、$\mathrm{Var}(p_j(0)) = m_j k_B T$ である。$\xi(t)$ はこれらの線形結合だからGauss過程で平均は0。共分散は

$$
E[\xi(t)\xi(s)] = \sum_j c_j^2\left[\frac{k_BT}{m_j\omega_j^2}\cos\omega_j t\cos\omega_j s + \frac{m_j k_BT}{m_j^2\omega_j^2}\sin\omega_j t\sin\omega_j s\right] = k_BT\sum_j\frac{c_j^2}{m_j\omega_j^2}\cos\omega_j(t-s)
$$

となる。$\blacksquare$

摩擦の記憶核とノイズの相関が同じ $\Gamma$ で結ばれるのは、両者が同じ結合 $c_j$ を通じて同じ浴から生じるためである。これが揺動散逸関係の力学的な起源で、**熱浴が平衡にあるという仮定（定理2の仮定）なしには成り立たない**。浴の初期分布を $x(0)$ と無関係な平衡分布に取ると、$-\Gamma(t)x(0)$ という過渡的な項が余分に現れる（初期すべり）。

### 1.4 連続極限とMarkov極限

【形式的導出】$N$ が有限のとき $\Gamma$ は準周期関数で減衰せず、系全体はPoincaré再帰を起こす。散逸が現れるのは振動数が連続分布する極限である。スペクトル密度

$$
J(\omega) := \frac{\pi}{2}\sum_j \frac{c_j^2}{m_j\omega_j}\,\delta(\omega - \omega_j), \qquad \Gamma(t) = \frac{2}{\pi}\int_0^\infty \frac{J(\omega)}{\omega}\cos\omega t\,d\omega
$$

を導入し、$J$ を連続関数で置き換える。Ohmic型 $J(\omega) = \gamma\omega$（高振動数で切断）のとき、切断を無限大にすると $\int_0^\infty\cos\omega t\,d\omega = \pi\delta(t)$ より

$$
\Gamma(t) \to 2\gamma\,\delta(t), \qquad \int_0^t\Gamma(t-s)\dot x(s)\,ds \to \gamma\,\dot x(t), \qquad E[\xi(t)\xi(s)] \to 2\gamma k_BT\,\delta(t-s)
$$

となる。摩擦項の係数が $2\gamma$ でなく $\gamma$ になるのは、積分区間の端点にあるデルタ関数が半分しか寄与しないためである。こうして低減衰Langevin方程式 $m\,dV = -\gamma V\,dt - U'\,dt + \sqrt{2\gamma k_BT}\,dW$ を得る。一般に $\gamma = \int_0^\infty\Gamma(t)\,dt$ である。厳密な収束（どの位相で、$N\to\infty$ と切断をどう連動させるか）は Kupferman–Stuart–Terry–Tupper（2002）らの研究があるが、本ノートでは扱わない。

### 1.5 指数型記憶核のMarkov埋め込み

**命題【証明】.** $\Gamma(t) = (\gamma/\tau_c)e^{-\vert t\vert/\tau_c}$ のとき、一般化Langevin方程式（$\xi$ は定常）は補助変数 $z$ を加えた3変数のMarkov系

$$
dX = V\,dt, \qquad m\,dV = \left(-U'(X) + Z\right)dt, \qquad dZ = -\frac{Z}{\tau_c}\,dt - \frac{\gamma}{\tau_c}V\,dt + \frac{\sqrt{2\gamma k_BT}}{\tau_c}\,dW
$$

と同値で、定常密度は $\exp\!\left(-\beta\left[\tfrac{m v^2}{2} + U(x) + \tfrac{\tau_c z^2}{2\gamma}\right]\right)$ に比例する。

*証明.* $Z$ の方程式を定数変化法で解くと $Z_t = -\int_0^t(\gamma/\tau_c)e^{-(t-s)/\tau_c}V_s\,ds + \xi_t$、ただし $\xi$ は $d\xi = -(\xi/\tau_c)dt + (\sqrt{2\gamma k_BT}/\tau_c)dW$ を満たすOrnstein–Uhlenbeck過程である。その定常分散は $\frac{2\gamma k_BT}{\tau_c^2}\cdot\frac{\tau_c}{2} = k_BT\,\Gamma(0)$、共分散は $k_BT\,\Gamma(t-s)$ で、定理2の関係を満たす。定常密度は3変数のFP方程式に代入して確かめられる（SymPyで残差0を確認）。$\blacksquare$

$\tau_c\to0$ で §1.4 のMarkov極限に戻る。記憶核が指数関数の有限和なら同様に有限次元のMarkov系に埋め込める。冪的な記憶核（粘弾性媒質、分数型Langevin方程式）ではこれができず、PR7の分数型SDEにつながる。

### 1.6 適用限界

- 双線形結合と調和浴という仮定のおかげで $\xi$ はGaussかつ状態に依存しない。結合を $c_j q_j g(x)$ に変えると摩擦は $g'(x)^2$ に比例し、ノイズは $g'(x)\xi(t)$ という乗法的な形になる（Zwanzig 1973）。この場合も揺動散逸関係は保たれ、§3 の位置依存摩擦の模型になる。
- 一般の相互作用系では Mori–Zwanzig の射影演算子法により形式的に同じ形の方程式が得られるが、記憶核とノイズは陽に計算できず、ノイズのGauss性も保証されない【引用: Zwanzig 2001】。
- 遺伝子発現のゆらぎは熱浴に由来せず、反応の離散性に由来する。そこでは揺動散逸関係を仮定する根拠がなく、「有効温度」でノイズ強度を1つにまとめる操作は一般には正当化されない（§4.2、§7）。

## 2. 低減衰Langevin方程式とKlein–Kramers方程式

### 2.1 生成作用素とKlein–Kramers方程式

1次元で書く。$(X, V)$ の生成作用素と、密度 $\rho(x, v, t)$ のFP方程式（Klein–Kramers方程式）は

$$
L f = v\,\partial_x f - \frac{U'(x)}{m}\,\partial_v f - \frac{\gamma}{m}v\,\partial_v f + \frac{\gamma k_BT}{m^2}\,\partial_v^2 f
$$

$$
\partial_t\rho = \underbrace{-v\,\partial_x\rho + \frac{U'(x)}{m}\,\partial_v\rho}_{\text{Hamilton流（可逆部分）}} + \underbrace{\frac{\gamma}{m}\,\partial_v\!\left[v\rho + \frac{k_BT}{m}\,\partial_v\rho\right]}_{\text{摩擦と熱ゆらぎ（不可逆部分）}}
$$

である。$v$ 方向の拡散係数は $\gamma k_BT/m^2$（次元 $L^2T^{-3}$）で、$x$ 方向には拡散項がない。

### 2.2 定常分布

**命題【証明】.** $e^{-\beta U}\in L^1$ とする。$\rho_{\mathrm{eq}}(x,v) \propto \exp\!\left(-\beta\left[\tfrac12 mv^2 + U(x)\right]\right)$ はKlein–Kramers方程式の定常解である。$\gamma$ が位置に依存して $\gamma(x) > 0$ であっても同じである。

*証明.* $\partial_x\rho_{\mathrm{eq}} = -\beta U'\rho_{\mathrm{eq}}$、$\partial_v\rho_{\mathrm{eq}} = -\beta mv\,\rho_{\mathrm{eq}}$ より、可逆部分は $\beta vU'\rho_{\mathrm{eq}} - \beta vU'\rho_{\mathrm{eq}} = 0$。不可逆部分は角括弧の中が $v\rho_{\mathrm{eq}} - v\rho_{\mathrm{eq}} = 0$ で、$\gamma$ が $x$ の関数でも $v$ 微分の外に出るだけなので0である。$\blacksquare$

可逆部分と不可逆部分が**別々に**0になる点が重要である。不可逆部分が0になるのはノイズ強度が $2\gamma k_BT$ のときに限られ、これが揺動散逸関係の「定常分布から見た」意味である。ノイズ強度を任意の $s^2$（$m\,dV$ の式で $s\,dW$）とすると定常密度は $\exp(-2\gamma H/s^2)$ に比例し、温度 $s^2/(2\gamma k_B)$ の平衡分布と区別できない。揺動散逸関係の破れが観測可能になるのは、浴が複数ある場合や外力がある場合である。

定常分布の一意性と、任意の初期分布からの収束には、$U$ の増大条件のほかに次節の準楕円性と既約性が必要である【引用: Pavliotis 2014, 6章】。収束の速さの定量評価は hypocoercivity の理論による【引用: Villani 2009】。

### 2.3 準楕円性

拡散行列は $\mathrm{diag}(0, \gamma k_BT/m^2)$ で退化しており、$L$ は楕円型ではない。それでも遷移密度は滑らかである。ベクトル場 $A_0 = v\partial_x - \left(\tfrac{U'}{m} + \tfrac{\gamma}{m}v\right)\partial_v$（ドリフト）と $A_1 = \partial_v$（ノイズ方向）について

$$
[A_1, A_0] = \partial_x - \frac{\gamma}{m}\,\partial_v
$$

であり、$A_1$ と $[A_1, A_0]$ は各点で $\mathbb{R}^2$ を張る。したがってHörmanderの括弧条件が成り立ち、$U\in C^\infty$ なら $\partial_t - L^*$ は準楕円型である【引用: Hörmanderの定理】。物理的には「ノイズは速度にしか入らないが、$\dot x = v$ を通じて位置にも伝わる」ことを表す。数値解法やパラメータ推定（PR9）では、この退化のために観測 $X$ の増分の尤度が通常のEuler近似では正しく書けない点に注意が要る。

### 2.4 平衡でも確率流は0でない

$\rho_{\mathrm{eq}}$ における相空間の確率流は $(v\rho_{\mathrm{eq}},\ -U'\rho_{\mathrm{eq}}/m)$ で、0ではない（等エネルギー線に沿って循環する）。それでも系は平衡にあり、エントロピー生成は0である。速度は時間反転で符号を変える変数なので、詳細釣り合いは「$v\to -v$ を伴う」形で成り立つ。「定常確率流が0であることが平衡と同値」という主張は、時間反転で偶の変数だけからなる系（過減衰系）に限る（§10）。

## 3. 過減衰極限（Smoluchowski–Kramers近似）

### 3.1 一定摩擦の場合

**定理3【引用: Nelson 1967; Freidlin 2004】.** $U'$ が大域Lipschitzとする。同じBrown運動 $W$ と同じ初期位置で駆動した低減衰方程式の解 $X^m$ と過減衰方程式の解 $X$ について、任意の $t_0 > 0$、$\delta > 0$ に対して

$$
\lim_{m\to0}P\!\left(\sup_{0\le t\le t_0}\vert X^m_t - X_t\vert > \delta\right) = 0
$$

が成り立つ。

導出の骨子は、$V\,dt = dX$ を使って速度の式を $dX = -\frac{U'}{\gamma}dt + \sqrt{2D}\,dW - \frac{m}{\gamma}dV$ と書き直すことである。最後の項を積分すると $-(m/\gamma)(V_t - V_0)$ で、$V = O(\sqrt{k_BT/m})$ より $O(\sqrt m)$ である。収束は有限時間区間での確率収束であり、$V^m$ 自体は収束しない（$m\to0$ でホワイトノイズ的になる）。成立の目安は時間スケールの分離 $\tau_v = m/\gamma \ll \tau_x$（$\tau_x$ はポテンシャル内の緩和時間、§9）である。

### 3.2 位置依存摩擦：付加ドリフトの出現

低減衰方程式で摩擦が位置に依存し、揺動散逸関係が各点で成り立つとする。

$$
dX = V\,dt, \qquad m\,dV = -\gamma(X)V\,dt - U'(X)\,dt + \sqrt{2\gamma(X)k_BT}\,dW
$$

$m > 0$ では $X$ は $C^1$ 級で $V$ は $W$ より滑らかなので、乗法的ノイズ $\sqrt{2\gamma(X)k_BT}\,dW$ にItô・Stratonovichの区別は生じない。解釈の問題は $m\to0$ の極限で初めて現れ、その答えは極限操作が決める。

**定理4（$\gamma(x)$ のときのSmoluchowski–Kramers極限）.** $\gamma\in C^1$、$\inf\gamma > 0$、係数に適当な有界性があるとき、$m\to0$ で $X^m$ は次のItô型SDEの解に収束する【引用: Hottovy–McDaniel–Volpe–Wehr 2015。収束の意味と正確な仮定は原論文を要確認】。

$$
dX = \left[-\frac{U'(X)}{\gamma(X)} - \frac{k_BT\,\gamma'(X)}{\gamma(X)^2}\right]dt + \sqrt{\frac{2k_BT}{\gamma(X)}}\,dW
$$

【形式的導出】速度の式を $\gamma(X)$ で割り、$V\,dt = dX$ を使うと

$$
dX = -\frac{U'}{\gamma}\,dt + \sqrt{\frac{2k_BT}{\gamma}}\,dW - \frac{m}{\gamma(X)}\,dV
$$

である。最後の項を積の微分で書き換える。$X$ は $C^1$ 級なので $d\!\left(\gamma(X)^{-1}\right) = -\gamma'\gamma^{-2}V\,dt$ は通常の微分であり、

$$
\frac{m}{\gamma(X)}\,dV = d\!\left(\frac{mV}{\gamma(X)}\right) - mV\,d\!\left(\frac{1}{\gamma(X)}\right) = d\!\left(\frac{mV}{\gamma(X)}\right) + \frac{\gamma'(X)}{\gamma(X)^2}\,mV^2\,dt
$$

となる。$m\to0$ で $mV/\gamma = O(\sqrt m)\to0$ である。一方 $mV^2$ は0に行かない。速度は時間 $m/\gamma$ で局所的なMaxwell分布に緩和するので、位置が変化する時間スケールでは等分配則により $mV^2$ をその平均 $k_BT$ で置き換えてよい（厳密には、連続関数 $h$ に対し $\int_0^t h(X_s)(mV_s^2 - k_BT)\,ds\to0$ を示す）。これで定理の式を得る。

**付加ドリフトの起源は $mV^2$ が消えないことにある。** 慣性は消えても、運動エネルギーの平均 $k_BT/2$ は $m$ によらず残る。

### 3.3 多重スケール展開による確認

【形式的導出】$m = \varepsilon^2$、$w = \varepsilon v$ とおくと $(X, w)$ の生成作用素は $\varepsilon^{-2}L_0 + \varepsilon^{-1}L_1$、

$$
L_0 = \gamma(x)\left(-w\,\partial_w + k_BT\,\partial_w^2\right), \qquad L_1 = w\,\partial_x - U'(x)\,\partial_w
$$

となる。後退方程式の解を $u = u_0 + \varepsilon u_1 + \varepsilon^2u_2 + \cdots$ と展開する。$\varepsilon^{-2}$ の次数から $u_0 = u_0(x,t)$。$\varepsilon^{-1}$ の次数 $L_0u_1 = -w\,\partial_xu_0$ は、$L_0w = -\gamma w$ より $u_1 = (w/\gamma)\,\partial_xu_0$ で解ける。$\varepsilon^0$ の次数の可解条件は、$L_0$ の不変測度 $N(0, k_BT)$（$w$ について）で平均を取ることで、$\langle w^2\rangle = k_BT$ より

$$
\partial_tu_0 = \langle L_1u_1\rangle = k_BT\,\partial_x\!\left(\frac{1}{\gamma}\,\partial_xu_0\right) - \frac{U'}{\gamma}\,\partial_xu_0 = \left[-\frac{U'}{\gamma} - \frac{k_BT\,\gamma'}{\gamma^2}\right]\partial_xu_0 + \frac{k_BT}{\gamma}\,\partial_x^2u_0
$$

となる。これは定理4のSDEの生成作用素である（SymPyで係数を確認）。**有効生成作用素が発散形 $k_BT\,\partial_x(\gamma^{-1}\partial_x\,\cdot\,)$ で出てくる**ことが要点で、$\gamma^{-1}$ が2つの微分の間に挟まる。

### 3.4 FP方程式とBoltzmann分布

$D(x) = k_BT/\gamma(x)$ とおくと $D' = -k_BT\gamma'/\gamma^2$ なので、定理4のドリフトは $b = -\beta DU' + D'$ と書ける。FP方程式は

$$
\partial_tp = -\partial_x(bp) + \partial_x^2(Dp) = \partial_x\!\left[\frac{1}{\gamma(x)}\left(U'p + k_BT\,\partial_xp\right)\right]
$$

となり（$-bp + \partial_x(Dp) = \beta DU'p - D'p + D'p + D\,\partial_xp$）、確率流0の定常解はBoltzmann分布 $p\propto e^{-\beta U}$ である。これは §2.2 で「$\gamma(x)$ でも $e^{-\beta H}$ が定常」と示したことと整合する。極限の前で位置の周辺分布が $m$ によらずBoltzmann分布なのだから、極限のSDEもそうでなければならない。

同じ方程式の3つの書き方を区別しておく。

| 書き方 | 式 | 定常分布 |
|---|---|---|
| Itô型（付加ドリフトあり） | $dX = (-U'/\gamma + D')\,dt + \sqrt{2D}\,dW$ | $e^{-\beta U}$ |
| 反Itô型（Hänggi–Klimontovich） | $dX = -(U'/\gamma)\,dt + \sqrt{2D}\circledast dW$ | $e^{-\beta U}$ |
| Itô型で付加ドリフトを落とす（誤り） | $dX = -(U'/\gamma)\,dt + \sqrt{2D}\,dW$ | $\gamma(x)\,e^{-\beta U}$ |
| Stratonovich型と読む（誤り） | $dX = -(U'/\gamma)\,dt + \sqrt{2D}\circ dW$ | $\gamma(x)^{1/2}e^{-\beta U}$ |

上2行は同じ過程である。下2行は別の過程で、摩擦の大きい場所に粒子がたまるという物理的に誤った結論を与える（§4.1 の一般公式で $g^2 = 2k_BT/\gamma$ とした結果）。**熱平衡系で拡散係数が位置に依存するとき、正しい規約は反Itô型である。**

### 3.5 多次元

【引用: Hottovy et al. 2015】摩擦テンソル $\gamma(x)$ が対称正定値で、ノイズ係数 $\sigma_v$ が揺動散逸関係 $\sigma_v\sigma_v^{\top} = 2k_BT\gamma$ を満たすとき、$D = k_BT\gamma^{-1}$ として極限のItô型SDEとFP方程式は

$$
dX = \left[-\beta D\nabla U + \nabla\cdot D\right]dt + \sqrt{2D}\,dW, \qquad \partial_tp = \nabla\cdot\left[D\left(\beta\nabla U\,p + \nabla p\right)\right]
$$

である。ここで $(\nabla\cdot D)_i = \sum_j\partial_jD_{ij}$、$\sqrt{2D}$ は $\sigma\sigma^{\top} = 2D$ を満たす任意の行列である。FP形の確認は成分計算 $-b_ip + \partial_j(D_{ij}p) = \beta D_{ij}\partial_jU\,p + D_{ij}\partial_jp$ による。$\gamma$ が対称でない場合（磁場など）や揺動散逸関係が破れている場合は付加ドリフトが別の形になる。流体力学的相互作用を入れたBrown動力学（Ermak–McCammon 1978）の $\nabla\cdot D$ 項はこれである。

### 3.6 温度が位置に依存する場合

$\gamma$ と $T$ がともに位置に依存するとき、§3.2・§3.3 の導出は $k_BT$ を $k_BT(x)$ に置き換えてそのまま通り（等分配が局所温度で成り立つ）、極限は

$$
dX = \left[-\frac{U'}{\gamma} - \frac{k_BT(X)\,\gamma'}{\gamma^2}\right]dt + \sqrt{\frac{2k_BT(X)}{\gamma}}\,dW, \qquad \partial_tp = \partial_x\!\left[\frac{1}{\gamma}\left(U'p + \partial_x\!\left(k_BT(x)\,p\right)\right)\right]
$$

となる【形式的導出。SymPyで確認】。確率流0の定常解は

$$
p_{\mathrm{ss}}(x)\propto\frac{1}{T(x)}\exp\!\left(-\int^x\frac{U'(y)}{k_BT(y)}\,dy\right)
$$

で、Boltzmann形ではない。$U = 0$ でも $p_{\mathrm{ss}}\propto1/T(x)$ となり、粒子は低温部に集まる。$\gamma$ が定数なら方程式はItô型 $dX = -(U'/\gamma)dt + \sqrt{2k_BT(X)/\gamma}\,dW$ そのものになる。つまり「正しい規約」は拡散係数の位置依存性が摩擦から来るか温度から来るかで変わり、$D(x)$ だけを見ても決まらない（van Kampen 1988、Landauer 1975 のblowtorch効果）。この系は粒子の流れが0でも熱が流れ続ける非平衡系で、過減衰の記述だけからはエントロピー生成を正しく計算できない。

## 4. Itô・Stratonovich・反Itôの物理的選択

### 4.1 α規約と定常分布

**定義.** $\alpha\in[0,1]$ に対し、$\int g(X)\circ_\alpha dW := \lim\sum_i g\big((1-\alpha)X_{t_i} + \alpha X_{t_{i+1}}\big)(W_{t_{i+1}} - W_{t_i})$（確率収束）とする。$\alpha = 0$ がItô、$\alpha = 1/2$ がStratonovich、$\alpha = 1$ が反Itô型（Hänggi–Klimontovich。等温規約とも呼ばれる）である。

**命題【証明の骨子】.** $g\in C^2$ のとき、$dX = f\,dt + g\circ_\alpha dW$ はItô型SDE $dX = (f + \alpha gg')\,dt + g\,dW$ と同値である。

評価点のずれを展開すると $g(X_i + \alpha\Delta X)\approx g(X_i) + \alpha g'(X_i)\Delta X$、$\Delta X\approx g\Delta W$ であり、$(\Delta W)^2$ の和が $\Delta t$ の和に収束するので、差は $\alpha gg'\,dt$ になる。

したがってFP方程式の確率流と、確率流0の定常解（規格化可能で、境界で流れが0のとき）は

$$
J = fp - (1-\alpha)\,gg'\,p - \tfrac12g^2\,\partial_xp, \qquad p_{\mathrm{ss}}(x)\propto g(x)^{-2(1-\alpha)}\exp\!\left(\int^x\frac{2f(y)}{g(y)^2}\,dy\right)
$$

である（SymPyで確認）。$p_{\mathrm{ss}}$ の極値の条件は $J = 0$ かつ $\partial_xp = 0$ より

$$
f(x) - (1-\alpha)\,g(x)g'(x) = 0
$$

となる。$g$ が定数でなく $\alpha\ne1$ なら、**定常分布の峰は決定論的方程式 $\dot x = f(x)$ の平衡点と一致しない**。

3つの規約はどれも同じ範囲の過程を記述でき、数学的には相互に書き換えられる。問題になるのは、モデルから $f$ と $g$ が先に与えられ、どの $\alpha$ で読むかを決めなければならない場面である。物理的な内容は $(f, g, \alpha)$ の3つ組にある。

### 4.2 どの極限がどの規約を与えるか

| 物理的状況 | 取る極限 | 得られる規約 | 根拠 |
|---|---|---|---|
| 外部ノイズ: 有限の相関時間をもつ滑らかなゆらぎがパラメータを揺らす | 相関時間 $\tau_c\to0$ | Stratonovich | Wong–Zakaiの定理 |
| 熱浴中の粒子で摩擦が位置に依存 | 慣性 $m\to0$ | 反Itô | §3.2〜3.5 |
| 摩擦は一定でノイズ振幅（温度）が位置に依存 | 慣性 $m\to0$ | Itô | §3.6 |
| 有色ノイズと慣性が両方ある | $\tau_c\to0$ と $m/\gamma\to0$ を同時に | 2つの時間の比で決まり、ItôとStratonovichの間を動く | Kupferman–Pavliotis–Stuart 2004 |
| 離散的な個体数（化学反応、出生死亡）の拡散近似 | 系のサイズ $\Omega\to\infty$ | Itô | 下記 |

**Wong–Zakaiの定理【引用】.** 1次元で $f$ がLipschitz、$g\in C^2$ で $g, g'$ が有界とする。$W$ の折れ線近似 $W^n$ で駆動した常微分方程式 $\dot X^n = f(X^n) + g(X^n)\dot W^n$ の解は、Stratonovich型SDE $dX = f\,dt + g\circ dW$ の解に収束する。通常の微積分の連鎖律が近似の各段階で成り立ち、それが極限でも保たれるためである。多次元でノイズのベクトル場が可換でないときは、近似の取り方によって極限に付加ドリフト（Lévy面積に由来）が現れることがあり、「滑らかなノイズの極限は必ずStratonovich」とは言えない。

**個体数過程がItô型になる理由【形式的導出】.** 反応 $r$ の状態変化ベクトルを $\nu_r$、反応率を $a_r(n)$ とすると、ジャンプ過程の生成作用素は $(L f)(n) = \sum_ra_r(n)\,[f(n+\nu_r) - f(n)]$ である。$f$ を2次までTaylor展開すると

$$
(L f)(n)\approx\sum_ra_r(n)\,\nu_r\cdot\nabla f + \frac12\sum_ra_r(n)\,\nu_r^{\top}(\nabla\nabla f)\,\nu_r
$$

で、これはItô型SDE $dX = \sum_r\nu_ra_r(X)\,dt + \sum_r\nu_r\sqrt{a_r(X)}\,dW_r$（化学Langevin方程式、Gillespie 2000）の生成作用素そのものである。反応率はジャンプ**前**の状態で決まる（非先見的）ので、ドリフトは $\sum_r\nu_ra_r$ のままで補正を受けない。有限時間区間での道ごとの近似精度はKurtzの強近似定理による【引用: Kurtz 1978】。

> [!warning] 拡散近似の適用限界
> 拡散近似は典型的なゆらぎ（中心極限定理の範囲）を正しく与えるが、稀な遷移の頻度（大偏差の範囲）は一般に正しく与えない。化学Langevin方程式の準ポテンシャルは元のマスター方程式の準ポテンシャルと異なり、絶滅時間や状態間遷移率の指数に誤差が出る【引用: Doering–Sargsyan–Sander 2005】。細胞運命の遷移率を議論するときは、どちらの記述で計算したかを明記する。また分子数が小さい領域（境界 $n = 0$ の近く）では近似自体が成り立たない。

### 4.3 解釈が定常分布の峰を動かす例

**例1（幾何Brown運動）【証明】.** $dX = \mu X\,dt + \sigma X\circ_\alpha dW$ はItô型で $dX = (\mu + \alpha\sigma^2)X\,dt + \sigma X\,dW$ だから、$X_t = X_0\exp\!\big((\mu + (\alpha - \tfrac12)\sigma^2)t + \sigma W_t\big)$ である。典型的な道の増大率は $\mu + (\alpha - \tfrac12)\sigma^2$ で、$\alpha = 0, \tfrac12, 1$ に対して $\mu - \sigma^2/2$、$\mu$、$\mu + \sigma^2/2$ となり、$-\sigma^2/2 < \mu < \sigma^2/2$ では規約によって0への収束と発散が入れ替わる。

**例2（ノイズ誘起転移、Horsthemke–Lefeverの遺伝モデル）【証明】.** $(0,1)$ 上で

$$
dX = \left(\tfrac12 - X\right)dt + \sigma X(1-X)\circ_\alpha dW
$$

を考える。決定論的部分 $\dot x = \tfrac12 - x$ は唯一の安定平衡点 $x = \tfrac12$ をもち、双安定ではない。$\int\frac{2f}{g^2}dx = -\frac{1}{\sigma^2x(1-x)}$ より

$$
p_{\mathrm{ss}}(x)\propto\left[x(1-x)\right]^{-2(1-\alpha)}\exp\!\left(-\frac{1}{\sigma^2x(1-x)}\right)
$$

である（指数因子のため両端で急減少し、規格化可能）。極値の条件は $(1-2x)\left[\tfrac12 - (1-\alpha)\sigma^2x(1-x)\right] = 0$ と因数分解でき、$x = \tfrac12$ のほかに $x(1-x) = \frac{1}{2(1-\alpha)\sigma^2}$ の解が $(0,1)$ に現れるのは $x(1-x) < \tfrac14$、すなわち

$$
\sigma^2 > \sigma_c^2 = \frac{2}{1-\alpha}
$$

のときである。このとき $x = \tfrac12$ は極小に変わり、分布は二峰になる。閾値は Itô で $\sigma_c^2 = 2$、Stratonovich で $\sigma_c^2 = 4$、反Itô では転移が起きない。

この例の教訓は2つある。第一に、**定常分布の二峰性は決定論的な双安定性の証拠にならない**。第二に、二峰になるかどうか自体がノイズの解釈に依存するので、発現量分布から制御ネットワークの構造を推定するときは、ノイズの由来（内因性の離散性か、外因性のパラメータゆらぎか）を先に定めなければならない。

## 5. 第1種揺動散逸定理と線形応答

第2種（§1.3）は「方程式の中のノイズと摩擦」の関係、第1種は「外力への応答と平衡ゆらぎの相関」の関係である。

### 5.1 応答関数と相関関数

**設定.** 平衡分布 $p_0\propto e^{-\beta U}$ をもつ過減衰系（摩擦は位置に依存してよい）の前進作用素を $L_0^*q = \nabla\cdot[D(\beta\nabla U\,q + \nabla q)]$ とする。ポテンシャルを $U\to U - h(t)A(x)$ と摂動すると、作用素は $L_0^* + h(t)L_1^*$、$L_1^*q = -\nabla\cdot[\beta D\,\nabla A\,q]$ になる。応答関数 $R_{BA}$ を $\langle B\rangle_t - \langle B\rangle_0 = \int_{-\infty}^tR_{BA}(t-s)h(s)\,ds + o(h)$ で定め、平衡相関関数を $C_{BA}(t) = \langle B(X_t)A(X_0)\rangle_0$ とする。

**定理5（第1種揺動散逸定理）【証明。半群の微分可能性と $A, B\in L^2(p_0)$ を仮定】.** $t > 0$ で

$$
R_{BA}(t) = -\beta\,\frac{d}{dt}C_{BA}(t)
$$

*証明.* 1次摂動で $\delta p(t) = \int_{-\infty}^te^{(t-s)L_0^*}L_1^*p_0\,h(s)\,ds$ だから $R_{BA}(t) = \int B\,e^{tL_0^*}L_1^*p_0\,dx$ である。鍵は恒等式

$$
L_1^*p_0 = -\beta\,L_0^*(Ap_0)
$$

である。実際、$\beta\nabla U\,p_0 + \nabla p_0 = 0$ を使うと $L_0^*(Ap_0) = \nabla\cdot[D(A(\beta\nabla Up_0 + \nabla p_0) + p_0\nabla A)] = \nabla\cdot[Dp_0\nabla A]$ で、右辺は $-L_1^*p_0/\beta$ に等しい。よって

$$
R_{BA}(t) = -\beta\int B\,e^{tL_0^*}L_0^*(Ap_0)\,dx = -\beta\,\frac{d}{dt}\int B\,e^{tL_0^*}(Ap_0)\,dx = -\beta\,\frac{d}{dt}C_{BA}(t)
$$

となる。最後の等号は $C_{BA}(t) = \iint B(y)\,p_t(y\mid x)\,A(x)p_0(x)\,dx\,dy$ による。$\blacksquare$

証明で使ったのは「$p_0$ が確率流0の平衡分布である」ことだけである。低減衰系でも同じ恒等式が成り立つ（$L_1^*\rho = -\partial_v[(A'/m)\rho]$ とすると $L_1^*\rho_{\mathrm{eq}} = \beta vA'\rho_{\mathrm{eq}} = -\beta L_0^*(A\rho_{\mathrm{eq}})$）。

**適用限界.** 非平衡定常状態では恒等式が崩れ、応答は $R_{BA}(t) = \langle B(X_t)\,G(X_0)\rangle_{\mathrm{ss}}$、$G = L_1^*p_{\mathrm{ss}}/p_{\mathrm{ss}}$ という一般化された形になる（Agarwal 1972。総説は Marconi et al. 2008）。$G$ は一般に $A$ の時間微分では書けない。したがって「応答と相関の比から温度を読む」操作は平衡でのみ意味をもち、その破れは非平衡性の指標として使われる。

### 5.2 Einsteinの関係式とGreen–Kubo公式

**Einsteinの議論【証明】.** 過減衰系で、移動度 $1/\gamma$ と拡散係数 $D$ を独立なパラメータとして確率流を $J = -\gamma^{-1}U'p - D\,\partial_xp$ と書く。平衡で $p\propto e^{-\beta U}$ かつ $J = 0$ であることを要求すると $-\gamma^{-1}U' + \beta DU' = 0$、すなわち

$$
D = \frac{1}{\gamma}\,k_BT = \frac{k_BT}{\gamma}
$$

**線形応答からの導出【形式的導出】.** （$U = 0$ では位置は定常過程でなく $A = x$ は $L^2(p_0)$ に入らないので、定理5をそのまま適用するのは形式的である。閉じ込めポテンシャルを入れて最後に取り除くか、速度過程だけで直接計算すれば厳密になる。直接計算では $m\,dV = -\gamma V\,dt + h\,dt + \sqrt{2\gamma k_BT}\,dW$ から $\langle v\rangle = h/\gamma$ で、下の結論と一致する。）低減衰系で $A = x$（一様な力 $h$）、$B = v$ とする。定常性より $\frac{d}{dt}\langle v(t)x(0)\rangle = -\langle v(t)v(0)\rangle$ なので、定理5から $R_{vx}(t) = \beta\langle v(t)v(0)\rangle$。一定の力に対する定常速度は $\langle v\rangle = h\int_0^\infty R_{vx}\,dt$ だから

$$
\frac1\gamma = \frac{\langle v\rangle}{h} = \beta\int_0^\infty\langle v(t)v(0)\rangle\,dt = \beta D, \qquad D = \int_0^\infty\langle v(t)v(0)\rangle\,dt \quad\text{（Green–Kubo公式）}
$$

である。後者は $\langle(X_t - X_0)^2\rangle = 2\int_0^t(t-s)\langle v(s)v(0)\rangle\,ds\sim2Dt$ から従う。$U = 0$ のLangevin方程式では $\langle v(t)v(0)\rangle = (k_BT/m)e^{-\gamma t/m}$ で、積分は $k_BT/\gamma$ となり整合する。輸送係数を平衡ゆらぎの時間相関の積分で表すこの形が、粘性率や伝導率に対するGreen–Kubo公式の原型である。

### 5.3 周波数表示

複素感受率を $\chi(\omega) = \int_0^\infty R(t)e^{i\omega t}dt$、パワースペクトルを $S(\omega) = \int_{-\infty}^\infty C(t)e^{i\omega t}dt$ とする。$B = A$ のとき $C$ は偶関数で、定理5と部分積分 $\int_0^\infty\dot C(t)\sin\omega t\,dt = -\tfrac{\omega}{2}S(\omega)$ より

$$
\mathrm{Im}\,\chi(\omega) = \frac{\beta\omega}{2}\,S(\omega), \qquad S(\omega) = \frac{2k_BT}{\omega}\,\mathrm{Im}\,\chi(\omega)
$$

を得る【証明】。$\mathrm{Im}\,\chi$ は周期外力 $h_0\cos\omega t$ のもとでの平均散逸率 $\tfrac12\omega h_0^2\,\mathrm{Im}\,\chi(\omega)$ を与えるので、これが「揺動」と「散逸」を結ぶ式である。検算として調和ポテンシャル中の過減衰粒子 $\gamma\dot x = -kx + h + \text{ノイズ}$ を取ると、$\chi = 1/(k - i\gamma\omega)$、$C(t) = (k_BT/k)e^{-k\vert t\vert/\gamma}$、$S = 2k_BT\gamma/(k^2 + \gamma^2\omega^2)$ で、両辺とも $\gamma\omega/(k^2 + \gamma^2\omega^2)$ になる。

### 5.4 Onsager相反関係

**命題【証明】.** $\mathbb{R}^n$ の線形系 $d\alpha = -M\alpha\,dt + \sigma\,dW$（$M$ の固有値の実部は正、$\sigma\sigma^{\top} = 2D_0$ は正定値、$\alpha$ の全成分は時間反転で偶）を考える。定常共分散 $C$ はLyapunov方程式 $MC + CM^{\top} = 2D_0$ の解である。エントロピーを $S(\alpha) = -\tfrac12\alpha^{\top}C^{-1}\alpha$、熱力学的力を $X = \nabla S = -C^{-1}\alpha$ とすると、平均の運動は $\langle\dot\alpha\rangle = LX$、$L := MC$ と書ける。次の3条件は同値である。

1. 定常過程が時間反転対称: すべての $t$ で $E[\alpha_t\alpha_0^{\top}]$ が対称行列。
2. $L = L^{\top}$（Onsager相反関係）。
3. $L = D_0$。

*証明.* $E[\alpha_t\alpha_0^{\top}] = e^{-Mt}C$ である。(1)⇒(2): $t = 0$ で微分すると $MC$ が対称。(2)⇒(1): $MC = CM^{\top}$ なら帰納的に $M^kC = C(M^{\top})^k$、よって $e^{-Mt}C = Ce^{-M^{\top}t} = (e^{-Mt}C)^{\top}$。(2)⇔(3): Lyapunov方程式は $L + L^{\top} = 2D_0$ と書けるので、$L$ が対称なら $L = D_0$、逆は自明。$\blacksquare$

一般には $L = D_0 + Q$（$Q$ は反対称）で、$Q\ne0$ が定常的な循環、すなわち詳細釣り合いの破れを表す。これは §7 の分解 $b = -D\nabla\Phi + J_{\mathrm{ss}}/p_{\mathrm{ss}}$ の線形版（$\Phi = \tfrac12\alpha^{\top}C^{-1}\alpha$、$J_{\mathrm{ss}}/p_{\mathrm{ss}} = -Q\nabla\Phi$）である（数値で確認）。時間反転で奇の変数や磁場 $B$ があるときは $L_{ij}(B) = \varepsilon_i\varepsilon_jL_{ji}(-B)$（Onsager–Casimir、$\varepsilon_i = \pm1$ は変数の偶奇）に変わる【引用: de Groot–Mazur】。

## 6. Kramers率

### 6.1 平均初到達時刻の厳密な表示

1次元過減衰系 $\gamma\,dX = -U'(X)\,dt + \sqrt{2\gamma k_BT}\,dW$ を区間 $(a, b)$ で考える。左端 $a$ は反射壁（または $a = -\infty$ で $U\to\infty$）、右端 $b$ は吸収壁とし、$\tau(x) = E_x[\inf\{t: X_t = b\}]$ とおく。

**命題【証明】.** $\tau$ は境界値問題 $L\tau = -1$、$\tau'(a) = 0$、$\tau(b) = 0$ の解であり【引用: Dynkinの公式、PR5】、

$$
\tau(x) = \frac{1}{D}\int_x^bdy\,e^{\beta U(y)}\int_a^ydz\,e^{-\beta U(z)}
$$

*証明.* $L f = Df'' - (U'/\gamma)f' = D\,e^{\beta U}\left(e^{-\beta U}f'\right)'$ である（$D\beta = 1/\gamma$）。上の式から $e^{-\beta U}\tau' = -\frac1D\int_a^xe^{-\beta U}dz$、これを微分して $D\,e^{\beta U}$ を掛けると $-1$。境界条件は式の形から明らか。$\blacksquare$

次元は $D^{-1}\cdot L\cdot L = T$ で正しい。拡散係数が位置に依存する平衡系（§3.4）では $L f = e^{\beta U}(D\,e^{-\beta U}f')'$ なので、同じ計算で $\tau(x) = \int_x^bdy\,\frac{e^{\beta U(y)}}{D(y)}\int_a^ydz\,e^{-\beta U(z)}$ となる。

### 6.2 Laplace法によるKramers公式

**仮定.** $U\in C^2$。$(a, b)$ 内に非退化な極小点 $x_{\min}$ と非退化な極大点 $x_{\max}$（$x_{\min} < x_{\max} < b$）があり、$[a, x_{\max}]$ での $U$ の最小は $x_{\min}$ でのみ、$[x_{\min}, b]$ での最大は $x_{\max}$ でのみ取られる。$b$ は障壁の頂上から $\sqrt{k_BT/\vert U''(x_{\max})\vert}$ より十分離れている。$\Delta U = U(x_{\max}) - U(x_{\min})$。

**定理6（Kramers公式、1次元過減衰）【形式的導出。漸近評価としては標準的なLaplace法で厳密化できる】.** $\beta\Delta U\to\infty$ のとき、$x$ が井戸の底の近くにあれば

$$
\tau\simeq\frac{2\pi\gamma}{\sqrt{U''(x_{\min})\,\vert U''(x_{\max})\vert}}\,e^{\beta\Delta U}, \qquad k = \frac1\tau = \frac{\sqrt{U''(x_{\min})\,\vert U''(x_{\max})\vert}}{2\pi\gamma}\,e^{-\beta\Delta U}
$$

*導出.* 外側の被積分関数 $e^{\beta U(y)}$ は $y = x_{\max}$ の近くに集中する。その範囲の $y$ では内側の積分は $x_{\min}$ の近傍からの寄与で決まり、$y$ によらず $\int e^{-\beta U}dz\simeq e^{-\beta U(x_{\min})}\sqrt{2\pi k_BT/U''(x_{\min})}$。外側は $\int e^{\beta U}dy\simeq e^{\beta U(x_{\max})}\sqrt{2\pi k_BT/\vert U''(x_{\max})\vert}$。積を $D = k_BT/\gamma$ で割ると $k_BT$ が消えて上の式になる。次元は $\sqrt{(MT^{-2})^2}/(MT^{-1}) = T^{-1}$。

次の補正はLaplace法の高次項から

$$
\frac{\tau}{\tau_{\mathrm{Kramers}}} = 1 + k_BT\left[\frac{5\,U'''(x_{\min})^2}{24\,U''(x_{\min})^3} - \frac{U''''(x_{\min})}{8\,U''(x_{\min})^2} + \frac{5\,U'''(x_{\max})^2}{24\,\vert U''(x_{\max})\vert^3} + \frac{U''''(x_{\max})}{8\,U''(x_{\max})^2}\right] + O\!\left((k_BT)^2\right)
$$

である【形式的導出。§6.5 のポテンシャルで数値確認】。相対誤差は $O(1/(\beta\Delta U))$ で、障壁が $5k_BT$ 程度では1割ほどずれる。

**誤りやすい点.**

1. 吸収壁を障壁の頂上 $b = x_{\max}$ に置くと $\tau$ は約半分になる。頂上に達した粒子は確率 $1/2$ で元の井戸に戻るためである。遷移率は「頂上を十分越えた点までの平均初到達時刻」の逆数で定義する。
2. 前因子の $\gamma$ は障壁頂上での値である。§6.1 の $D(y)$ つきの式にLaplace法を使うと $k = \frac{\sqrt{U''(x_{\min})\vert U''(x_{\max})\vert}}{2\pi\gamma(x_{\max})}e^{-\beta\Delta U}$ となり、井戸の底の摩擦は効かない。
3. $1/\tau$ を「率」と呼べるのは、脱出時刻が近似的に指数分布に従う（無記憶）からである。$\beta\Delta U\to\infty$ で $\tau/E[\tau]$ が平均1の指数分布に分布収束する【引用: Day 1983】。
4. 対称な二重井戸では、FP作用素の最小の非零固有値は $\lambda_1\simeq2k$（両方向の率の和）で、$k$ そのものではない。

### 6.3 低減衰の場合：摩擦依存性とturnover

$\omega_0 = \sqrt{U''(x_{\min})/m}$、$\omega_b = \sqrt{\vert U''(x_{\max})\vert/m}$ とし、$I(E_b) = \oint p\,dq$ を障壁の高さのエネルギーをもつ井戸内の周期軌道の作用とする。

| 領域 | 条件 | 率 $k$ |
|---|---|---|
| 強摩擦（過減衰） | $\gamma/m\gg\omega_b$ | $\dfrac{m\,\omega_0\omega_b}{2\pi\gamma}\,e^{-\beta\Delta U}$ |
| 中〜強摩擦（Kramers 1940） | $(\gamma/m)\,\beta I(E_b)\gg1$ | $\dfrac{\omega_0}{2\pi}\cdot\dfrac{\lambda_+}{\omega_b}\,e^{-\beta\Delta U}$ |
| 遷移状態理論（上限） | 摩擦によらない | $\dfrac{\omega_0}{2\pi}\,e^{-\beta\Delta U}$ |
| 弱摩擦（エネルギー拡散律速） | $(\gamma/m)\,\beta I(E_b)\ll1$ | $\dfrac{\gamma}{m}\,\beta I(E_b)\,\dfrac{\omega_0}{2\pi}\,e^{-\beta\Delta U}$ |

ここで $\lambda_+ = \sqrt{\gamma^2/(4m^2) + \omega_b^2} - \gamma/(2m)$ は、障壁頂上で線形化した運動方程式 $\ddot y + (\gamma/m)\dot y - \omega_b^2y = 0$ の正の固有値である【引用: Kramers 1940; Hänggi–Talkner–Borkovec 1990】。$\gamma/m\to\infty$ で $\lambda_+\to m\omega_b^2/\gamma$ となり、第1行 $= \sqrt{U''(x_{\min})\vert U''(x_{\max})\vert}/(2\pi\gamma)\,e^{-\beta\Delta U}$ は定理6に一致する。$\gamma\to0$ で $\lambda_+/\omega_b\to1$ となり遷移状態理論の値に近づくが、この極限は正しくない。弱摩擦では、粒子が障壁を越えるエネルギーを熱浴から受け取る過程が律速になり、率は $\gamma$ に比例して0に向かう。したがって率は $\gamma$ の関数として中間で最大をもつ（Kramers turnover）。弱摩擦の公式は有限障壁の補正が大きく、§6.5 のポテンシャルで $\beta\Delta U = 5$ のとき、エネルギー拡散の平均初到達時刻を積分で求めた値は公式の約 $1.44$ 倍になる。2つの領域をつなぐ公式は Mel'nikov–Meshkov（1986）と Pollak–Grabert–Hänggi（1989）による【引用】。$\lambda_+/\omega_b\le1$ は透過係数で、頂上を一度越えた軌道が引き返す効果（再交差）を表す。次元の確認: $(\gamma/m)\beta I$ は $T^{-1}\cdot(ML^2T^{-2})^{-1}\cdot ML^2T^{-1}$ で無次元。

### 6.4 多次元：Eyring–Kramers公式とLangerの公式

【引用: Bovier–Eckhoff–Gayrard–Klein 2004】$\mathbb{R}^n$ の過減衰系 $\gamma\,dX = -\nabla U\,dt + \sqrt{2\gamma k_BT}\,dW$（$\gamma$ はスカラー定数）で、$U$ が非退化な極小点 $x_{\min}$ と、Hesse行列が負の固有値をちょうど1つ $\lambda_-(z)$ もつ鞍点 $z$ をもち、$z$ が $x_{\min}$ から目的の井戸への最低の峠であるとき、適当な増大条件のもとで

$$
k\simeq\frac{\vert\lambda_-(z)\vert}{2\pi\gamma}\sqrt{\frac{\det\nabla^2U(x_{\min})}{\vert\det\nabla^2U(z)\vert}}\;e^{-\beta[U(z) - U(x_{\min})]}
$$

が成り立つ（誤差項の正確な次数は原論文を要確認）。1次元では定理6に戻る。行列式の比は井戸と峠の「幅」の比で、エントロピー的な寄与を表す。Langer（1969）の公式はこれを低減衰系などに拡張したもので、$\vert\lambda_-\vert/\gamma$ を「鞍点で線形化した決定論的力学の唯一の正の固有値 $\lambda_+$」に、$U$ をエネルギー関数に置き換える。§6.3 の第2行はその1自由度の場合である。

**適用限界.** これらはすべて定常分布が $e^{-\beta E}$ の形に書ける系（詳細釣り合い、またはその一般化）の公式である。非勾配系では指数は準ポテンシャルの差に置き換わり、前因子はHesse行列だけでは決まらない【引用: Bouchet–Reygner 2016】。

### 6.5 数値検証

$U(x) = x^4/4 - x^2/2$（$x_{\min} = -1$、$x_{\max} = 0$、$\Delta U = 1/4$、$U''(\mp1) = 2$、$U''(0) = -1$）、$\gamma = 1$、出発点 $-1$、吸収壁 $b = 1$ で、§6.1 の二重積分を数値積分した値と定理6を比べた。§6.2 の補正式はこのポテンシャルで $1 + \tfrac32k_BT$ になる。

| $\beta\Delta U$ | 厳密値／Kramers公式 | 補正式 $1 + \tfrac32k_BT$ | 吸収壁を頂上に置いた場合／Kramers公式 |
|---|---|---|---|
| 1.25 | 1.231 | 1.300 | 0.512 |
| 2.5 | 1.224 | 1.150 | 0.569 |
| 5 | 1.107 | 1.075 | 0.549 |
| 10 | 1.043 | 1.038 | 0.522 |
| 20 | 1.020 | 1.019 | 0.510 |

比は1に、頂上に壁を置いた場合は $1/2$ に近づく。$k_BT = 0.1$ でEuler–Maruyama法（刻み $2\times10^{-3}$、4000本）で直接測った平均初到達時刻は $66.9\pm1.0$ で、二重積分の値 $66.27$ と合う（標準偏差／平均は $0.96$ で、指数分布の値1に近い）。低減衰系（$m = 1$、$k_BT = 0.05$、1000本）では、$\gamma = 1$ でシミュレーション $1081\pm32$ に対し Kramersの中〜強摩擦公式の逆数は $1067$、遷移状態理論は $659$ で、後者は明確に合わない。$\gamma = 5$ ではシミュレーション $3669\pm121$、Kramers公式 $3424$、過減衰公式 $3297$ である。この系では $I(E_b) = 4/3$ で $(\gamma/m)\beta I(E_b)\approx27$（$\gamma = 1$）なので、弱摩擦領域には入っていない。摩擦をさらに下げた模擬（第三者検証、BAOAB法）では、平均時間は $\gamma = 1,\ 0.1,\ 0.02,\ 0.005$ で $1169\pm19$、$1067\pm16$、$2830\pm36$、$8752\pm157$ となり、中間の摩擦で最小になる（turnover）。$\gamma = 0.005$ での弱摩擦公式の値は $4945$ で、模擬より大幅に小さい。有限障壁の補正に加えて、$(\gamma/m)\beta I(E_b)\approx0.13$ がまだ十分小さくないためと考えられる。

## 7. 非勾配系：定常確率流とドリフトの分解

この節以降 $k_B = 1$ とし、$a = \sigma\sigma^{\top} = 2D(x)$ と書く。

### 7.1 分解

**設定.** $\mathbb{R}^n$ 上の $dX = b(X)\,dt + \sigma(X)\,dW$ が $C^2$ 級で正の定常密度 $p_{\mathrm{ss}}$ をもつと仮定する（存在は仮定であり、一般には保証されない）。$J_{\mathrm{ss}} = b\,p_{\mathrm{ss}} - \nabla\cdot(Dp_{\mathrm{ss}})$、$\Phi := -\log p_{\mathrm{ss}}$、$v_{\mathrm{ss}} := J_{\mathrm{ss}}/p_{\mathrm{ss}}$ とおく。$\Phi$ は定常密度から作る地形で、ドリフトのポテンシャル $U$、小ノイズ用に強さを掛けた $\phi_\varepsilon = -\varepsilon\log p_{\mathrm{ss}} = \varepsilon\Phi$、その極限の準ポテンシャル $V$（§7.5）とは別の量である。標準正規分布の分布関数の $\Phi$ でもない。

**命題【証明】.** 次が成り立つ。

$$
b = -D\nabla\Phi + \nabla\cdot D + v_{\mathrm{ss}}, \qquad \nabla\cdot v_{\mathrm{ss}} = v_{\mathrm{ss}}\cdot\nabla\Phi
$$

$D$ が定数なら $b = -D\nabla\Phi + J_{\mathrm{ss}}/p_{\mathrm{ss}}$ である。また生成作用素は

$$
L f = \underbrace{e^{\Phi}\,\nabla\cdot\!\left(e^{-\Phi}D\nabla f\right)}_{L^2(p_{\mathrm{ss}})\text{で対称}} + \underbrace{v_{\mathrm{ss}}\cdot\nabla f}_{L^2(p_{\mathrm{ss}})\text{で反対称}}
$$

と分解される。

*証明.* $\nabla\cdot(Dp_{\mathrm{ss}}) = (\nabla\cdot D)p_{\mathrm{ss}} - p_{\mathrm{ss}}D\nabla\Phi$ を $J_{\mathrm{ss}}$ の定義に入れて $p_{\mathrm{ss}}$ で割ると第1式。第2式は $0 = \nabla\cdot(p_{\mathrm{ss}}v_{\mathrm{ss}}) = p_{\mathrm{ss}}(\nabla\cdot v_{\mathrm{ss}} - v_{\mathrm{ss}}\cdot\nabla\Phi)$。生成作用素の分解は、第1項を展開すると $D:\nabla\nabla f + (\nabla\cdot D - D\nabla\Phi)\cdot\nabla f$ になることと第1式による。対称性・反対称性は §10 で示す。$\blacksquare$

**注意.** この分解は $b$ だけでなく $D$ にも依存する。ノイズを変えれば $\Phi$ も $v_{\mathrm{ss}}$ も非線形に変わる。ベクトル場 $b$ のHelmholtz分解（勾配部分と発散0の部分）とは別物であり、$v_{\mathrm{ss}}$ は発散0でも $\nabla\Phi$ に直交でもない。成り立つのは $\nabla\cdot v_{\mathrm{ss}} = v_{\mathrm{ss}}\cdot\nabla\Phi$ だけである。

### 7.2 $\Phi = -\log p_{\mathrm{ss}}$ は一般にLyapunov関数ではない

決定論的力学 $\dot x = b(x)$ に沿って（$D$ 定数のとき）

$$
\frac{d}{dt}\Phi(x(t)) = \nabla\Phi\cdot b = -\nabla\Phi\cdot D\nabla\Phi + \nabla\cdot v_{\mathrm{ss}}
$$

であり、第2項の符号は定まらない。

**反例1（加法的ノイズ、2次元）【証明＋数値確認】.** $D > 0$、$c > D$ を定数とし、拡散行列を $2D$ 倍の単位行列、ドリフトを

$$
b(x, y) = \big(-Dx - cx(1 - y^2),\ -Dy + cy(1 - x^2)\big)
$$

とする。$p = (2\pi)^{-1}e^{-(x^2 + y^2)/2}$ は定常FP方程式を満たす（$\Phi = (x^2 + y^2)/2$、$v_{\mathrm{ss}} = c\,(-x(1 - y^2),\ y(1 - x^2))$ で、$p\,v_{\mathrm{ss}}$ は流れ関数 $cxy\,e^{-(x^2 + y^2)/2}$ から作った発散0の場）。一方、原点での $b$ のJacobi行列の固有値は $-(D + c)$ と $c - D > 0$ で、**原点は決定論的力学の鞍点**である。つまり定常分布の最大点が決定論的力学の不安定な平衡点になっている。$\nabla\Phi\cdot b = -D(x^2 + y^2) + c(y^2 - x^2)$ は $y$ 軸上で正である。爆発しないことは $L(x^2 + y^2) = -2(D + c)x^2 + 2(c - D)y^2 + 4D\le2(c - D)(x^2 + y^2) + 4D$ とKhasminskiiの判定条件から従う。無限小不変な確率測度が実際に不変測度になることは一般論の引用が必要（要確認）なので、$D = 1$、$c = 2$ のシミュレーションで定常分布が標準正規分布になることを確かめた（§11）。

**反例2（乗法的ノイズ、1次元）.** §4.3 の例2で $\sigma^2 > \sigma_c^2$ のとき、$\Phi$ は決定論的力学の安定平衡点 $x = \tfrac12$ で極大になる。

線形系（Ornstein–Uhlenbeck過程）では $\frac{d}{dt}\Phi = -x^{\top}C^{-1}D_0C^{-1}x\le0$ となり $\Phi$ はLyapunov関数である。反例は非線形性から生じる。

### 7.3 $\Phi$ は座標変換で不変でない

$p_{\mathrm{ss}}$ は関数ではなく密度なので、座標変換 $y = h(x)$ で $\tilde\Phi(y) = \Phi(x) + \log\vert\det\nabla h(x)\vert$ と変わり、極小点の位置も数も変わりうる。例: $Y\sim N(\mu, s^2)$、$X = e^Y$ のとき、$Y$ の密度の最大点は $\mu$ だが $X$ の密度の最大点は $e^{\mu - s^2}$ で、$e^\mu$ ではない。発現量そのものと対数発現量とで「地形」の谷の位置が異なるので、$-\log p_{\mathrm{ss}}$ をポテンシャル地形と呼ぶときは座標（と基準測度）を必ず明記する。

### 7.4 エントロピー生成率とその分解

全変数が時間反転で偶であり、ノイズが単一の熱浴に由来する（$D^{-1}$ が摩擦を表す）とき、定常状態のエントロピー生成率は

$$
\sigma_{\mathrm{ss}} = \int v_{\mathrm{ss}}^{\top}D^{-1}v_{\mathrm{ss}}\,p_{\mathrm{ss}}\,dx\ \ge0
$$

で、等号は $J_{\mathrm{ss}}\equiv0$ のときに限る（導出は §8.2）。数学的には、これは順方向の道測度と時間反転した道測度の間の相対エントロピーの時間あたりの増加率である【引用: Lebowitz–Spohn 1999; Jiang–Qian–Qian 2004】。

時間発展する密度 $p_t$ について $v = J/p$ とおくと $v - v_{\mathrm{ss}} = -D\nabla\log(p/p_{\mathrm{ss}})$ である。

**命題【証明】.** $b$ が時間によらないとき、全エントロピー生成率は

$$
\int v^{\top}D^{-1}v\,p\,dx = \underbrace{\int v_{\mathrm{ss}}^{\top}D^{-1}v_{\mathrm{ss}}\,p\,dx}_{\sigma_{\mathrm{hk}}\ge0} + \underbrace{\int\nabla\log\tfrac{p}{p_{\mathrm{ss}}}\cdot D\,\nabla\log\tfrac{p}{p_{\mathrm{ss}}}\;p\,dx}_{\sigma_{\mathrm{ex}}\ge0}, \qquad \frac{d}{dt}\mathrm{KL}(p_t\Vert p_{\mathrm{ss}}) = -\sigma_{\mathrm{ex}}
$$

と分解される（境界項が消えることを仮定）。

*証明.* 交差項は $-2\int\nabla\log(p/p_{\mathrm{ss}})\cdot v_{\mathrm{ss}}\,p\,dx = -2\int\nabla(p/p_{\mathrm{ss}})\cdot J_{\mathrm{ss}}\,dx = 2\int(p/p_{\mathrm{ss}})\,\nabla\cdot J_{\mathrm{ss}}\,dx = 0$。また $\frac{d}{dt}\mathrm{KL} = \int\partial_tp\,\log(p/p_{\mathrm{ss}})\,dx = \int J\cdot\nabla\log(p/p_{\mathrm{ss}})\,dx$ に $J = p\,v_{\mathrm{ss}} - pD\nabla\log(p/p_{\mathrm{ss}})$ を入れ、同じ交差項が0になることを使う。$\blacksquare$

$\sigma_{\mathrm{hk}}$ は定常状態を維持するための散逸（housekeeping）、$\sigma_{\mathrm{ex}}$ は定常状態への緩和に伴う散逸（excess）で、後者は相対Fisher情報量の形をしている。平衡系では $\sigma_{\mathrm{hk}} = 0$ で、$\mathrm{KL}(p_t\Vert p_{\mathrm{eq}})$ は自由エネルギーの差を $T$ で割ったものに等しい。

### 7.5 準ポテンシャル（概略）

ノイズを $a = \varepsilon a_0$（小ノイズの規約 $dX = b\,dt + \sqrt{\varepsilon}\,\sigma_0\,dW$、$a_0 = \sigma_0\sigma_0^{\top}$）と書き $\varepsilon\to0$ とすると、適当な条件のもとで $\phi_\varepsilon := -\varepsilon\log p_{\mathrm{ss}}\to V$ となる。$\phi_\varepsilon = \varepsilon\Phi$ で、$\Phi$ 自身は $1/\varepsilon$ の速さで大きくなる。$V$ はHamilton–Jacobi方程式 $b\cdot\nabla V + \frac12\nabla V\cdot a_0\nabla V = 0$ を満たし、$b = -\frac12a_0\nabla V + \ell$、$\ell\cdot\nabla V = 0$ と**直交**分解される。このとき $\frac{d}{dt}V(x(t)) = -\frac12\nabla V\cdot a_0\nabla V\le0$ で、$V$ は決定論的力学のLyapunov関数になる。またFreidlin–Wentzellの作用 $\frac12\int(\dot x - b)^{\top}a_0^{-1}(\dot x - b)\,dt$ の下限として定義されるので、座標変換で不変なスカラーである。有限ノイズの $\Phi$ にない2つの性質（Lyapunov性と座標不変性）を $V$ はもつ。ただし $V$ は一般に微分不可能な点をもち、多重安定系では大域的な $V$ の構成に吸引域ごとの貼り合わせが要る。詳細と最小作用経路は別ノート「大偏差原理・Freidlin–Wentzell理論」に委ねる。

**規約の注意.** 上の規約はFreidlin–Wentzellの標準形で、$b = -\nabla U$、$a_0 = I$ の勾配系に対して $V = 2U$（障壁では $V = 2\Delta U$）である。物理側の書き方 $dX = -\nabla U\,dt + \sqrt{2D}\,dW$ とは $\varepsilon = 2D$ で対応し、$p_{\mathrm{ss}}\propto e^{-V/\varepsilon} = e^{-U/D}$ は同じ分布である。$-D\log p_{\mathrm{ss}}$ の極限を準ポテンシャルと呼ぶ文献では、値が $V/2 = U$ になる。因子2は文献ごとに確認する。

## 8. 確率熱力学

**設定.** 1次元過減衰系（$\gamma$、$T$ は定数、$k_B = 1$、$D = T/\gamma$）

$$
\gamma\,dX_t = F(X_t, \lambda_t)\,dt + \sqrt{2\gamma T}\,dW_t, \qquad F = -\partial_xU(x, \lambda) + f(x, \lambda)
$$

を考える。$\lambda_t$ は外部から操作する $C^1$ 級のパラメータ、$f$ は非保存力である。密度 $p(x,t)$ の確率流は $J = (F/\gamma)p - D\,\partial_xp$。エントロピー生成率には必ず添字をつけ（$\sigma_{\mathrm{tot}}$ など）、ノイズ係数の $\sigma$ と区別する。

**補題【証明】.** 滑らかな $g$ に対し $E[g(X_t)\circ dX_t] = \left(\int g\,J\,dx\right)dt$。

*証明.* $g\circ dX = g\,dX + \tfrac12g'\,d[X] = g(F/\gamma)\,dt + Dg'\,dt + g\sqrt{2D}\,dW$。期待値を取り、$\int Dg'p\,dx = -\int gD\,\partial_xp\,dx$ と部分積分する。$\blacksquare$

Stratonovich積で書いた「力×変位」の平均が確率流で表されることが、以下のすべての計算の基礎になる。

### 8.1 Sekimotoの確率的エネルギー論

**定義.** 系が熱浴から受け取る熱を、熱浴が及ぼす力（摩擦力とランダム力の和）のする仕事として定める。力の釣り合い $0 = -\gamma\dot X + \xi + F$ を使うと

$$
\delta Q := (-\gamma\dot X + \xi)\circ dX = -F\circ dX = (\partial_xU - f)\circ dX, \qquad \delta W := \partial_\lambda U\,d\lambda + f\circ dX
$$

である。$\delta W$ は外部が系にする仕事。記号 $\delta$ は、状態量の微分ではなく道に依存する量の増分であることを示す（Diracのデルタ関数 $\delta(t)$ とは無関係）。浴へ散逸する熱は $q := -Q$ と書く。

**命題（道ごとの第一法則）【証明】.** 各々の道について $dU(X_t, \lambda_t) = \delta Q + \delta W$。

*証明.* Stratonovich積では通常の連鎖律が成り立ち、$dU = \partial_xU\circ dX + \partial_\lambda U\,d\lambda$。$\blacksquare$

**なぜStratonovich積か.** (i) 連鎖律が成り立たなければ第一法則が道ごとに閉じない。(ii) Itô積で定義すると $\partial_xU\,dX = \partial_xU\circ dX - D\,\partial_x^2U\,dt$ で、系統的な項だけずれる。平衡（$f = 0$、$\lambda$ 固定）で確かめると、補題より $\langle \delta Q\rangle = \int U'J\,dx\,dt = 0$ だが、Itô積では $\langle U'\,dX\rangle = -\langle U'^2\rangle dt/\gamma\ne0$ となり、平衡で熱が流れ続けることになってしまう（差は $\langle U'^2\rangle = T\langle U''\rangle$ でちょうど説明される）。(iii) 低減衰系から出発すれば積の解釈の問題は生じず、その過減衰極限がStratonovich型の定義になる【引用: Sekimoto 2010】。

### 8.2 確率的エントロピーとエントロピー生成率

**定義（Seifert 2005）.** $p(x,t)$ をFP方程式の解として、道に沿った系のエントロピーを $s_t := -\log p(X_t, t)$、媒質のエントロピー変化を $\Delta s_{\mathrm{m}} := q/T = \frac1T\int F\circ dX$、全エントロピー生成を $\Delta s_{\mathrm{tot}} := \Delta s_{\mathrm{m}} + \Delta s$ とする。$\langle s_t\rangle$ はShannonエントロピー $-\int p\log p\,dx$ である。

**定理7【証明】.**

$$
ds_{\mathrm{tot}} = -\frac{\partial_tp}{p}\,dt + \frac{J}{Dp}\circ dX, \qquad \langle\dot s_{\mathrm{tot}}\rangle = \int\frac{J(x,t)^2}{D\,p(x,t)}\,dx\ \ge0
$$

*証明.* Stratonovichの連鎖律で $ds = -\frac{\partial_tp}{p}dt - \frac{\partial_xp}{p}\circ dX$。$J$ の定義と $\gamma D = T$ から $\frac{\partial_xp}{p} = \frac FT - \frac{J}{Dp}$ なので $ds = -\frac{\partial_tp}{p}dt + \frac{J}{Dp}\circ dX - \frac FT\circ dX$、最後の項は $-ds_{\mathrm{m}}$。平均は $\langle\partial_tp/p\rangle = \int\partial_tp\,dx = 0$ と補題（$g = J/(Dp)$）による。$\blacksquare$

第二法則は平均についての主張であり、個々の道では $\Delta s_{\mathrm{tot}} < 0$ が起こりうる。その頻度を定量化するのが次のゆらぎの定理である。多次元では $\int J^{\top}D^{-1}J/p\,dx$ となる（§7.4）。

### 8.3 道測度の比と積分型ゆらぎの定理

【形式的導出】時間を刻み、中点で評価すると、道の確率密度（Onsager–Machlup汎関数）は

$$
\mathcal{P}[x(\cdot)\mid x_0]\propto\exp\!\left(-\int_0^\tau\left[\frac{\gamma}{4T}\left(\dot x - \frac F\gamma\right)^2 + \frac{1}{2\gamma}\,\partial_xF\right]dt\right)
$$

である。時間反転した道 $\tilde x(t) = x(\tau - t)$ を、反転した操作 $\tilde\lambda(t) = \lambda(\tau - t)$ のもとで考えると、$\dot x\to-\dot x$ となるだけなので、指数の差は $-\frac{\gamma}{4T}\left[(\dot x - F/\gamma)^2 - (\dot x + F/\gamma)^2\right] = \dot xF/T$ で、

$$
\log\frac{\mathcal{P}[x(\cdot)\mid x_0]}{\tilde{\mathcal{P}}[\tilde x(\cdot)\mid\tilde x_0]} = \frac1T\int_0^\tau F\circ dX = \Delta s_{\mathrm{m}}
$$

となる。**浴へ散逸した熱を温度で割ったものは、道とその時間反転の確率の比の対数である。** これが熱の定義（§8.1）の統計的な意味で、Stratonovich積になるのは中点評価が時間反転で不変だからである。

**定理8（積分型ゆらぎの定理）.** 任意の初期密度 $p_0 > 0$、任意の操作 $\lambda_t$、任意の時間 $\tau$ について

$$
\left\langle e^{-\Delta s_{\mathrm{tot}}}\right\rangle = 1, \qquad\text{したがって}\quad\langle\Delta s_{\mathrm{tot}}\rangle\ge0,\quad P(\Delta s_{\mathrm{tot}}\le-\zeta)\le e^{-\zeta}\ (\zeta > 0)
$$

【形式的導出】$e^{-\Delta s_{\mathrm{tot}}} = \frac{p_\tau(x_\tau)}{p_0(x_0)}\cdot\frac{\tilde{\mathcal{P}}[\tilde x\mid\tilde x_0]}{\mathcal{P}[x\mid x_0]}$ なので、順方向の道の重み $p_0(x_0)\mathcal{P}[x\mid x_0]$ で平均すると、$\tilde x_0 = x_\tau$ に注意して $\int p_\tau(\tilde x_0)\tilde{\mathcal{P}}[\tilde x\mid\tilde x_0]\,\mathcal{D}\tilde x = 1$（初期密度 $p_\tau$ の逆過程の全確率）となる。不等式はJensenの不等式とMarkovの不等式による。厳密には、順過程の道測度と、逆過程の道測度の時間反転との相互絶対連続性をGirsanovの定理と拡散過程の時間反転から示す【引用: Lebowitz–Spohn 1999; Chetrite–Gawędzki 2008】。

**命題（定常状態でのマルチンゲール性）【証明】.** $M_t := e^{-\Delta s_{\mathrm{tot}}(t)}$ はItôの公式により

$$
dM_t = M_t\left[\frac{2\,\partial_tp}{p}(X_t, t)\,dt - \sqrt{\frac2D}\,\frac{J}{p}(X_t, t)\,dW_t\right]
$$

を満たす（ドリフトはSymPyで確認）。したがって定常状態（$\lambda$ 固定、$p = p_{\mathrm{ss}}$）では $M$ は正の局所マルチンゲールであり、$J_{\mathrm{ss}}/p_{\mathrm{ss}}$ が有界ならNovikovの条件から真のマルチンゲールである。

非定常のとき $M$ はマルチンゲールでないが、定理8は各時刻で成り立つ（両者は矛盾しない）。定常状態では任意抽出定理とDoobの不等式が使え、$P\!\left(\inf_{t\ge0}\Delta s_{\mathrm{tot}}(t)\le-\zeta\right)\le e^{-\zeta}$ など停止時刻に関する結果が従う【引用: Neri–Roldán–Jülicher 2017】。計数過程の尤度比マルチンゲール（SV2）と同じ構造である。

### 8.4 Jarzynski等式とCrooksの関係式

**定理9（Jarzynski等式）【証明。下記PDEの解の一意性と可積分性を仮定】.** $f = 0$、$Z_\lambda = \int e^{-\beta U(x,\lambda)}dx < \infty$、$\mathcal{F}(\lambda) = -T\log Z_\lambda$ とする。$X_0$ が $\lambda_0$ での平衡分布に従うとき、仕事 $W_\tau = \int_0^\tau\partial_\lambda U(X_t, \lambda_t)\,\dot\lambda_t\,dt$ について、操作の速さによらず

$$
\left\langle e^{-\beta W_\tau}\right\rangle = e^{-\beta[\mathcal{F}(\lambda_\tau) - \mathcal{F}(\lambda_0)]}
$$

*証明（Hummer–Szabo 2001、Feynman–Kacの公式）.* 試験関数 $\psi$ に対しItôの公式から

$$
d\!\left(\psi(X_t)e^{-\beta W_t}\right) = e^{-\beta W_t}\left[(L_{\lambda_t}\psi)(X_t) - \beta\dot\lambda_t\,\partial_\lambda U\,\psi(X_t)\right]dt + (\text{マルチンゲール項})
$$

である。重みつき密度 $g(x,t)$ を $\int\psi\,g\,dx = E[\psi(X_t)e^{-\beta W_t}]$ で定めると、期待値を取って $L$ を共役に移すことで

$$
\partial_tg = L_{\lambda_t}^*g - \beta\dot\lambda_t\,\partial_\lambda U(x, \lambda_t)\,g, \qquad g(x, 0) = \frac{e^{-\beta U(x,\lambda_0)}}{Z_{\lambda_0}}
$$

を得る。$g(x,t) = e^{-\beta U(x,\lambda_t)}/Z_{\lambda_0}$ はこの方程式を満たす（各時刻のBoltzmann分布は $L_{\lambda_t}^*$ で消え、時間微分は第2項に一致する）。一意性より解はこれで、$x$ で積分して $\langle e^{-\beta W_t}\rangle = Z_{\lambda_t}/Z_{\lambda_0}$。$\blacksquare$

Jensenの不等式から $\langle W\rangle\ge\Delta\mathcal{F}$（第二法則）、Markovの不等式から $P(W\le\Delta\mathcal{F} - \zeta)\le e^{-\beta\zeta}$ が従う。初期状態は平衡でなければならないが、終状態は平衡である必要がない。数値では引きずられる調和ポテンシャルで $\langle e^{-\beta W}\rangle = 1.0000$ を確認した（§11）。

**適用限界.** $e^{-\beta W}$ の平均は $W$ が小さい稀な道に支配される。散逸仕事 $\langle W\rangle - \Delta\mathcal{F}$ が $T$ の数倍を超えると、標本平均による $\Delta\mathcal{F}$ の推定量は偏りと分散が非常に大きくなり、必要な標本数は散逸仕事について指数的に増える。等式が正しいことと、それを推定に使えることは別である。

**Crooksの関係式【形式的導出】.** 順方向・逆方向とも平衡から出発するとき、$\log\frac{p_0(x_0)}{\tilde p_0(\tilde x_0)} = \beta(\Delta U - \Delta\mathcal{F})$ と §8.3 の比 $\beta q = \beta(W - \Delta U)$（第一法則）を合わせて、道の確率の比は $e^{\beta(W - \Delta\mathcal{F})}$ になる。仕事の値ごとにまとめると

$$
\frac{P_{\mathrm{F}}(W)}{P_{\mathrm{R}}(-W)} = e^{\beta(W - \Delta\mathcal{F})}
$$

で、両辺に $e^{-\beta W}$ を掛けて積分すればJarzynski等式に戻る。2つの仕事分布の交点が $W = \Delta\mathcal{F}$ を与える。

### 8.5 Hatano–Sasaの等式とhousekeeping熱

**定理10（Hatano–Sasa）【証明。定理9と同じ仮定】.** 非保存力があってよい。$\lambda$ を固定したときの定常密度を $p_{\mathrm{ss}}(x; \lambda) = e^{-\Phi(x;\lambda)}$ とし、$X_0\sim p_{\mathrm{ss}}(\cdot\,; \lambda_0)$ とする。このとき

$$
\left\langle\exp\!\left(-\int_0^\tau\dot\lambda_t\,\partial_\lambda\Phi(X_t; \lambda_t)\,dt\right)\right\rangle = 1
$$

*証明.* 定理9の証明で $\beta U\to\Phi$、$Z\to1$ と置き換える。$g(x,t) = p_{\mathrm{ss}}(x; \lambda_t)$ が $\partial_tg = L_{\lambda_t}^*g - \dot\lambda_t\,\partial_\lambda\Phi\,g$ を満たすこと（$L_\lambda^*p_{\mathrm{ss}}(\cdot\,; \lambda) = 0$ と $\partial_tp_{\mathrm{ss}}(x; \lambda_t) = -\dot\lambda_t\,\partial_\lambda\Phi\,p_{\mathrm{ss}}$）から従う。$\blacksquare$

平衡系では $\Phi = \beta(U - \mathcal{F})$ で指数の中身は $\beta(W - \Delta\mathcal{F})$ となり、Jarzynski等式はこの特別な場合である。

**熱の分解.** $v_{\mathrm{ss}} = J_{\mathrm{ss}}/p_{\mathrm{ss}} = F/\gamma + D\,\partial_x\Phi$ より $F = \gamma v_{\mathrm{ss}} - T\,\partial_x\Phi$。浴へ散逸する熱 $q = \int F\circ dX$ を

$$
q_{\mathrm{hk}} := \int\gamma\,v_{\mathrm{ss}}(X_t; \lambda_t)\circ dX_t, \qquad q_{\mathrm{ex}} := q - q_{\mathrm{hk}} = -T\int\partial_x\Phi\circ dX = -T\left[\Delta\Phi - \int\dot\lambda\,\partial_\lambda\Phi\,dt\right]
$$

と分ける。定理10は $\langle e^{-\Delta\Phi - q_{\mathrm{ex}}/T}\rangle = 1$ と書き直せ、Jensenの不等式から $\langle\Delta\Phi\rangle\ge-\langle q_{\mathrm{ex}}\rangle/T$ を得る。これは定常状態間の遷移に対するClausiusの不等式の拡張である。housekeeping熱については $\langle e^{-q_{\mathrm{hk}}/T}\rangle = 1$ が成り立つ【引用: Speck–Seifert 2005】。平均値の分解は §7.4 の $\sigma_{\mathrm{hk}} + \sigma_{\mathrm{ex}}$ に対応する。

### 8.6 熱力学的不確定性関係

**定理11【証明。Girsanovの定理とCramér–Raoの不等式の正則条件を仮定】.** $\mathbb{R}^n$（または周期境界）の定常な過減衰拡散 $dX = b\,dt + \sigma\,dW$（$a = 2D$、全変数が偶、$X_0\sim p_{\mathrm{ss}}$）と、ベクトル場 $w$ で定まる積分流 $\mathcal{J}_\tau = \int_0^\tau w(X_t)\circ dX_t$ について、すべての $\tau > 0$ で

$$
\frac{\mathrm{Var}(\mathcal{J}_\tau)}{\langle\mathcal{J}_\tau\rangle^2}\ \ge\ \frac{2}{\tau\,\sigma_{\mathrm{ss}}}, \qquad \sigma_{\mathrm{ss}} = \int v_{\mathrm{ss}}^{\top}D^{-1}v_{\mathrm{ss}}\,p_{\mathrm{ss}}\,dx
$$

*証明（Dechant–Sasa 2018 の方法）.* ドリフトを $b_\theta = b + \theta v_{\mathrm{ss}}$ と摂動した道測度の族 $P_\theta$ を考える。$b_\theta p_{\mathrm{ss}} - \nabla\cdot(Dp_{\mathrm{ss}}) = (1 + \theta)J_{\mathrm{ss}}$ は発散0なので、$p_{\mathrm{ss}}$ は $\theta$ によらず定常密度であり、補題の多次元版 $E[w\circ dX] = \left(\int w\cdot J\,dx\right)dt$（証明は同じ）から $\langle\mathcal{J}_\tau\rangle_\theta = \tau\int w\cdot(1 + \theta)J_{\mathrm{ss}}\,dx = (1 + \theta)\langle\mathcal{J}_\tau\rangle_0$。$\mathcal{J}_\tau$ を $(1 + \theta)\langle\mathcal{J}_\tau\rangle_0$ の不偏推定量とみてCramér–Raoの不等式を $\theta = 0$ で使うと $\mathrm{Var}_0(\mathcal{J}_\tau)\ge\langle\mathcal{J}_\tau\rangle_0^2/I(0)$。Girsanovの定理による対数尤度から、道測度のFisher情報量は

$$
I(0) = E\!\left[\int_0^\tau v_{\mathrm{ss}}^{\top}a^{-1}v_{\mathrm{ss}}\,dt\right] = \frac{\tau\,\sigma_{\mathrm{ss}}}{2}
$$

（初期分布は $\theta$ によらないので寄与しない）。$\blacksquare$

**熱力学的不確定性関係は、道測度に対するCramér–Raoの不等式である。** 流れを精度よく（相対ゆらぎを小さく）保つには、それに見合う散逸が必要になる。一定の力で駆動されるリング上の拡散 $dX = v\,dt + \sqrt{2D}\,dW$ では $\langle\mathcal{J}_\tau\rangle = v\tau$、$\mathrm{Var} = 2D\tau$、$\sigma_{\mathrm{ss}} = v^2/D$ で等号が成り立つ。

**適用限界.** この形が成り立つのは、時間によらない駆動のもとでの定常な過減衰拡散（および連続時間Markovジャンプ過程【引用: Barato–Seifert 2015; Gingrich et al. 2016】）である。低減衰系、磁場のある系、離散時間、周期駆動ではそのままでは成り立たず、修正が必要になる。実用上は $\sigma_{\mathrm{ss}}\ge2\langle\mathcal{J}_\tau\rangle^2/(\tau\,\mathrm{Var}(\mathcal{J}_\tau))$ と読み、観測できる流れのゆらぎから散逸の下界を推定する。変数の一部しか観測できない場合でも下界として有効である。

## 9. 次元・単位の確認と無次元化

**確認の手順.** 新しい式を書くたびに次を確かめる。(i) 指数関数の引数は無次元（$\beta U$、$\beta W$、$\Delta s/k_B$）。(ii) $dW$ は $T^{1/2}$、$\delta(t)$ は $T^{-1}$。(iii) $k_B = 1$ とした式を戻すときは、エントロピーに $k_B$ を掛ける（例: $\langle\dot s_{\mathrm{tot}}\rangle = k_B\int J^2/(Dp)\,dx$、次元は $k_B\cdot T^{-1}$）。(iv) 熱力学的不確定性関係の右辺は $2k_B/(\tau\sigma_{\mathrm{ss}})$。

**過減衰系の無次元化.** 長さの尺度 $\ell$（井戸と障壁の距離）、エネルギーの尺度 $\Delta U$ を取り、$x = \ell\tilde x$、$U = \Delta U\,\tilde U$、$t = t_0\tilde t$、$W_t = \sqrt{t_0}\,\tilde W_{\tilde t}$ とおく。時間の尺度を $t_0 = \tau_x := \gamma\ell^2/\Delta U$（決定論的な緩和時間）に選ぶと

$$
d\tilde x = -\tilde U'(\tilde x)\,d\tilde t + \sqrt{2\tilde D}\,d\tilde W, \qquad \tilde D = \frac{k_BT}{\Delta U}
$$

となり、無次元パラメータは $\tilde D$ ただ1つである（無次元の拡散係数。小ノイズの規約 $\sqrt{\varepsilon}\,d\tilde W$ とは $\varepsilon = 2\tilde D$）。Kramers公式は $\tilde k = \frac{\sqrt{\tilde U''_{\min}\vert\tilde U''_{\max}\vert}}{2\pi}e^{-1/\tilde D}$、成立条件は $\tilde D\ll1$ と読める。拡散時間 $\ell^2/D$ を単位に取る流儀では $d\tilde x = -\tilde D^{-1}\tilde U'd\tilde t + \sqrt2\,d\tilde W$ となり、同じ式でも係数の見かけが変わる。

**低減衰系.** 同じ尺度で $\tilde m\,\ddot{\tilde x} = -\dot{\tilde x} - \tilde U' + \sqrt{2\tilde D}\,\dot{\tilde W}$、$\tilde m = m\Delta U/(\gamma^2\ell^2) = \tau_v/\tau_x$。過減衰極限は $\tilde m\to0$、すなわち速度の緩和時間 $\tau_v = m/\gamma$ が位置の緩和時間 $\tau_x$ より十分短いことである。水中のコロイド粒子（半径 $1\,\mu\mathrm{m}$ 程度）では $\tau_v$ は $10^{-7}$ 秒の程度で、通常の観測時間では過減衰近似がよく成り立つ（数値は概算。要確認）。

**遺伝子発現モデルへの注意.** 化学Langevin方程式では状態は分子数（無次元）、反応率は $T^{-1}$ で、$k_BT$ に当たる量はない。ノイズの小ささを表すパラメータは系のサイズ $\Omega$ の逆数であり、小ノイズの規約での $\varepsilon\ (=2\tilde D)\leftrightarrow1/\Omega$ という対応は形式的な類推にとどまる（§4.2 の警告）。

## 10. 平衡と非平衡の区別

**定理12.** $\mathbb{R}^n$ 上の拡散過程で、係数は滑らか、$D$ は正定値、定常密度 $p_{\mathrm{ss}} > 0$ は滑らかで一意、全変数が時間反転で偶とする。次は同値である。

1. 詳細釣り合い: $J_{\mathrm{ss}}\equiv0$。
2. $L$ が $L^2(p_{\mathrm{ss}})$ で対称: $\int f\,(L g)\,p_{\mathrm{ss}}\,dx = \int g\,(L f)\,p_{\mathrm{ss}}\,dx$（$f, g\in C_c^\infty$）。
3. 定常過程が時間反転対称: $(X_t)_{0\le t\le t_0}$ と $(X_{t_0 - t})_{0\le t\le t_0}$ が同じ法則をもつ。
4. エントロピー生成率が0: $\sigma_{\mathrm{ss}} = 0$。
5. ポテンシャル条件: $D^{-1}(b - \nabla\cdot D)$ が勾配場 $-\nabla\psi$ で、$e^{-\psi}$ が可積分。

*証明.* (1)⇔(2)【証明】: 部分積分で

$$
\int f\,(L g)\,p_{\mathrm{ss}}\,dx = -\int\nabla f\cdot D\nabla g\;p_{\mathrm{ss}}\,dx + \int f\,J_{\mathrm{ss}}\cdot\nabla g\,dx
$$

である（$\int f\,p\,D_{ij}\partial_i\partial_jg = -\int\partial_i(fpD_{ij})\,\partial_jg$ を展開し、$J_j = b_jp - \partial_i(D_{ij}p)$ でまとめる）。第1項は対称。第2項は $\nabla\cdot J_{\mathrm{ss}} = 0$ より $\int J_{\mathrm{ss}}\cdot\nabla(fg)\,dx = 0$ だから反対称で、$\int(fL g - gL f)\,p_{\mathrm{ss}}\,dx = 2\int f\,J_{\mathrm{ss}}\cdot\nabla g\,dx$。これがすべての $f, g$ で0になるのは $J_{\mathrm{ss}}\equiv0$ のときに限る。(1)⇔(4)【証明】: $D^{-1}$ が正定値だから。(1)⇔(5)【証明】: (1)なら §7.1 より $b - \nabla\cdot D = -D\nabla\Phi$。逆に(5)なら $e^{-\psi}/Z$ は確率流0の定常密度で、一意性から $p_{\mathrm{ss}}$ に一致する。(2)⇔(3)【引用】: 生成作用素の対称性から半群の対称性、有限次元分布の対称性へ進む部分には作用素の定義域（本質的自己共役性）の議論が要る【Pavliotis 2014, 4章; Jiang–Qian–Qian 2004】。$\blacksquare$

時間反転した定常過程の生成作用素は対称部分をそのままにして反対称部分の符号を変えたもので、ドリフトは $b - 2v_{\mathrm{ss}}$ である。

**前提が外れる場合と誤りやすい点.**

1. **奇の変数があるとき.** 低減衰系の平衡では $J\ne0$ だがエントロピー生成は0である（§2.4）。詳細釣り合いは速度反転を伴う形に一般化され、エントロピー生成率は確率流のうち不可逆な部分だけで書く。定理12の(1)と(4)の同値性をそのまま使ってはならない。
2. **1次元の直線上.** 定常状態では $J$ は定数である。直線全体で $D>0$ の拡散が爆発せず、定常分布をもつなら $J\equiv0$ で、ドリフトや乗法的ノイズの形によらず形式的には詳細釣り合いを満たす。爆発する場合は別で、たとえば $dX = X^2\,dt + \sqrt{2D}\,dW$ は有限時間で $+\infty$ に達し、$-\infty$ から入れ直すと $J\ne0$ の定常密度をもつ。非平衡定常状態が現れるのは、このような場合のほか、リング（周期境界）、境界での駆動、2次元以上の場合である。1遺伝子1変数のモデルが詳細釣り合いを満たすのは系が平衡だからではなく、粗視化で流れが見えなくなっているためである（mRNAとタンパク質を両方残した2変数モデルには一般に定常確率流がある）。
3. **$-\log p_{\mathrm{ss}}$ が存在することと平衡であることは別.** $\Phi$ は定常密度があれば常に定義できる。平衡の内容は「$\Phi$ だけで力学が決まる（$v_{\mathrm{ss}} = 0$）」ことである。
4. **閉路条件.** (5)は、すべての閉曲線 $C$ で $\oint_CD^{-1}(b - \nabla\cdot D)\cdot d\ell = 0$ と同値である。これはMarkov連鎖のKolmogorovの閉路条件の連続版に当たる。リング上の一定の力は局所的には勾配だが大域的にはそうでなく、非平衡定常状態を作る。
5. **粗視化.** 観測した変数だけで計算したエントロピー生成率は真の値の下界にすぎない。観測変数で $J_{\mathrm{ss}} = 0$ でも、背後の系が平衡とは限らない。温度勾配のある系（§3.6）がその例である。
6. **揺動散逸関係との関係.** 第1種の揺動散逸定理（§5.1）は(1)を使って証明した。したがって応答と相関の関係の破れは、(1)〜(5)のどれかの破れと同じ情報をもつ。

## 11. 検証状況

検算スクリプトは3本で、リポジトリには置いていない（作業用の一時フォルダに作成）。再現するときは下表の内容をそのまま実装すればよい。

### 11.1 SymPyによる記号検算（すべて残差0を確認）

| 対象 | 確認した内容 |
|---|---|
| §1.5 | 3変数FP方程式に $\exp(-\beta[mv^2/2 + U + \tau_cz^2/(2\gamma)])$ を代入して0 |
| §2.2 | Klein–Kramers方程式に $e^{-\beta H}$ を代入して0（$\gamma$ 定数、$\gamma(x)$ の両方） |
| §3.3 | 多重スケール展開の有効ドリフトが $-U'/\gamma - k_BT\gamma'/\gamma^2$、拡散係数が $k_BT/\gamma$（$T$ 定数、$T(x)$ の両方） |
| §3.4, §3.6 | Boltzmann分布で確率流0。付加ドリフトを落とすと流れが $k_BT\gamma'/\gamma^2\cdot p$ だけ残る。$T(x)$ では $T^{-1}\exp(-\int U'/k_BT)$ で流れ0、$1/T$ 因子がないと0にならない |
| §4.1, §4.3 | α規約の定常密度の公式。Horsthemke–Lefeverモデルの極値条件の因数分解 |
| §5.1 | 恒等式 $L_1^*p_0 = -\beta L_0^*(Ap_0)$（$\gamma(x)$ つき） |
| §6.3 | $\lambda_+$ が特性方程式の根であること、$\gamma/m\to\infty$ と $\to0$ の極限 |
| §7.2 | 反例1で $L^*p = 0$、原点の固有値 $-(D + c)$ と $c - D$、$\nabla\Phi\cdot b$、$L(x^2 + y^2)$ |
| §8.3 | $e^{-\Delta s_{\mathrm{tot}}}$ のドリフトが $2\partial_tp/p$ 倍になること |

§5.4 は数値行列（3次元、乱数で生成）で確認した。可逆な場合 $MC = D_0$（誤差 $10^{-15}$）。$M = (D_0 + Q)C^{-1}$ の場合は定常共分散が同じ $C$ だが、$MC = D_0 + Q$ は非対称で、時間相関行列も非対称になる。

### 11.2 数値積分・シミュレーション

| 対象 | 方法 | 結果 |
|---|---|---|
| §6.2 定理6と補正式 | 二重積分の数値積分 | §6.5 の表。比は $\beta\Delta U = 20$ で $1.020$ |
| §6.2 誤りやすい点1 | 同上（吸収壁を頂上に） | 比は $0.510$（$\beta\Delta U = 20$） |
| §6.1 の厳密式 | Euler–Maruyama法、4000本 | $66.9\pm1.0$ 対 $66.27$ |
| §6.3 中〜強摩擦公式 | BAOAB法、1000本 | $\gamma = 1$: $1081\pm32$ 対 $1067$。$\gamma = 5$: $3669\pm121$ 対 $3424$ |
| §3.2 定理4 | $\gamma(x) = 1 + 0.5\tanh x$、$U = 0$、$k_BT = 1$、$X_0 = 0$ で $t = 0.2$ の平均変位 | Itô $-0.003$、Stratonovich $-0.047$、反Itô $-0.096$（各 $\pm0.0015$）。低減衰系は $m = 0.02$ で $-0.072$、$m = 0.005$ で $-0.093$（$\pm0.002$）で、反Itôの値に近づく |
| §7.2 反例1 | $D = 1$、$c = 2$、原点から出発、Euler–Maruyama法 | $E[x^2] = 1.005$、$E[y^2] = 0.997$、$E[x^4] = 3.04$、$E[x^2y^2] = 0.998$、$P(\vert x\vert < 1) = 0.682$ |
| §8.4 定理9 | $U = (x - \lambda)^2/2$、$\lambda = t$、$\tau = 2$、20万本 | $\langle e^{-\beta W}\rangle = 1.0000$、$\langle W\rangle = 1.138$（理論 $1.135$）、$\mathrm{Var}(W)/(2T\langle W\rangle) = 0.999$ |
| §8.1 第一法則 | 同上、中点則で熱を計算 | 残差の平均絶対値 $10^{-3}$（刻み幅の程度） |
| §8.6 等号の例 | 正規乱数 | 積は $1.989$（理論値2） |

低減衰系の $\gamma = 5$ の差（約7%）は有限障壁の補正（過減衰の厳密計算で同じ温度のとき約11%）の範囲内だが、標本誤差も同程度である。

### 11.3 別経路の手計算で確かめたもの

§1.2 の部分積分と相殺項の打ち消し、§1.3 の共分散、§1.4 のOhmic極限の係数、§3.2 の積の微分、§3.4 のFP形、§5.2 のGreen–Kubo積分、§5.3 の調和振動子での検算、§6.1 の微分による確認、§6.3 の $I(E_b) = 4/3$、§7.4 の交差項、§8.5 の $q_{\mathrm{ex}}$ の恒等式、§9 の無次元化、各式の次元。

### 11.4 未検証・要確認

- 引用した厳密な定理の仮定と収束の意味: 定理3、定理4、§3.5 の多次元公式（1次元だけ検算した）、Wong–Zakaiの定理、§6.4 の誤差項、定理12の(2)⇔(3)。
- §1.4 のMarkov極限の厳密化。
- §6.3 の弱摩擦公式の極限値（turnover は §6.5 の模擬で確認したが、公式の値に収束するところまでは見ていない）。Langerの公式、非勾配系の遷移率。
- §6.2 の脱出時刻の指数分布性（$\beta\Delta U = 2.5$ で標準偏差／平均 $= 0.96$ を見ただけ）。
- 定理8の非定常の場合とCrooksの関係式の厳密な証明（本文は形式的導出のみ。どちらも査読で数値を確かめた）。housekeeping熱の等式（引用のみ。査読で生成作用素の恒等式を確かめた）。
- 定理11の正則条件。不等式は、査読で傾いたリングと §7.2 の反例1について数値で確かめた。
- §7.2 反例1で、無限小不変測度が不変測度になることの理論的根拠（数値でのみ確認）。
- §4.2 の拡散近似と準ポテンシャルの不一致、§5.1 の非平衡での応答公式、§9 のコロイドの数値。

## 12. 後続モデルへの指示

### 12.1 PH7の章構成案

本ノートを PH7「確率物理学」（13章、300ページ程度を想定）に展開するときの構成案。括弧内は本ノートの対応箇所。

1. Brown運動の物理: Einstein・Smoluchowski・Perrin、次元と尺度（§0、§9）
2. 熱浴模型と一般化Langevin方程式（§1）
3. 低減衰Langevin方程式とKlein–Kramers方程式（§2）
4. 過減衰極限と位置依存摩擦（§3）
5. 乗法的ノイズの解釈とノイズ誘起転移（§4）
6. FP方程式の物理: 確率流、境界条件、固有関数展開、Schrödinger型への変換（PR6と分担）
7. 線形応答、揺動散逸定理、Onsager相反関係（§5）
8. 初到達時刻とKramers率（§6）
9. 非勾配系、定常確率流、平衡と非平衡（§7、§10）
10. 確率熱力学I: エネルギー論、エントロピー生成、ゆらぎの定理（§8.1〜8.3）
11. 確率熱力学II: Jarzynski・Crooks・Hatano–Sasa、熱力学的不確定性関係（§8.4〜8.6）
12. マスター方程式と化学Langevin方程式、離散系の確率熱力学（MB2への橋渡し）
13. 応用: 分子モーター、遺伝子発現のエネルギーコスト、情報熱力学の入口

第6章と第12章は本ノートに対応する先行原稿がない。第6章は PR6 の設計書と重複しないよう、物理的な読み方（確率流と境界条件、Kramers問題のための固有値）に絞る。

### 12.2 追加すべき演習

1. 定理1の導出を、相殺項なしのHamiltonianでやり直し、ポテンシャルの繰り込みを確認する（易）。
2. 記憶核が2つの指数関数の和のとき、Markov埋め込みと定常分布を求める（中）。
3. §3.2 の導出を、摩擦が一定でノイズ振幅だけが位置に依存する場合に行い、Itô型になることを示す（中）。
4. §3.4 の表の4行それぞれについて定常分布を導く（易）。
5. Horsthemke–Lefeverモデルで、変数変換 $y = \log(x/(1-x))$ を行い、$y$ の密度の峰の条件が変わることを確かめる（中。§7.3 と接続）。
6. 調和ポテンシャル中の低減衰粒子について $\chi(\omega)$ と $S(\omega)$ を求め、§5.3 の関係を確かめる（中）。
7. §6.2 の補正式をLaplace法の高次項から導く（難）。
8. 2次元線形系で $\sigma_{\mathrm{ss}}$ を $M$、$D_0$ で表す（中）。
9. 引きずられる調和ポテンシャルで仕事の分布がGaussであることを示し、Jarzynski等式とCrooksの関係式を直接確かめる（中）。
10. 定理11の証明で摂動を $b_\theta = b + \theta u$（一般の $u$）に変えると何が得られるかを調べる（難）。

### 12.3 追加すべき数値実験（SIM教材と共有）

1. 有限個（$N = 10$〜$10^4$）の振動子熱浴を直接積分し、記憶核の再帰と $N$ 依存性を見る。
2. §11.2 の位置依存摩擦の実験を $m$ を変えて行い、収束の次数を見る。
3. Horsthemke–Lefeverモデルのヒストグラムを3つの規約で描く。
4. Kramers率の摩擦依存性を $\gamma/m = 10^{-3}$〜$10^2$ で測り、turnoverを再現する（未検証項目の解消）。
5. 2次元の非勾配系で $p_{\mathrm{ss}}$、$J_{\mathrm{ss}}$、$\sigma_{\mathrm{ss}}$ をFP方程式の数値解とシミュレーションの両方から求め、定理11を確かめる。
6. Crooksの関係式を順・逆の仕事分布の交点で確かめる。Jarzynski推定量の偏りが散逸仕事とともに増える様子を見る。
7. 定常状態で $e^{-\Delta s_{\mathrm{tot}}}$ の標本平均が時刻によらず1であること、下限の分布が $e^{-\zeta}$ で抑えられることを確かめる。$\langle\Delta s_{\mathrm{tot}}\rangle$ が1を大きく超える長い時間では、稀な道を拾えず標本平均が1を下回るので、短い時間で行う。
8. §7.2 反例1の流線と $p_{\mathrm{ss}}$ の等高線を重ねて描く。

### 12.4 注意点

- **係数.** $a = \sigma\sigma^{\top} = 2D$、$D = k_BT/\gamma$、ノイズは $\sqrt{2\gamma k_BT}\,dW$（力の式）または $\sqrt{2D}\,dW$（速度の式）。文献の式を使う前に、$a$ と $D$ の関係、$\gamma$ が摩擦係数（$MT^{-1}$）か減衰率（$T^{-1}$、本ノートの $\gamma/m$）かを確認する。Hänggi–Talkner–Borkovec（1990）の $\gamma$ は減衰率である。
- **記号の衝突.** $T$（温度と時間の次元）、$\sigma$（ノイズ係数とエントロピー生成率）、$F$（力）と $\mathcal{F}$（自由エネルギー）、$\gamma$（定数）と $\Gamma(t)$（記憶核）、$W$（Brown運動と仕事）。章の冒頭で記号表を置き、仕事は $W_\tau$、Brown運動は $W_t$ として文脈で区別するか、仕事を $\mathcal{W}$ に変える。用語YAMLに登録する。
- **熱の符号.** 本ノートは「系が受け取る熱 $Q$」（Sekimoto）と「浴へ散逸する熱 $q = -Q$」（Seifert）を併記した。章では一方に統一する。
- **ラベルの維持.** 【形式的導出】を【証明】に格上げするときは、仮定を補って全ステップを書く。特に定理4、定理8、Crooksの関係式。
- **一般化のしすぎを避ける.** 「定常確率流0が平衡と同値」は偶の変数に限る。「滑らかなノイズの極限はStratonovich」は1次元または可換な場合に限る。「$-\log p_{\mathrm{ss}}$ は地形」は座標と基準測度を指定したうえでの話で、Lyapunov関数ではない。「熱力学的不確定性関係」は定常な過減衰系に限る。
- **準ポテンシャルの因子2.** §7.5 の規約の注意を章でも繰り返す。

### 12.5 他文書への依存

PR4（Itôの公式、Itô–Stratonovich変換）、PR5（Girsanov、Feynman–Kac、Dynkinの公式、時間反転）、PR6（FP方程式、固有関数展開、準楕円性）、別ノート「大偏差原理・Freidlin–Wentzell理論」（§7.5、§6.4 の非勾配系）、PH3・PH5（熱力学、平衡統計力学）、MB2・MB3（化学Langevin方程式、地形）、SV2・SV4（マルチンゲール、初到達時刻）、ST1（Cramér–Raoの不等式）。

## 13. 参考文献

実在を確信できるものだけを挙げる。執筆時に「要確認」とした7件は、Crossref の登録情報と照合して書誌を補った。

**教科書・総説**

- R. Zwanzig, *Nonequilibrium Statistical Mechanics*, Oxford University Press, 2001.
- G. A. Pavliotis, *Stochastic Processes and Applications: Diffusion Processes, the Fokker–Planck and Langevin Equations*, Springer, 2014.
- H. Risken, *The Fokker–Planck Equation*, 2nd ed., Springer, 1989.
- C. W. Gardiner, *Stochastic Methods*, 4th ed., Springer, 2009.
- N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, 3rd ed., Elsevier, 2007.
- R. Kubo, M. Toda, N. Hashitsume, *Statistical Physics II: Nonequilibrium Statistical Mechanics*, 2nd ed., Springer, 1991.
- S. R. de Groot, P. Mazur, *Non-Equilibrium Thermodynamics*, Dover, 1984.
- E. Nelson, *Dynamical Theories of Brownian Motion*, Princeton University Press, 1967.
- W. Horsthemke, R. Lefever, *Noise-Induced Transitions*, Springer, 1984.
- K. Sekimoto, *Stochastic Energetics*, Lecture Notes in Physics 799, Springer, 2010.（関本謙『ゆらぎのエネルギー論』岩波書店、2004）
- D.-Q. Jiang, M. Qian, M.-P. Qian, *Mathematical Theory of Nonequilibrium Steady States*, Lecture Notes in Mathematics 1833, Springer, 2004.
- M. I. Freidlin, A. D. Wentzell, *Random Perturbations of Dynamical Systems*, 3rd ed., Springer, 2012.
- P. Hänggi, P. Talkner, M. Borkovec, "Reaction-rate theory: fifty years after Kramers", Rev. Mod. Phys. 62, 251 (1990).
- U. Seifert, "Stochastic thermodynamics, fluctuation theorems and molecular machines", Rep. Prog. Phys. 75, 126001 (2012).
- U. Marini Bettolo Marconi, A. Puglisi, L. Rondoni, A. Vulpiani, "Fluctuation–dissipation: Response theory in statistical physics", Phys. Rep. 461, 111 (2008).
- G. Volpe, J. Wehr, "Effective drifts in dynamical systems with multiplicative noise: a review of recent progress", Rep. Prog. Phys. 79, 053901 (2016).
- N. Berglund, "Kramers' law: validity, derivations and generalisations", Markov Process. Related Fields 19, 459 (2013).

**原論文（熱浴模型、過減衰極限、ノイズの解釈）**

- G. W. Ford, M. Kac, P. Mazur, "Statistical mechanics of assemblies of coupled oscillators", J. Math. Phys. 6, 504 (1965).
- R. Zwanzig, "Nonlinear generalized Langevin equations", J. Stat. Phys. 9, 215 (1973).
- A. O. Caldeira, A. J. Leggett, "Quantum tunnelling in a dissipative system", Ann. Phys. 149, 374 (1983).
- M. Freidlin, "Some remarks on the Smoluchowski–Kramers approximation", J. Stat. Phys. 117, 617 (2004).
- S. Hottovy, A. McDaniel, G. Volpe, J. Wehr, "The Smoluchowski–Kramers limit of stochastic differential equations with arbitrary state-dependent friction", Commun. Math. Phys. 336, 1259 (2015).
- E. Wong, M. Zakai, "On the convergence of ordinary integrals to stochastic integrals", Ann. Math. Statist. 36, 1560 (1965).
- N. G. van Kampen, "Itô versus Stratonovich", J. Stat. Phys. 24, 175 (1981).
- R. Kupferman, G. A. Pavliotis, A. M. Stuart, "Itô versus Stratonovich white-noise limits for systems with inertia and colored multiplicative noise", Phys. Rev. E 70, 036120 (2004).
- D. L. Ermak, J. A. McCammon, "Brownian dynamics with hydrodynamic interactions", J. Chem. Phys. 69, 1352 (1978).
- D. T. Gillespie, "The chemical Langevin equation", J. Chem. Phys. 113, 297 (2000).
- C. R. Doering, K. V. Sargsyan, L. M. Sander, "Extinction times for birth–death processes: exact results, continuum asymptotics, and the failure of the Fokker–Planck approximation", Multiscale Model. Simul. 3, 283 (2005).
- C. Villani, "Hypocoercivity", Mem. Amer. Math. Soc. 202 (2009).
- R. Kupferman, A. M. Stuart, J. R. Terry, P. F. Tupper, "Long-term behaviour of large mechanical systems with random initial data", Stoch. Dyn. 2, 533 (2002).
- N. G. van Kampen, "Relative stability in nonuniform temperature", IBM J. Res. Dev. 32, 107 (1988).
- R. Landauer, "Inadequacy of entropy and entropy derivatives in characterizing the steady state", Phys. Rev. A 12, 636 (1975).
- T. G. Kurtz, "Strong approximation theorems for density dependent Markov chains", Stochastic Process. Appl. 6, 223 (1978).

**原論文（線形応答、Kramers率）**

- R. Kubo, "The fluctuation-dissipation theorem", Rep. Prog. Phys. 29, 255 (1966).
- H. A. Kramers, "Brownian motion in a field of force and the diffusion model of chemical reactions", Physica 7, 284 (1940).
- J. S. Langer, "Statistical theory of the decay of metastable states", Ann. Phys. 54, 258 (1969).
- V. I. Mel'nikov, S. V. Meshkov, "Theory of activated rate processes: exact solution of the Kramers problem", J. Chem. Phys. 85, 1018 (1986).
- E. Pollak, H. Grabert, P. Hänggi, "Theory of activated rate processes for arbitrary frequency dependent friction: solution of the turnover problem", J. Chem. Phys. 91, 4073 (1989).
- A. Bovier, M. Eckhoff, V. Gayrard, M. Klein, "Metastability in reversible diffusion processes I: Sharp asymptotics for capacities and exit times", J. Eur. Math. Soc. 6, 399 (2004).
- G. S. Agarwal, "Fluctuation-dissipation theorems for systems in non-thermal equilibrium and applications", Z. Physik 252, 25 (1972).
- M. V. Day, "On the exponential exit law in the small parameter exit problem", Stochastics 8, 297 (1983).
- F. Bouchet, J. Reygner, "Generalisation of the Eyring–Kramers transition rate formula to irreversible diffusion processes", Ann. Henri Poincaré 17, 3499 (2016).

**原論文（確率熱力学）**

- C. Jarzynski, "Nonequilibrium equality for free energy differences", Phys. Rev. Lett. 78, 2690 (1997).
- G. E. Crooks, "Entropy production fluctuation theorem and the nonequilibrium work relation for free energy differences", Phys. Rev. E 60, 2721 (1999).
- J. L. Lebowitz, H. Spohn, "A Gallavotti–Cohen-type symmetry in the large deviation functional for stochastic dynamics", J. Stat. Phys. 95, 333 (1999).
- G. Hummer, A. Szabo, "Free energy reconstruction from nonequilibrium single-molecule pulling experiments", Proc. Natl. Acad. Sci. USA 98, 3658 (2001).
- T. Hatano, S. Sasa, "Steady-state thermodynamics of Langevin systems", Phys. Rev. Lett. 86, 3463 (2001).
- U. Seifert, "Entropy production along a stochastic trajectory and an integral fluctuation theorem", Phys. Rev. Lett. 95, 040602 (2005).
- T. Speck, U. Seifert, "Integral fluctuation theorem for the housekeeping heat", J. Phys. A 38, L581 (2005).
- R. Chetrite, K. Gawędzki, "Fluctuation relations for diffusion processes", Commun. Math. Phys. 282, 469 (2008).
- A. C. Barato, U. Seifert, "Thermodynamic uncertainty relation for biomolecular processes", Phys. Rev. Lett. 114, 158101 (2015).
- T. R. Gingrich, J. M. Horowitz, N. Perunov, J. L. England, "Dissipation bounds all steady-state current fluctuations", Phys. Rev. Lett. 116, 120601 (2016).
- I. Neri, É. Roldán, F. Jülicher, "Statistics of infima and stopping times of entropy production and applications to active molecular processes", Phys. Rev. X 7, 011019 (2017).
- A. Dechant, S. Sasa, "Current fluctuations and transport efficiency for general Langevin systems", J. Stat. Mech. (2018) 063209.
