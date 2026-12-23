---
tags:
  - 大偏差原理
  - Freidlin–Wentzell理論
  - 準ポテンシャル
  - Kramers公式
  - 確率微分方程式
  - 化学マスター方程式
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-24
---

# 大偏差原理・Freidlin–Wentzell理論・準ポテンシャルと遷移率

> [!note] このノートの状態
> 全節を執筆済み。先行執筆ノートであり、参考書の章そのものではない。どの主張をどう検算したか、何が未検証かは 10節、参考書の章への展開方法は 11節にまとめた。

## 0. このノートの位置づけと小ノイズの規約

### 0.1 位置づけ

細胞運命の「地形（landscape）」という言葉は、比喩としては Waddington 以来広く使われているが、数学的に定義できる量は複数あり、互いに一致しない。このノートは、その中で最も理論的裏づけが強い **準ポテンシャル（quasi-potential）** を、大偏差原理から出発して定義し、遷移率（Kramers / Eyring–Kramers 公式）と結びつけるところまでを、証明の粒度を落とさずに書く。参考書シリーズでは PR5（SDEの確率論）の大偏差の章、PH7（確率物理学）の Kramers 問題の章、MB3（細胞運命・GRN・地形）の理論的基礎に対応する。

前提とする知識は、Itô 積分と Itô の公式、Girsanov（Cameron–Martin）の定理、生成作用素と Fokker–Planck 方程式（PR4・PR6）、Laplace の方法（M3）である。

各主張には次のラベルを付ける。

- 【証明】このノートの中で厳密に示したもの。
- 【形式的導出】物理的・発見的な議論。厳密化に必要な条件を付記する。
- 【引用】文献の定理を述べるだけで証明は書かないもの。

### 0.2 小ノイズの規約（全体で固定）

このノートでは次の **規約A** を既定とし、全式をこれで書く。

$$
dX^\varepsilon_t = b(X^\varepsilon_t)\,dt + \sqrt{\varepsilon}\,\sigma(X^\varepsilon_t)\,dW_t,\qquad a=\sigma\sigma^{\mathsf T}.
$$

物理・化学の文献と、ポテンシャル論的な準安定性の文献（Bovier ら）は **規約B** $dX=b\,dt+\sqrt{2\varepsilon}\,\sigma\,dW$ を使うことが多い。両者は $\varepsilon_A = 2\varepsilon_B$ という置き換えで移り合う。同じ記号 $\varepsilon$ で書かれた公式の対応は次のとおりである。

| 量 | 規約A（$\sqrt{\varepsilon}\,dW$、本ノート） | 規約B（$\sqrt{2\varepsilon}\,dW$） |
|---|---|---|
| 生成作用素 | $b\cdot\nabla+\tfrac{\varepsilon}{2}\sum a_{ij}\partial_i\partial_j$ | $b\cdot\nabla+\varepsilon\sum a_{ij}\partial_i\partial_j$ |
| レート関数（$P\asymp e^{-I/\varepsilon}$） | $\tfrac12\int\lVert\dot\varphi-b\rVert^2_{a^{-1}}dt$ | $\tfrac14\int\lVert\dot\varphi-b\rVert^2_{a^{-1}}dt$ |
| Hamiltonian | $b\cdot p+\tfrac12 p^{\mathsf T}ap$ | $b\cdot p+p^{\mathsf T}ap$ |
| 勾配系（$b=-\nabla U$, $a=I$）の準ポテンシャル | $2\,(U(x)-U(x_0))$ | $U(x)-U(x_0)$ |
| 勾配系の定常密度 | $\propto e^{-2U/\varepsilon}$ | $\propto e^{-U/\varepsilon}$ |
| Kramers 公式の指数 | $2\,\Delta U/\varepsilon$ | $\Delta U/\varepsilon$ |
| 分解 | $b=-\tfrac12 a\nabla V+\ell$ | $b=-a\nabla V+\ell$ |

ここで $\lVert v\rVert^2_{a^{-1}} = v^{\mathsf T}a^{-1}v$ である。指数の外の前因子（Kramers 公式の $2\pi/\sqrt{\cdots}$ など）は $\varepsilon$ を含まないので、規約によらない。

物理の過減衰 Langevin 方程式 $\gamma\,dX=-\nabla U\,dt+\sqrt{2\gamma k_BT}\,dW$ は $dX=-\nabla(U/\gamma)\,dt+\sqrt{2D}\,dW$（$D=k_BT/\gamma$）と書けるので、規約Bで $\varepsilon_B=D$、規約Aで $\varepsilon_A=2D$ に当たる。どちらで計算しても指数は $\Delta U/(k_BT)$ になる（規約A: $2(\Delta U/\gamma)/(2D)$）。化学マスター方程式では $\varepsilon=1/N$（$N$ は系のサイズ、分子数のスケール）である（8節）。

> [!warning] 誤りやすい点
> 文献を読むときは、最初に「ノイズ項が $\sqrt{\varepsilon}$ か $\sqrt{2\varepsilon}$ か」「レート関数の係数が $\tfrac12$ か $\tfrac14$ か」を確認する。準ポテンシャルが $U$ の2倍か等倍かは規約の違いにすぎず、物理的内容は同じである。

## 1. 大偏差原理の一般論

### 1.1 定義

$\mathcal X$ を Polish 空間（完備可分距離空間）、$(\mu_\varepsilon)_{\varepsilon>0}$ を $\mathcal X$ 上の確率測度の族とする。

**定義 1.1（レート関数）** $I:\mathcal X\to[0,\infty]$ が下半連続（任意の $c\ge 0$ で準位集合 $\{I\le c\}$ が閉）のとき **レート関数** という。準位集合がすべてコンパクトのとき **良いレート関数（good rate function）** という。

**定義 1.2（大偏差原理, LDP）** $(\mu_\varepsilon)$ が速度 $1/\varepsilon$、レート関数 $I$ の大偏差原理をみたすとは、次の2つが成り立つことをいう。

$$
\begin{align*}
\limsup_{\varepsilon\to0}\ \varepsilon\log\mu_\varepsilon(F) &\le -\inf_{x\in F}I(x) \quad (F \text{ は閉集合}),\\
\liminf_{\varepsilon\to0}\ \varepsilon\log\mu_\varepsilon(G) &\ge -\inf_{x\in G}I(x) \quad (G \text{ は開集合}).
\end{align*}
$$

上界が閉集合、下界が開集合に対する不等式であることは本質的で、等式 $\lim\varepsilon\log\mu_\varepsilon(A)=-\inf_AI$ は一般の $A$ では成り立たない（例: $\mu_\varepsilon$ が連続分布で $A$ が1点なら左辺は $-\infty$）。$\inf_{A^\circ}I=\inf_{\bar A}I$ をみたす集合（$I$ 連続集合）に対しては極限が存在して等式になる。記号 $\mu_\varepsilon(A)\asymp e^{-\inf_AI/\varepsilon}$ はこの意味の略記であり、指数の外の前因子（$\varepsilon$ のべきなど）については何も主張しない。

良いレート関数の利点は、空でない閉集合上で $\inf$ が達成されること（稀事象の「最も起こりやすい起こり方」が存在する）と、縮約原理が使えることである。Polish 空間上ではレート関数は一意である【引用】。

### 1.2 Cramér の定理

**定理 1.3（Cramér）【引用】** $X_1,X_2,\dots$ を $\mathbb R^d$ 値の独立同分布な確率変数とし、キュムラント母関数 $\Lambda(\theta)=\log E[e^{\theta\cdot X_1}]$ がすべての $\theta\in\mathbb R^d$ で有限とする。このとき標本平均 $S_n/n$ の法則は速度 $n$ で、良いレート関数

$$
\Lambda^*(x)=\sup_{\theta\in\mathbb R^d}\{\theta\cdot x-\Lambda(\theta)\}
$$

（$\Lambda$ の Legendre 変換）の LDP をみたす。$d=1$ では $\Lambda$ の有限性の仮定なしに LDP が成り立つ（そのとき $\Lambda^*$ は良いとは限らない）。

**証明の要点（$d=1$）** 以後の議論の原型なので2つの鍵だけ書く。

- 上界（指数 Chebyshev 不等式）: $x\ge E[X_1]$ と $\theta\ge0$ に対し $P(S_n/n\ge x)\le e^{-n\theta x}E[e^{\theta S_n}]=e^{-n(\theta x-\Lambda(\theta))}$。$\theta\ge0$ で最適化すると $P(S_n/n\ge x)\le e^{-n\Lambda^*(x)}$ を得る（Jensen の不等式 $\Lambda(\theta)\ge\theta E[X_1]$ により、$\theta<0$ は上限に寄与しない）。これは $n$ が有限でも成り立つ不等式である。
- 下界（指数的な測度変換）: 傾けた分布 $dP_\theta/dP=e^{\theta X-\Lambda(\theta)}$ を、$\Lambda'(\theta)=x$ となる $\theta$ で作ると、$P_\theta$ のもとでは平均が $x$ になる。$P(\lvert S_n/n-x\rvert<\delta)=E_\theta[e^{-\theta S_n+n\Lambda(\theta)};\lvert S_n/n-x\rvert<\delta]\ge e^{-n(\theta x-\Lambda(\theta))-n\lvert\theta\rvert\delta}\,P_\theta(\lvert S_n/n-x\rvert<\delta)$ で、最後の確率は大数の法則により1に収束する。

下界の証明は「稀事象は、それが典型的になるように傾けた測度のもとでの典型的な挙動として起こる」ことを示している。この考え方は、Schilder の定理（Cameron–Martin の平行移動）、Freidlin–Wentzell 理論（最適制御）、重点サンプリング（7節）で繰り返し現れる。

**例** 標準正規分布: $\Lambda=\theta^2/2$, $\Lambda^*(x)=x^2/2$。Poisson 分布（平均 $\lambda$）: $\Lambda(\theta)=\lambda(e^\theta-1)$, $\Lambda^*(x)=x\log(x/\lambda)-x+\lambda$。後者の $e^\theta-1$ は、8節でジャンプ過程の Hamiltonian $\sum_ra_r(e^{p\cdot\nu_r}-1)$ として再登場する。Gauss 型（2次）と Poisson 型（指数）の違いが、拡散近似が稀事象で破綻する理由である。

### 1.3 縮約原理

**定理 1.4（縮約原理）【証明】** $\mathcal X,\mathcal Y$ を Polish 空間、$f:\mathcal X\to\mathcal Y$ を連続写像とする。$(\mu_\varepsilon)$ が良いレート関数 $I$ の LDP をみたせば、像測度 $\mu_\varepsilon\circ f^{-1}$ は良いレート関数

$$
I'(y)=\inf\{I(x): f(x)=y\}\qquad(\inf\emptyset=\infty)
$$

の LDP をみたす。

**証明** (i) $I'$ が良いレート関数であること。$I'(y)\le c$ なら、閉集合 $f^{-1}(\{y\})$ 上で良いレート関数 $I$ の下限は達成されるので、$f(x)=y$, $I(x)\le c$ となる $x$ がある。逆は明らかなので $\{I'\le c\}=f(\{I\le c\})$ であり、コンパクト集合の連続像としてコンパクトである。(ii) $F\subset\mathcal Y$ が閉なら $f^{-1}(F)$ も閉で、$\inf_{f^{-1}(F)}I=\inf_{y\in F}\inf_{f(x)=y}I(x)=\inf_FI'$。よって $\mathcal X$ での上界から $\mathcal Y$ での上界が出る。開集合についても同様である。∎

連続性の仮定は外せない。3節で見るように、状態依存ノイズの SDE の解写像（Itô 写像）は一様ノルムについて連続でないので、縮約原理を直接には使えない。

### 1.4 Varadhan の補題

**定理 1.5（Varadhan）【引用】** $(\mu_\varepsilon)$ が良いレート関数 $I$ の LDP をみたし、$F:\mathcal X\to\mathbb R$ が連続で、ある $\gamma>1$ に対して $\limsup_{\varepsilon\to0}\varepsilon\log\int e^{\gamma F/\varepsilon}d\mu_\varepsilon<\infty$ をみたすとする（$F$ が上に有界なら自動的にみたされる）。このとき

$$
\lim_{\varepsilon\to0}\varepsilon\log\int_{\mathcal X}e^{F(x)/\varepsilon}\,d\mu_\varepsilon(x)=\sup_{x\in\mathcal X}\{F(x)-I(x)\}.
$$

これは Laplace の方法の無限次元版である。Cramér の定理の $\Lambda^*$ と $\Lambda$ の Legendre 双対性、および Freidlin–Wentzell 理論の Lagrangian と Hamiltonian の関係（3.3節）は、この補題の特別な場合として理解できる。

## 2. Schilder の定理

$W$ を $d$ 次元標準 Brown 運動、$C_0=\{g\in C([0,T];\mathbb R^d):g(0)=0\}$ に一様ノルム $\lVert g\rVert=\sup_{t\le T}\lvert g(t)\rvert$ を入れる。Cameron–Martin 空間を

$$
H^1_0=\Bigl\{g\in C_0: g \text{ は絶対連続で } \int_0^T\lvert\dot g(t)\rvert^2dt<\infty\Bigr\}
$$

とする。

**定理 2.1（Schilder）【引用・証明の要点】** $\sqrt{\varepsilon}\,W$ の法則は、$C_0$ 上で速度 $1/\varepsilon$、良いレート関数

$$
I_W(g)=\begin{cases}\dfrac12\displaystyle\int_0^T\lvert\dot g(t)\rvert^2dt & (g\in H^1_0)\\ \infty & (\text{それ以外})\end{cases}
$$

の LDP をみたす。

**発見的理解【形式的導出】** 分割 $0=t_0<\dots<t_n=T$ での有限次元分布の密度は $\exp\bigl(-\frac1{2\varepsilon}\sum_k\lvert x_k-x_{k-1}\rvert^2/(t_k-t_{k-1})\bigr)$ に比例する。分割を細かくすると $\sum_k\lvert\Delta g\rvert^2/\Delta t$ は $g\in H^1_0$ のとき $\int\lvert\dot g\rvert^2dt$ に増大しながら収束し、$g\notin H^1_0$ のとき $\infty$ に発散する。

**下界【証明】** $g\in H^1_0$、$\delta>0$ とし、$h=g/\sqrt\varepsilon$, $A=\{w:\lVert w\rVert<\delta/\sqrt\varepsilon\}$ とおく。Cameron–Martin の定理より、$W-h$ の法則は Wiener 測度に関して密度 $\exp(-\int_0^T\dot h\cdot dW-\frac12\int_0^T\lvert\dot h\rvert^2dt)$ をもつので、

$$
P(\lVert\sqrt\varepsilon W-g\rVert<\delta)=P(W-h\in A)=e^{-I_W(g)/\varepsilon}\,E\Bigl[\exp\Bigl(-\tfrac1{\sqrt\varepsilon}\int_0^T\dot g\cdot dW\Bigr);\,W\in A\Bigr].
$$

$A$ は $w\mapsto-w$ で不変で、$W$ と $-W$ は同分布だから、$Z=\frac1{\sqrt\varepsilon}\int\dot g\cdot dW$ として $E[e^{-Z};A]=E[e^{Z};A]$。ゆえに $E[e^{-Z};A]=E[\cosh Z;A]\ge P(W\in A)$ であり、$P(W\in A)\to1$（$\varepsilon\to0$）。したがって $\liminf\varepsilon\log P(\lVert\sqrt\varepsilon W-g\rVert<\delta)\ge-I_W(g)$。開集合 $G$ と $g\in G\cap H^1_0$ に対し $g$ の $\delta$ 近傍が $G$ に入るように $\delta$ をとり、$g$ について上限をとれば下界を得る。∎

**上界【証明の要点】** $W^n$ を $W$ の幅 $T/n$ の折れ線補間とする。閉集合 $F$ とその閉 $\delta$ 近傍 $F^\delta$ に対して

$$
P(\sqrt\varepsilon W\in F)\le P(\sqrt\varepsilon W^n\in F^\delta)+P(\sqrt\varepsilon\lVert W-W^n\rVert\ge\delta).
$$

第1項: $I_W(\sqrt\varepsilon W^n)=\frac\varepsilon2\sum_k\lvert\Delta_kW\rvert^2/(T/n)$ は $\frac\varepsilon2\chi^2_{nd}$ と同分布なので、$\ell_\delta=\inf_{F^\delta}I_W$ として $P(\sqrt\varepsilon W^n\in F^\delta)\le P(\chi^2_{nd}\ge2\ell_\delta/\varepsilon)$、これは $\varepsilon\log$ をとると $-\ell_\delta$ に収束する。第2項: 鏡像原理から $P(\cdot)\le C_d\,n\exp(-c_d\,n\delta^2/(T\varepsilon))$（$C_d,c_d$ は次元だけによる定数）で、$n\to\infty$ とすれば指数はいくらでも大きくできる。最後に、良いレート関数と閉集合に対して $\lim_{\delta\downarrow0}\inf_{F^\delta}I_W=\inf_FI_W$ が成り立つことを使う。$I_W$ が良いことは、$I_W(g)\le c$ なら $\lvert g(t)-g(s)\rvert\le\sqrt{2c\lvert t-s\rvert}$（Cauchy–Schwarz）なので Arzelà–Ascoli の定理が使えることと、$H^1$ ノルムの弱下半連続性から従う。完全な証明は Dembo–Zeitouni 5.2節を見よ。

> [!warning] 誤りやすい点
> - Brown 運動の道は確率1で $H^1_0$ に属さない（$I_W=\infty$）。それでも $g\in H^1_0$ の近傍に入る確率は正である。レート関数は「道の確率密度」ではなく、近傍（管）の確率の指数的減衰率である。
> - $\varepsilon$ を固定して管の半径 $\delta\to0$ とするときの確率の比を与えるのは Onsager–Machlup 汎関数で、ドリフトがあると $\frac12\int\nabla\cdot b\,dt$ の項が加わる。Freidlin–Wentzell のレート関数は $\varepsilon\to0$ の極限の量で、この項は現れない（$\varepsilon$ について高次）。両者を混同しない。

## 3. Freidlin–Wentzell 理論

### 3.1 加法的ノイズ：縮約原理による証明

**定理 3.1（加法的ノイズの Freidlin–Wentzell）【証明】** $b:\mathbb R^d\to\mathbb R^d$ が大域的 Lipschitz 連続（定数 $K$）、$\sigma$ が正則な定数行列、$a=\sigma\sigma^{\mathsf T}$ とする。$dX^\varepsilon=b(X^\varepsilon)dt+\sqrt\varepsilon\,\sigma\,dW$, $X^\varepsilon_0=x_0$ の解の法則は、$C([0,T];\mathbb R^d)$ 上で速度 $1/\varepsilon$、良いレート関数

$$
I_{x_0,T}(\varphi)=\begin{cases}\dfrac12\displaystyle\int_0^T(\dot\varphi-b(\varphi))^{\mathsf T}a^{-1}(\dot\varphi-b(\varphi))\,dt & (\varphi \text{ は絶対連続},\ \varphi(0)=x_0,\ \dot\varphi\in L^2)\\\infty & (\text{それ以外})\end{cases}
$$

の LDP をみたす。

**証明** (1) 写像 $\mathcal F:C_0\to C([0,T];\mathbb R^d)$ を、$g$ に対して積分方程式 $\varphi(t)=x_0+\int_0^tb(\varphi(s))ds+\sigma g(t)$ の解 $\varphi$ を対応させるものとする。$\psi=\varphi-\sigma g$ とおくと $\dot\psi=b(\psi+\sigma g(t))$ という、$\psi$ について Lipschitz、$t$ について連続な常微分方程式になるので、解は一意に存在する。

(2) $\mathcal F$ は連続である。$\varphi_i=\mathcal F(g_i)$ とすると $\lvert\varphi_1(t)-\varphi_2(t)\rvert\le K\int_0^t\lvert\varphi_1-\varphi_2\rvert ds+\lvert\sigma\rvert\lVert g_1-g_2\rVert$ なので、Gronwall の不等式より $\lVert\varphi_1-\varphi_2\rVert\le\lvert\sigma\rvert e^{KT}\lVert g_1-g_2\rVert$。

(3) ノイズが加法的なので、SDE は道ごとに上の積分方程式そのものであり、$X^\varepsilon=\mathcal F(\sqrt\varepsilon W)$ が確率1で成り立つ。

(4) Schilder の定理と縮約原理より、$X^\varepsilon$ は良いレート関数 $I(\varphi)=\inf\{I_W(g):\mathcal F(g)=\varphi\}$ の LDP をみたす。$\mathcal F$ は単射で、$\mathcal F(g)=\varphi$ となる $g$ は $g(t)=\sigma^{-1}(\varphi(t)-x_0-\int_0^tb(\varphi)ds)$ のみ（$\varphi(0)\ne x_0$ なら存在しない）。$b(\varphi(\cdot))$ は連続だから、$g\in H^1_0$ と「$\varphi$ が絶対連続で $\dot\varphi\in L^2$」は同値で、$\dot g=\sigma^{-1}(\dot\varphi-b(\varphi))$。代入して $I(\varphi)=\frac12\int\lvert\sigma^{-1}(\dot\varphi-b(\varphi))\rvert^2dt$ を得る。∎

レート関数の意味は明快である。$\dot\varphi-b(\varphi)$ は、道 $\varphi$ を実現するためにノイズが供給すべき「力」であり、$I$ はその二乗ノルム（Gauss ノイズのコスト）である。決定論的な解 $\dot\varphi=b(\varphi)$ に対してのみ $I=0$ となる（$\varepsilon\to0$ での大数の法則）。

**注意（大域 Lipschitz の仮定）** $b(x)=x-x^3$ のような例は大域 Lipschitz でない。有界領域からの脱出問題では、領域の外で $b$ を修正しても脱出時刻までの過程の法則は変わらないので、仮定を置いて一般性を失わない。全空間での主張には、爆発しないことを保証する条件（Lyapunov 条件）のもとでの拡張が必要である【引用・精密な条件は要確認】。

### 3.2 状態依存ノイズ

**定理 3.2（Freidlin–Wentzell）【引用】** $b,\sigma$ が有界かつ一様 Lipschitz 連続なら、$dX^\varepsilon=b(X^\varepsilon)dt+\sqrt\varepsilon\,\sigma(X^\varepsilon)dW$, $X_0^\varepsilon=x_0$ の解の法則は、良いレート関数

$$
I_{x_0,T}(\varphi)=\inf\Bigl\{\tfrac12\int_0^T\lvert\dot g\rvert^2dt:\ g\in H^1_0,\ \varphi(t)=x_0+\int_0^tb(\varphi)ds+\int_0^t\sigma(\varphi)\dot g\,ds\Bigr\}
$$

の LDP をみたす。$a=\sigma\sigma^{\mathsf T}$ が一様正定値なら、これは $\frac12\int_0^T(\dot\varphi-b(\varphi))^{\mathsf T}a(\varphi)^{-1}(\dot\varphi-b(\varphi))dt$ に等しい（Dembo–Zeitouni 定理 5.6.7。定理番号は第2版、要確認）。

定理 3.1 の証明がそのままでは通らない理由は、確率積分 $\int\sigma(X)dW$ が $W$ の道の連続汎関数でないことにある。標準的な証明は、Euler 型の近似（区間ごとに $\sigma$ を凍結すると連続写像になる）と、その近似が指数的に良い近似であること（exponentially good approximation）を示す方法による。ほかに、ラフパス理論で Itô–Lyons 写像の連続性を使う方法、弱収束法（Dupuis–Ellis, Budhiraja–Dupuis の変分表現）がある。

**レート関数に効かない変更** 次の変更はレート関数を変えない（前因子は変える）。

- Itô 型を Stratonovich 型に読み替える。$\sqrt\varepsilon\,\sigma\circ dW$ の Itô 補正ドリフトは $O(\varepsilon)$ である。
- ドリフトに $O(\varepsilon)$ の項を加える。一般に $b_\varepsilon\to b$ が一様収束すればレート関数は $b$ で決まる。

したがって準ポテンシャルは Itô/Stratonovich の解釈によらないが、有限の $\varepsilon$ での定常密度（の前因子）と最頻値の位置は解釈に依存する（9.4節）。

**退化したノイズ** $a$ が正則でないとき（低減衰 Langevin 方程式など）、レート関数はノイズが直接入らない成分の拘束をみたす道でのみ有限になる。例: $dX=V\,dt$, $m\,dV=(-\gamma V-\nabla U(X))dt+\sqrt\varepsilon\,s\,dW$ では、$\dot x=v$ をみたす道に対して $I=\frac1{2s^2}\int\lvert m\ddot x+\gamma\dot x+\nabla U(x)\rvert^2dt$。

### 3.3 Lagrangian と Hamiltonian

$L(x,v)=\frac12(v-b(x))^{\mathsf T}a(x)^{-1}(v-b(x))$ とおくと $I(\varphi)=\int_0^TL(\varphi,\dot\varphi)dt$ で、これは古典力学の作用の形をしている。Legendre 変換は

$$
H(x,p)=\sup_v\{p\cdot v-L(x,v)\}=b(x)\cdot p+\tfrac12p^{\mathsf T}a(x)p
$$

（上限は $v=b+ap$ で達成される。SymPy で確認した）。$H$ は生成作用素 $L_\varepsilon=b\cdot\nabla+\frac\varepsilon2\sum a_{ij}\partial_i\partial_j$ から

$$
H(x,p)=\lim_{\varepsilon\to0}\varepsilon\,e^{-p\cdot x/\varepsilon}\,L_\varepsilon\,e^{p\cdot x/\varepsilon}
$$

として直接得られる【証明：拡散では極限をとる前から等式】。この式は、ジャンプ過程など一般の Markov 過程で Hamiltonian を求める処方でもある（8節、Feng–Kurtz の枠組み）。

最小化する道（instanton、最適経路）は Hamilton の正準方程式 $\dot x=\partial_pH=b+ap$, $\dot p=-\partial_xH$ をみたし、$H$ は道に沿って保存される。$p\equiv0$ は不変で、そこでの運動が決定論的な流れ $\dot x=b(x)$ である。時間を自由にとった最小化（準ポテンシャル）では $H=0$ の解だけが効く。$p=a^{-1}(\dot\varphi-b)$ は最適なノイズの実現値に当たる。

## 4. 準ポテンシャルと脱出問題

### 4.1 定義と基本性質

以下、$b$ は局所 Lipschitz、$a$ は連続で局所的に一様正定値とする。

**定義 4.1（準ポテンシャル）**

$$
V(x,y)=\inf\{I_{x,T}(\varphi):\ \varphi(0)=x,\ \varphi(T)=y,\ T>0\}.
$$

時間 $T$ についても下限をとる点が重要である。$V(x,y)$ は「$x$ から $y$ へノイズの力で移るための最小コスト」である。

**命題 4.2【証明】**
1. $V\ge0$、$V(x,x)=0$。（$x$ に時間 $T$ だけ留まる道のコストは $\frac T2\lVert b(x)\rVert^2_{a^{-1}}\to0$（$T\to0$）。）
2. 三角不等式 $V(x,z)\le V(x,y)+V(y,z)$。（時間一様なので道を連結できる。）
3. $y$ が $x$ を出る決定論的軌道 $\dot\varphi=b(\varphi)$ の上にあれば $V(x,y)=0$。
4. 一般に $V(x,y)\ne V(y,x)$。
5. 局所 Lipschitz 連続性: 線分 $[x,y]$ の近傍で $\lvert b\rvert\le M$、$a\ge\lambda I$ なら $V(x,y)\le\frac{(1+M)^2}{2\lambda}\lvert x-y\rvert$。（単位速度の線分のコストを評価する。）三角不等式と合わせて $\lvert V(x_0,x)-V(x_0,y)\rvert\le C\lvert x-y\rvert$。

性質3より、$V(x_0,\cdot)$ は安定平衡点 $x_0$ を基準にした「登りにくさ」を測り、決定論的に流れ下る方向にはコストがかからない。$x_0$ が平衡点のとき、そこを離れるには無限の時間がかかるので、下限は一般に有限時間では達成されない。

### 4.2 脱出問題

**定理 4.3（Freidlin–Wentzell の脱出定理）【引用】** $D\subset\mathbb R^d$ を滑らかな境界をもつ有界領域、$b,\sigma$ を Lipschitz 連続、$a$ を一様正定値とする。$x^*\in D$ が $\dot x=b(x)$ の漸近安定な平衡点で、$\bar D$ から出発する決定論的軌道はすべて $t>0$ で $D$ に留まり $x^*$ に収束するとする（とくに境界で $b$ は内向き）。$\tau^\varepsilon=\inf\{t:X^\varepsilon_t\notin D\}$、$\bar V=\min_{y\in\partial D}V(x^*,y)$ とおく。このとき任意の $x\in D$ に対して次が成り立つ。

1. $\lim_{\varepsilon\to0}\varepsilon\log E_x[\tau^\varepsilon]=\bar V$。さらに任意の $\delta>0$ で $P_x\bigl(e^{(\bar V-\delta)/\varepsilon}<\tau^\varepsilon<e^{(\bar V+\delta)/\varepsilon}\bigr)\to1$。
2. 閉集合 $N\subset\partial D$ が $\inf_NV(x^*,\cdot)>\bar V$ をみたせば $P_x(X^\varepsilon_{\tau^\varepsilon}\in N)\to0$。とくに最小点 $y^*$ が一意なら、脱出位置は $y^*$ に確率収束する。
3. $\tau^\varepsilon/E_x[\tau^\varepsilon]$ は平均1の指数分布に分布収束する（Day 1983）。

（Freidlin–Wentzell 第4章、Dembo–Zeitouni 5.7節。）

**証明の考え方** 過程はほとんどの時間を $x^*$ の近傍で過ごし、長さ $O(1)$ の時間ごとに脱出を「試行」する。1回の試行の成功確率は LDP により $\asymp e^{-\bar V/\varepsilon}$ で、失敗すると $x^*$ の近傍に戻り、Markov 性により試行はほぼ独立である。成功までの試行回数は幾何分布に従い、平均は $e^{\bar V/\varepsilon}$、極限で指数分布になる。

主張3は応用上重要である。準安定状態からの遷移は、小ノイズ極限で **無記憶（ハザード一定）** になり、準安定状態の間の運動は遷移率 $k_{ij}\asymp e^{-V_{ij}/\varepsilon}$ の有限状態 Markov 連鎖に粗視化できる。細胞状態遷移を連続時間 Markov 連鎖や一定ハザードの生存時間モデルで記述することの理論的根拠はここにある。逆に、ハザードが時間に依存して見えるなら、小ノイズ・時間スケール分離の描像が成り立っていないか、状態の定義が粗すぎることを疑う。

**注意（特性境界）** 双安定系で $D$ を吸引域そのものにとると、境界（セパラトリクス）上で $b$ は境界に接し、定理の仮定をみたさない。指数 $\bar V$ についての結論は適切な修正のもとで保たれるが、前因子は変わる（鞍点に達した軌道の半分が戻るので因子2。6.2節で1次元の場合に確かめる）。

### 4.3 勾配系の準ポテンシャル：完全な証明

**定理 4.4【証明】** $U\in C^2(\mathbb R^d)$、$b=-\nabla U$、$a=I$（規約A）とする。

1. 任意の $T>0$ と、$x$ から $y$ への任意の絶対連続な道 $\varphi$ に対し

$$
I_{x,T}(\varphi)=\frac12\int_0^T\lvert\dot\varphi-\nabla U(\varphi)\rvert^2dt+2\,(U(y)-U(x))\ \ge\ 2\,(U(y)-U(x)).
$$

2. $x_0$ が $\dot x=-\nabla U(x)$ の漸近安定な平衡点、$B(x_0)$ がその吸引域なら、任意の $x\in\overline{B(x_0)}$ に対し

$$
V(x_0,x)=2\,(U(x)-U(x_0)).
$$

**証明** (1) 平方完成。$\lvert\dot\varphi+\nabla U\rvert^2=\lvert\dot\varphi-\nabla U\rvert^2+4\,\dot\varphi\cdot\nabla U$ であり、連鎖律より $\int_0^T\dot\varphi\cdot\nabla U(\varphi)\,dt=U(\varphi(T))-U(\varphi(0))$。両辺に $\frac12$ を掛けて積分すればよい。

(2) 下界 $V(x_0,x)\ge2(U(x)-U(x_0))$ は (1) から従う（吸引域を出る道も含めて成り立つ）。上界を示す。$x\in B(x_0)$ とし、$\psi$ を $\dot\psi=-\nabla U(\psi)$, $\psi(0)=x$ の解とする。仮定より $\psi(t)\to x_0$（$t\to\infty$）。$T$ を大きくとり $\delta_T=\lvert\psi(T)-x_0\rvert\le1$ とする。次の2つの道をつなぐ。

- 第1区間: $x_0$ から $\psi(T)$ への単位速度の線分（所要時間 $\delta_T$）。$M=\max_{\lvert y-x_0\rvert\le1}\lvert\nabla U(y)\rvert$ とすると、コストは $\frac12\delta_T(1+M)^2$ 以下。
- 第2区間: 時間反転 $\varphi(s)=\psi(T-s)$（$0\le s\le T$）。これは $\dot\varphi=+\nabla U(\varphi)$ をみたすので、(1) の等式の第1項が0になり、コストはちょうど $2(U(x)-U(\psi(T)))$。

ゆえに $V(x_0,x)\le\frac12\delta_T(1+M)^2+2(U(x)-U(\psi(T)))$。$T\to\infty$ とすると $\delta_T\to0$、$U(\psi(T))\to U(x_0)$ なので $V(x_0,x)\le2(U(x)-U(x_0))$。境界 $\partial B(x_0)$ 上では、両辺の連続性（命題 4.2 の5）から等式が延長される。∎

**この定理から読み取るべきこと**

- **最適な脱出経路は、緩和経路（勾配流）の時間反転である。** これは勾配系の可逆性（詳細釣り合い）の現れで、非勾配系では成り立たない（5.4節）。
- **Arrhenius 則。** $D\subset B(x_0)$ からの平均脱出時間は $E\tau\asymp\exp\bigl(2\min_{\partial D}(U-U(x_0))/\varepsilon\bigr)$、脱出位置は $\partial D$ 上の $U$ の最小点である。吸引域全体では、境界上の最も低い鞍点 $z$ を通り、指数は $2(U(z)-U(x_0))/\varepsilon$（規約Bでは $(U(z)-U(x_0))/\varepsilon$）。
- **吸引域の外では $V(x_0,x)\ne2(U(x)-U(x_0))$。** 下りはコスト0だからである。例: $U=x^4/4-x^2/2$、$x_0=-1$ のとき

$$
V(-1,x)=\begin{cases}2\,(U(x)+\tfrac14) & (x\le0)\\ \tfrac12 & (0\le x\le1)\\ \tfrac12+2\,(U(x)+\tfrac14) & (x\ge1)\end{cases}
$$

  一般には、(1) の評価を精密化した $\frac12\lvert v+g\rvert^2\ge2\,(v\cdot g)^+$（$g=\nabla U$）から、$V(x_0,x)$ は「道に沿った $U$ の登りの総量」の下限の2倍以上であり、勾配流の軌道をつなぐ構成で等号が達成される【下界は証明、上界は構成の概略】。
- **1次元で $a(x)$ が状態依存の場合。** 吸引域内で $V(x_0,x)=-2\int_{x_0}^x\frac{b(y)}{a(y)}dy$（定理 5.3 で $\ell=0$ の場合。SymPy で Hamilton–Jacobi 方程式と定常密度を確認した）。1次元ではどの系も「計量 $a$ に関する勾配系」である。

## 5. 非勾配系：Hamilton–Jacobi 方程式と分解

遺伝子制御ネットワークのドリフトは一般に勾配系でない（相互作用行列が非対称）。このとき $V$ は $b$ から直接読み取れず、次の偏微分方程式で特徴づけられる。

### 5.1 Hamilton–Jacobi 方程式

$x_0$ を固定して $V(x)=V(x_0,x)$ と書く。

**命題 5.1【形式的導出】** $V$ が $x$ で微分可能なら

$$
H(x,\nabla V(x))=b(x)\cdot\nabla V(x)+\tfrac12\nabla V(x)^{\mathsf T}a(x)\nabla V(x)=0.
$$

**導出** 動的計画法の原理より、微小時間 $dt$ の最後の一歩を速度 $v$ で進むとして $V(x)=\inf_v\{V(x-v\,dt)+L(x,v)\,dt\}+o(dt)$。展開すると $0=\inf_v\{-v\cdot\nabla V+L(x,v)\}=-H(x,\nabla V)$。

厳密には、$V$ は局所 Lipschitz 連続（命題 4.2）なのでほとんど至るところ微分可能で、微分可能な点でこの方程式をみたし、全体としては粘性解である【引用】。ただし Hamilton–Jacobi 方程式の解は一意でない。$V\equiv0$ は常に解である（$\ell=b$ に対応）。準ポテンシャルは、$V(x_0)=0$ かつ $x_0$ の近くで $V>0$ という条件で選ばれる解である（定理 5.3）。

### 5.2 直交分解と Lyapunov 性

**定理 5.2【証明】** 開集合上の $C^1$ 級関数 $V$ について、次は同値である。

- (a) $H(x,\nabla V)=0$。
- (b) $\ell:=b+\frac12a\nabla V$ とおくと $\ell\cdot\nabla V=0$。すなわち $b=-\frac12a\nabla V+\ell$、$\ell\perp\nabla V$。

このとき決定論的な軌道 $\dot x=b(x)$ に沿って

$$
\frac d{dt}V(x(t))=-\frac12\nabla V^{\mathsf T}a\nabla V\le0
$$

であり、$a$ が正定値なら等号は $\nabla V=0$ の点に限る。

**証明** $\ell\cdot\nabla V=b\cdot\nabla V+\frac12\nabla V^{\mathsf T}a\nabla V=H(x,\nabla V)$ なので (a) と (b) は同値。また $\frac d{dt}V(x(t))=\nabla V\cdot b=-\frac12\nabla V^{\mathsf T}a\nabla V+\nabla V\cdot\ell$ で、最後の項は0。∎

したがって準ポテンシャルは決定論的力学系の **Lyapunov 関数** であり、「決定論的な運動は地形を下る」という直観は正しい。ただし下り方は最急降下ではない。$-\frac12a\nabla V$ が等高面を横切って下る成分、$\ell$ が等高面に沿って回る成分である。

### 5.3 分解から準ポテンシャルを決める十分条件

**定理 5.3（Freidlin–Wentzell 第4章の定理の一般の $a$ への拡張）【証明】** $D$ を有界領域、$x_0\in D$、$b$ を連続、$a$ を連続で $\bar D$ 上一様正定値とする。$\bar D$ の近傍で $C^1$ 級の関数 $\Phi$ が

1. $\Phi(x_0)=0$、$x\in\bar D\setminus\{x_0\}$ で $\Phi(x)>0$ かつ $\nabla\Phi(x)\ne0$、
2. $\bar D$ 上で $b=-\frac12a\nabla\Phi+\ell$、$\ell\cdot\nabla\Phi=0$

をみたすとし、$c^*=\min_{\partial D}\Phi$ とおく。このとき $\{x\in D:\Phi(x)<c^*\}$ の閉包上で $V(x_0,x)=\Phi(x)$。

**証明** *下界.* $g=\nabla\Phi$、$u=\dot\varphi-\ell$ とおくと $\dot\varphi-b=u+\frac12ag$ で、

$$
\lVert u+\tfrac12ag\rVert^2_{a^{-1}}=\lVert u-\tfrac12ag\rVert^2_{a^{-1}}+2\,u\cdot g,\qquad u\cdot g=\dot\varphi\cdot g-\ell\cdot g=\dot\varphi\cdot\nabla\Phi.
$$

よって $\bar D$ 内に留まる道について

$$
I(\varphi)=\frac12\int_0^T\bigl\lVert\dot\varphi-\tilde b(\varphi)\bigr\rVert^2_{a^{-1}}dt+\Phi(\varphi(T))-\Phi(\varphi(0)),\qquad\tilde b:=\tfrac12a\nabla\Phi+\ell=b+a\nabla\Phi,
$$

となり $I(\varphi)\ge\Phi(x)$。$\bar D$ を出る道は、最初に $\partial D$ に達する時刻までの部分にこの評価を使うと、コストが $c^*\ge\Phi(x)$ 以上である。

*上界.* $0<\Phi(x)<c^*$ とし、$\dot\psi=-\tilde b(\psi)$, $\psi(0)=x$ の解 $\psi$ をとる（存在は Peano の定理による。一意性は不要）。$\frac d{dt}\Phi(\psi)=-\nabla\Phi\cdot(\frac12a\nabla\Phi+\ell)=-\frac12\nabla\Phi^{\mathsf T}a\nabla\Phi<0$（$\psi\ne x_0$ のとき）。$\partial D$ 上では $\Phi\ge c^*>\Phi(x)\ge\Phi(\psi(t))$ なので $\psi$ は $D$ を出られず、コンパクト集合 $\{y\in\bar D:\Phi(y)\le\Phi(x)\}$ に留まる。LaSalle の不変性原理より、$\omega$ 極限集合は $\nabla\Phi^{\mathsf T}a\nabla\Phi=0$ の集合、すなわち $\{x_0\}$ に含まれるので $\psi(t)\to x_0$。あとは定理 4.4 と同じく、時間反転 $\varphi(s)=\psi(T-s)$（$\dot\varphi=\tilde b(\varphi)$ をみたし、コストは $\Phi(x)-\Phi(\psi(T))$）に、$x_0$ から $\psi(T)$ への短い線分をつなぐ。閉包への延長は両辺の連続性による。∎

### 5.4 脱出経路は緩和経路の時間反転ではない

定理 5.3 の証明から、最適な脱出経路は

$$
\dot\varphi=\tilde b(\varphi)=+\tfrac12a\nabla V+\ell
$$

をみたす。緩和経路は $\dot x=b=-\frac12a\nabla V+\ell$ だから、**勾配成分だけが反転し、回転成分 $\ell$ は反転しない**。$\ell\ne0$ なら、脱出経路は緩和経路を逆にたどったものと一致しない。確率論的には、定常過程の時間反転のドリフト $b^*=-b+\frac\varepsilon{p_\varepsilon}\nabla\cdot(ap_\varepsilon)$ が $\varepsilon\to0$ で $-\tilde b=-\frac12a\nabla V-\ell$ に収束することに対応し、「ゆらぎの経路は、随伴過程の緩和経路の時間反転」である【形式的導出】。

生物学的には、分化の経路と逆向きの遷移（リプログラミング）の経路が異なりうることの数学的表現である。逆に、両者が一致するなら系は実効的に詳細釣り合いをみたす。

**例（厳密に解ける2つの場合。いずれも SymPy で確認）**

- $b=-(I+cJ)\nabla U$、$a=I$、$J$ は反対称行列（$J^{\mathsf T}=-J$）。$V=2U$、$\ell=-cJ\nabla U$。$\ell\cdot\nabla V=0$ かつ $\nabla\cdot\ell=0$ で、$e^{-2U/\varepsilon}$ が任意の $\varepsilon$ で厳密な定常密度になり、定常確率流は $J_{ss}=\ell\,p_{ss}\ne0$。定常分布は勾配系と同じだが、力学は不可逆である。
- 線形系 $b=Bx$（$B$ は安定行列）、$a$ は定数の正定値行列。Lyapunov 方程式 $B\Sigma+\Sigma B^{\mathsf T}+a=0$ の解 $\Sigma$ により $V(0,x)=\frac12x^{\mathsf T}\Sigma^{-1}x$（定常分布は $N(0,\varepsilon\Sigma)$）。$V=\frac12x^{\mathsf T}Mx$ とおいた Hamilton–Jacobi 方程式は Riccati 方程式 $B^{\mathsf T}M+MB+MaM=0$ で、$M=0$ と $M=\Sigma^{-1}$ が解である。正定値解が準ポテンシャルを与える。

### 5.5 定常密度の WKB 漸近と前因子

**命題 5.4【形式的導出】** 定常 Fokker–Planck 方程式 $0=-\nabla\cdot(bp)+\frac\varepsilon2\sum\partial_i\partial_j(a_{ij}p)$ に $p_\varepsilon=K(x)e^{-V(x)/\varepsilon}(1+O(\varepsilon))$ を代入すると、

- $O(\varepsilon^{-1})$: $H(x,\nabla V)=0$。
- $O(\varepsilon^0)$（$a=I$ の場合）: $\tilde b\cdot\nabla K+(\nabla\cdot\ell)\,K=0$。

（SymPy で両方の次数を確認した。）第2式は、$\log K$ が脱出経路 $\dot\varphi=\tilde b(\varphi)$ に沿って $-\nabla\cdot\ell$ の割合で変化することを意味する。$\nabla\cdot\ell\equiv0$ なら $K$ は定数にとれて $e^{-V/\varepsilon}$ が厳密な定常密度になるが、一般には $\nabla\cdot\ell\ne0$ で、前因子は経路に沿った非局所的な量になる。

また、定常確率流は $J_{ss}=bp-\frac\varepsilon2\nabla\cdot(ap)=(b+\frac12a\nabla V)p+O(\varepsilon)=\ell\,p+O(\varepsilon)$ なので、$\ell$ は定常確率流の速度場の小ノイズ極限である。

厳密な主張は次の形である。アトラクターが $x_0$ のみ（大域的に吸引的）で、定常分布 $\mu_\varepsilon$ が存在すれば、$x$ の小さな近傍 $B_\delta(x)$ について $\lim_{\delta\to0}\lim_{\varepsilon\to0}-\varepsilon\log\mu_\varepsilon(B_\delta(x))=V(x_0,x)$【引用：Freidlin–Wentzell 第6章。密度の各点での主張ではなく近傍の確率についての主張である。コンパクト性などの仮定の詳細は要確認】。

### 5.6 $V$ の非滑らかさ

非勾配系では $V$ は一般に大域的には $C^1$ 級でない。$V$ は相空間 $(x,p)$ の不動点 $(x_0,0)$ の不安定多様体（Lagrange 多様体）$\{p=\nabla V(x)\}$ から決まるが、この多様体の配位空間への射影が1対1でなくなると、同じ点 $x$ に到達する極値経路が複数生じ、作用が等しくなる点の集合（switching line）で $\nabla V$ が跳ぶ。折り返しの縁は火線（caustic）で、そこでは WKB の前因子が発散する。Maier–Stein のモデル $b=(x-x^3-\alpha xy^2,\ -(1+x^2)y)$ では、$\alpha$ が臨界値 $\alpha_c=4$ を超えると、最適脱出経路が対称軸から分岐して鞍点に斜めに入り、火線が現れる【引用：Maier–Stein 1993, 1996】。

臨界値は次のように確かめられる【形式的導出】。対称軸の近くで $V=\frac12(1-x^2)^2+\frac12w(x)y^2+O(y^4)$ とおき、Hamilton–Jacobi 方程式の $y^2$ の係数を比べると、$w$ は $-\frac12(x-x^3)w'=-2\alpha x^2(1-x^2)+(1+x^2)w-\frac12w^2$、$w(-1)=4$ をみたす。$\alpha=4$ では $w=4x^2$ が厳密な解で、鞍点 $x=0$ で $w=0$ になる。数値積分では、$\alpha<4$ なら $w$ は $x\to0$ で $2$ に近づき、$\alpha>4$ なら鞍点に着く前に $w\to-\infty$ と発散して、軸上の経路は作用の極小でなくなる。

実用上の帰結: (i) $V$ を滑らかな関数で近似する数値計算やニューラルネットによる表現は、尾根の近くで誤差が大きい。(ii) 最適経路を1本求めただけでは大域的最小とは限らない。

### 5.7 $-\varepsilon\log p_{ss}$ と準ポテンシャルは同じではない

$\phi_\varepsilon(x):=-\varepsilon\log p_\varepsilon(x)$（有限ノイズでの「地形」）と $V$（$\varepsilon\to0$ の極限の量）は次の点で異なる。

1. **前因子。** $\phi_\varepsilon=V-\varepsilon\log K+O(\varepsilon^2)$。$K$ は井戸の幅（エントロピー的寄与）と $\nabla\cdot\ell$ を含む。井戸の占有確率の比は $e^{-\Delta V/\varepsilon}$ だけでなく前因子にも依存する（1次元の勾配系なら $\sqrt{\pi\varepsilon/U''(x_i)}$ の比）。
2. **有限 $\varepsilon$ での厳密な分解は直交しない。** 任意の $\varepsilon$ で $b=-\frac12a\nabla\phi_\varepsilon+\frac\varepsilon2\nabla\cdot a+J_{ss}/p_\varepsilon$（$(\nabla\cdot a)_i=\sum_j\partial_ja_{ij}$）が成り立つ【証明：$J_{ss}$ の定義を書き直しただけ】。ここで $\nabla\cdot J_{ss}=0$ だが、$J_{ss}/p_\varepsilon$ と $\nabla\phi_\varepsilon$ は一般に直交しない。直交性 $\ell\cdot\nabla V=0$ は極限でのみ成り立つ。その代わり $\ell$ は一般に発散をもつ。
3. **複数のアトラクター。** 安定な平衡点 $K_1,\dots,K_m$ があるとき、$-\varepsilon\log p_\varepsilon$ の極限は個々の $V(K_i,\cdot)$ ではなく、それらを貼り合わせた大域的な準ポテンシャル $W(x)=\min_i[W(K_i)+V(K_i,x)]-\min_jW(K_j)$ である。定数 $W(K_i)$ は、$V_{mn}$ を「$K_m$ から $K_n$ へ、他のアトラクターを経由せずに移る最小コスト」として、$i$ に向かう有向全域木 $g$ についての最小値 $W(K_i)=\min_g\sum_{(m\to n)\in g}V_{mn}$ で与えられる【引用：Freidlin–Wentzell 第6章】。$m=2$ なら $W(K_1)=V_{21}$、$W(K_2)=V_{12}$ で、占有確率の比 $\asymp e^{-(V_{21}-V_{12})/\varepsilon}$ は2状態 Markov 連鎖の $k_{21}/k_{12}$ と整合する。
4. **障壁の高さと遷移率。** $m=2$ では $W$ の障壁の高さ $W(z)-W(K_i)$ は遷移の指数 $V(K_i,z)$ に一致する。$m\ge3$ の非勾配系では一致するとは限らない。例として、直接の遷移コストが巡回的（$V_{12}=V_{23}=V_{31}=s$、逆向きがすべて $L>s$）なら、上の公式から $W(K_1)=\min(L+s,\,2s,\,2L)=2s$、同様に $W(K_2)=W(K_3)=2s$ となる。$K_1$ と $K_2$ の間の鞍点 $z_{12}$ では $V(K_1,z_{12})=s$ なので $W(z_{12})-W(K_2)=s$ だが、$K_2$ から $z_{12}$ を直接越える遷移の指数は $L$ である（公式を当てはめた手計算）。定常分布の地形の障壁から個別の遷移率を読むことは、詳細釣り合いが破れた多安定系では正当化されない。

## 6. Kramers 公式と Eyring–Kramers 公式

大偏差は遷移時間の指数しか与えない。前因子まで含めた精密な漸近（$E\tau\simeq C\,e^{\bar V/\varepsilon}$ の $C$）は別の解析を要する。1次元では厳密な公式から初等的に導ける。

### 6.1 1次元の平均初到達時刻の厳密な公式

$dX=-U'(X)dt+\sqrt\varepsilon\,dW$、$\tau_c=\inf\{t:X_t=c\}$ とする。

**定理 6.1【証明】** $U\in C^2(\mathbb R)$、$U(x)\to\infty$（$x\to-\infty$）、$\int_{-\infty}^ce^{-2U/\varepsilon}dw<\infty$ とする。$x\le c$ に対して

$$
E_x[\tau_c]=T(x):=\frac2\varepsilon\int_x^ce^{2U(y)/\varepsilon}\Bigl(\int_{-\infty}^ye^{-2U(w)/\varepsilon}dw\Bigr)dy.
$$

**証明** $G(y)=\int_{-\infty}^ye^{-2U/\varepsilon}dw$ とおく。

(i) $T(c)=0$、$T'(y)=-\frac2\varepsilon e^{2U(y)/\varepsilon}G(y)$、$T''=-\frac2\varepsilon\bigl[\frac{2U'}\varepsilon e^{2U/\varepsilon}G+1\bigr]$ なので、$\frac\varepsilon2T''-U'T'=-1$。すなわち生成作用素 $L=-U'\partial_x+\frac\varepsilon2\partial_x^2$ について $LT=-1$。

(ii) $\tau_N$ を区間 $(-N,c)$ からの脱出時刻とする。Itô の公式より $T(X_{t\wedge\tau_N})-T(x)=-(t\wedge\tau_N)+\sqrt\varepsilon\int_0^{t\wedge\tau_N}T'(X_s)dW_s$。$T'$ は $[-N,c]$ で有界なので確率積分の期待値は0で、$E_x[t\wedge\tau_N]=T(x)-E_x[T(X_{t\wedge\tau_N})]\le T(x)$。$t\to\infty$ として $E_x\tau_N\le T(x)<\infty$、とくに $\tau_N<\infty$ a.s. であり、有界収束定理から $E_x\tau_N=T(x)-T(-N)\,P_x(X_{\tau_N}=-N)$。

(iii) 尺度関数（$Ls=0$ の解）を使うと $P_x(X_{\tau_N}=-N)=\int_x^ce^{2U/\varepsilon}dy\big/\int_{-N}^ce^{2U/\varepsilon}dy$。したがって

$$
T(-N)\,P_x(X_{\tau_N}=-N)=\frac2\varepsilon\int_x^ce^{2U/\varepsilon}dy\cdot\frac{\int_{-N}^ce^{2U(y)/\varepsilon}G(y)\,dy}{\int_{-N}^ce^{2U(y)/\varepsilon}dy}.
$$

最後の比は重み $e^{2U/\varepsilon}$ による $G$ の加重平均である。$y\to-\infty$ で $G(y)\to0$、重みの総量は $\infty$ に発散するので、この比は $N\to\infty$ で0に収束する。$\tau_N\uparrow\tau_c$（$U\to\infty$ より $-\infty$ には有限時間で到達しない）と単調収束定理から $E_x\tau_c=T(x)$。∎

### 6.2 Kramers 公式：Laplace の方法による証明

**定理 6.2（Kramers 公式, 1次元）【証明】** 定理 6.1 の仮定に加えて、$m<z<c$、$m$ は極小点で $U''(m)>0$、$z$ は極大点で $U''(z)<0$ とし、領域 $\{(y,w):w\le y\le c\}$ 上で $\Psi(y,w)=U(y)-U(w)$ が $(z,m)$ でのみ最大値 $\Delta U=U(z)-U(m)$ をとるとする（たとえば $U$ が $(-\infty,m]$ で狭義減少、$[m,z]$ で狭義増加、$[z,c]$ で狭義減少ならよい）。さらに、遠方の寄与が無視できる程度に $U$ が $-\infty$ で増大するとする。このとき、任意に固定した $x<z$ に対して

$$
E_x[\tau_c]=\frac{2\pi}{\sqrt{U''(m)\,\lvert U''(z)\rvert}}\ e^{2\Delta U/\varepsilon}\,(1+o(1))\qquad(\varepsilon\to0).
$$

**証明** 定理 6.1 より $T(x)=\frac2\varepsilon\iint_{\Omega_x}e^{2\Psi(y,w)/\varepsilon}dw\,dy$、$\Omega_x=\{x\le y\le c,\ w\le y\}$。$x<z<c$ かつ $m<z$ なので $(z,m)$ は $\Omega_x$ の内点で、仮定より $\Psi$ の $\Omega_x$ 上の唯一の最大点である。そこでの Hesse 行列は $\operatorname{diag}(U''(z),-U''(m))$ で負定値。2次元の Laplace の方法 $\iint e^{-\frac\lambda2(\alpha u^2+\beta v^2)}du\,dv=\frac{2\pi}{\lambda\sqrt{\alpha\beta}}$ を $\lambda=2/\varepsilon$、$\alpha=\lvert U''(z)\rvert$、$\beta=U''(m)$ で使うと

$$
\iint_{\Omega_x}e^{2\Psi/\varepsilon}dw\,dy=e^{2\Delta U/\varepsilon}\frac{\pi\varepsilon}{\sqrt{U''(m)\lvert U''(z)\rvert}}(1+o(1)).
$$

$\frac2\varepsilon$ を掛けて結論を得る。∎

**この公式から読み取るべきこと**

- **出発点によらない。** 井戸の中のどこから出発しても主要項は同じである（井戸内の緩和は指数的に速い）。これが「状態 $m$ からの遷移率」という概念を正当化する。遷移率は $k=1/E\tau=\frac{\sqrt{U''(m)\lvert U''(z)\rvert}}{2\pi}e^{-2\Delta U/\varepsilon}$。
- **到達点の取り方と因子2。** 障壁の頂上 $z$ までの平均時間（$c=z$）は、$y$ の積分が Gauss 関数の半分しか覆わないので、上の値の半分になる。頂上に達した軌道の半分は元の井戸に戻るからである。文献の公式を比べるときは、到達点が頂上か、頂上を越えた先かを確認する。
- **物理の単位。** $\gamma\,dX=-U'dt+\sqrt{2\gamma k_BT}\,dW$ では $k=\frac{\sqrt{U''(m)\lvert U''(z)\rvert}}{2\pi\gamma}e^{-\Delta U/(k_BT)}$（過減衰極限の Kramers 公式）。
- **補正項。** $U$ が十分滑らか（$C^4$ 級）なら、高次の Laplace 展開により相対誤差は $O(\varepsilon)$。$U=x^4/4-x^2/2$ では $E\tau=\frac{2\pi}{\sqrt2}e^{1/(2\varepsilon)}\bigl(1+\frac34\varepsilon+O(\varepsilon^2)\bigr)$（1次元 Laplace 展開の補正公式による手計算。6.6節の数値と整合）。$\varepsilon$ が障壁の数分の1程度では、主要項だけの公式は10〜20%ずれる。
- **適用限界。** 公式は $\Delta U\gg\varepsilon$ のときの漸近式である。障壁が消える分岐点の近く（$U''(m),U''(z)\to0$）では Laplace の方法が破綻し、別のスケーリングが必要になる。

### 6.3 多次元の Eyring–Kramers 公式

**定理 6.3（Eyring–Kramers 公式）【引用】** $U:\mathbb R^d\to\mathbb R$ が十分滑らかで、無限遠で適切に増大し、臨界点がすべて非退化とする。$x$ を極小点、$B$ を $x$ より低い極小点たちの小さな近傍の和集合、$z$ を $x$ と $B$ を隔てる最も低い鞍点（一意と仮定）とし、$\nabla^2U(z)$ はただ1つの負の固有値 $\lambda^-(z)$ をもつとする。$dX=-\nabla U\,dt+\sqrt{2\varepsilon}\,dW$（**規約B**）に対して

$$
E_x[\tau_B]=\frac{2\pi}{\lvert\lambda^-(z)\rvert}\sqrt{\frac{\lvert\det\nabla^2U(z)\rvert}{\det\nabla^2U(x)}}\ e^{(U(z)-U(x))/\varepsilon}\,(1+o(1)).
$$

本ノートの規約A（$\sqrt\varepsilon\,dW$）では、前因子はそのままで指数が $e^{2(U(z)-U(x))/\varepsilon}$ になる。（Bovier–Eckhoff–Gayrard–Klein 2004 がポテンシャル論による厳密な証明を与えた。誤差項の精密な次数は要確認。Helffer–Klein–Nier 2004 は Witten Laplacian の半古典解析による証明と完全な漸近展開を与えた。概説は Berglund 2013。）

$d=1$ では $\lambda^-=U''(z)$、行列式の比は $\lvert U''(z)\rvert/U''(m)$ で、定理 6.2 に一致する。

**前因子の意味** $\lvert\lambda^-(z)\rvert$ は鞍点から離れる速さ、行列式の比は井戸と峠の「幅」の比（エントロピー的因子）である。峠が狭く井戸が広いほど遷移は遅い。多次元では、障壁の高さが同じでも、横方向の曲率によって遷移率が変わる。

**ポテンシャル論による導出の骨子【形式的導出】**（規約Aで書く。）生成作用素 $L=\frac\varepsilon2\Delta-\nabla U\cdot\nabla$ は $e^{-2U/\varepsilon}dx$ に関して対称で、Dirichlet 形式は $\mathcal E(h)=\frac\varepsilon2\int\lvert\nabla h\rvert^2e^{-2U/\varepsilon}dx$。$A$ を $x$ の小さな近傍、$h_{A,B}(y)=P_y(\tau_A<\tau_B)$ を平衡ポテンシャル（7.3節の committor 関数と同じもの）、$\operatorname{cap}(A,B)=\mathcal E(h_{A,B})$ を容量とすると、厳密な等式

$$
E_{\nu_A}[\tau_B]=\frac1{\operatorname{cap}(A,B)}\int_{B^c}h_{A,B}(y)\,e^{-2U(y)/\varepsilon}dy
$$

が成り立つ（$\nu_A$ は $\partial A$ 上の平衡測度）。分子は井戸の底の周りの Gauss 積分 $(\pi\varepsilon)^{d/2}(\det\nabla^2U(x))^{-1/2}e^{-2U(x)/\varepsilon}$。分母は鞍点の近傍で決まる。不安定方向の座標を $u$ とすると、$h$ は $\frac\varepsilon2h''-\partial_uU\,h'=0$ をみたし $h'(u)=\sqrt{\lvert\lambda^-\rvert/(\pi\varepsilon)}\,e^{-\lvert\lambda^-\rvert u^2/\varepsilon}$。これを Dirichlet 形式に代入して

$$
\operatorname{cap}(A,B)\simeq\frac{\lvert\lambda^-(z)\rvert}{2\pi}\cdot\frac{(\pi\varepsilon)^{d/2}}{\sqrt{\lvert\det\nabla^2U(z)\rvert}}\,e^{-2U(z)/\varepsilon}.
$$

比をとれば公式を得る。容量は変分原理（Dirichlet 原理と Thomson 原理）で上下から挟めるので、これが厳密な証明になる。

### 6.4 生成作用素の小固有値と準安定状態

**事実【引用】** 定理 6.3 と同様の仮定（さらに障壁の高さがすべて異なるという一般性の仮定）のもとで、$U$ が $n$ 個の極小点をもてば、$-L_\varepsilon$ はちょうど $n$ 個の指数的に小さい固有値（0を含む）をもち、残りのスペクトルはそれらから $\varepsilon$ によらない定数以上離れている。小さい固有値はそれぞれ、ある井戸から「より深い井戸の集合」への平均遷移時間の逆数に漸近的に等しい（Bovier–Gayrard–Klein 2005, Helffer–Klein–Nier 2004）。

対称な二重井戸では、2状態 Markov 連鎖の緩和率として $\lambda_1=k_{12}+k_{21}=2k$。対応する固有関数は各井戸の上でほぼ定数で、鞍点の近くで急に符号を変える（committor 関数のアフィン変換に近い）。「小さい固有値の個数＝準安定状態の数、固有関数の準位集合＝状態の分割」という対応は、Markov 状態モデルやスペクトルクラスタリングの理論的根拠であり、1細胞データに対する拡散写像（diffusion map）による状態・軌道の抽出もこの文脈で解釈できる。

### 6.5 非勾配系の前因子

非勾配系では、指数は準ポテンシャルの差 $V(x_0,z)$ で与えられるが、前因子は Eyring–Kramers 公式の単純な置き換えでは得られない。Bouchet–Reygner（2016）は、$V$ が経路の近傍で滑らかという仮定のもとで、(i) $\lambda^-$ を鞍点での **ドリフト $b$ の線形化** の不安定固有値に、(ii) 行列式を $V$ の Hesse 行列のものに置き換え、(iii) さらに最適脱出経路に沿った $\nabla\cdot\ell$ の時間積分の指数関数（命題 5.4 の輸送方程式の解）を掛けた公式を、漸近接続によって導いた【引用。符号と正確な形は原論文で要確認】。注意点は次のとおり。

- 導出は形式的（漸近接続）で、一般の場合の厳密な証明は確立していない。定常分布が Gibbs 型（$\nabla\cdot\ell=0$ に当たる場合）については厳密な結果がある（Landim–Mariani–Seo 2019、Le Peutrec–Michel 2020）。
- 5.6節のとおり $V$ は一般に滑らかでなく、火線があると前因子の $\varepsilon$ 依存性自体が変わりうる（Maier–Stein）。
- したがって非勾配な GRN モデルでは、指数は理論（準ポテンシャル）で、前因子は数値（7節の稀事象サンプリング）で求めるのが現実的である。

### 6.6 数値検証

二重井戸 $U=x^4/4-x^2/2$（$m=-1$, $z=0$, $\Delta U=1/4$, $U''(m)=2$, $\lvert U''(z)\rvert=1$）、$dX=-U'dt+\sqrt\varepsilon\,dW$、出発点 $-1$、到達点 $+1$。Kramers 公式は $\frac{2\pi}{\sqrt2}e^{1/(2\varepsilon)}$。「厳密」は定理 6.1 の二重積分の数値積分、「模擬」は Euler–Maruyama法（$\Delta t=2\times10^{-3}$、3000本）、$\lambda_1$ は生成作用素の差分近似の最小非零固有値である。

| $\varepsilon$ | 厳密 $E\tau$ | Kramers 公式 | 厳密/公式 | 模擬（平均 ± 標準誤差） | $2/\lambda_1$ |
|---|---|---|---|---|---|
| 0.25 | 41.03 | 32.83 | 1.250 | 41.93 ± 0.74 | 35.20 |
| 0.16 | 120.0 | 101.1 | 1.187 | 116.8 ± 2.1 | 112.5 |
| 0.125 | 277.1 | 242.6 | 1.142 | 271.0 ± 4.9 | 268.6 |
| 0.10 | 729.7 | 659.4 | 1.107 | （未実施） | 720.4 |
| 0.05 | $1.021\times10^5$ | $9.786\times10^4$ | 1.043 | （未実施） | $1.021\times10^5$ |
| 0.025 | $2.199\times10^9$ | $2.156\times10^9$ | 1.020 | （未実施） | （未実施） |

読み取れること: (i) 厳密/公式の比は1に近づき、$(\text{比}-1)/\varepsilon$ は $\varepsilon=0.05,0.025,0.0125$ で $0.868,0.800,0.774$ と、手計算の補正係数 $\frac34$ に向かう。(ii) 模擬は厳密な値と標準誤差の2倍以内で一致する。脱出時刻の変動係数は $0.96\to0.99$ と1に近づき、指数分布への収束（定理 4.3 の3）と整合する。(iii) $\lambda_1\approx2/E\tau$ は $\varepsilon$ が小さいほどよく成り立つ（$\varepsilon=0.05$ で相対差 $10^{-4}$ 程度）。(iv) 頂上までの平均時間 $E_{-1}\tau_0$ は公式の半分に近づく（$\varepsilon=0.025$ で比 1.020）。

多次元の前因子の確認として、$U(x,y)=x^4/4-x^2/2+\frac12(1+x^2)y^2$（極小点 $(\pm1,0)$ で Hesse 行列 $\operatorname{diag}(2,2)$、鞍点 $(0,0)$ で $\operatorname{diag}(-1,1)$）を模擬した（2000本）。Eyring–Kramers 公式は $\pi e^{1/(2\varepsilon)}$、横方向を無視した1次元の公式は $\frac{2\pi}{\sqrt2}e^{1/(2\varepsilon)}$ である。

| $\varepsilon$ | 模擬 $E\tau$ | Eyring–Kramers | 模擬/EK | 1次元公式 | 模擬/1次元公式 |
|---|---|---|---|---|---|
| 0.16 | 95.3 ± 2.0 | 71.5 | 1.33 | 101.1 | 0.94 |
| 0.125 | 213.2 ± 4.7 | 171.5 | 1.24 | 242.6 | 0.88 |
| 0.10 | 554 ± 12 | 466.3 | 1.19 | 659.4 | 0.84 |

模擬/EK の比は $\varepsilon$ とともに1に向かって減少し、1次元公式との比は1から離れていく（極限は $1/\sqrt2\approx0.71$ のはず）。この範囲の $\varepsilon$ では有限ノイズの補正が20〜30%あり、極限値を精度よく確定するには至らないが、行列式の因子が必要であることは支持される。

## 7. 計算手法

### 7.1 最小作用法と幾何的最小作用法（gMAM）

最小作用法（MAM）は、時間 $T$ を固定して離散化した道の作用 $I_T$ を数値的に最小化する。準ポテンシャルでは $T$ についても下限をとる必要があり、端点が平衡点なら最適な $T$ は $\infty$ なので、そのままでは扱いにくい。

**命題 7.1（幾何的作用）【証明】** $a$ が正定値なら

$$
V(x,y)=\inf_\gamma\int_0^1\bigl(\lVert\gamma'\rVert_{a^{-1}}\lVert b(\gamma)\rVert_{a^{-1}}-\langle\gamma',b(\gamma)\rangle_{a^{-1}}\bigr)ds,
$$

ここで下限は $x$ から $y$ への曲線 $\gamma$（径数づけは任意）についてとる。

**証明** 曲線 $\gamma(s)$ を速さの関数 $\lambda(s)>0$ で時間変更する（$dt=ds/\lambda$、$\dot\varphi=\lambda\gamma'$）と、$ds$ あたりのコストは $\frac1{2\lambda}\lVert\lambda\gamma'-b\rVert^2_{a^{-1}}=\frac\lambda2\lVert\gamma'\rVert^2-\langle\gamma',b\rangle+\frac1{2\lambda}\lVert b\rVert^2$。$\lambda$ について最小化すると $\lambda^*=\lVert b\rVert/\lVert\gamma'\rVert$ で、最小値は $\lVert\gamma'\rVert\lVert b\rVert-\langle\gamma',b\rangle$（SymPy で確認）。$b=0$ の点（$\lambda^*=0$、無限の滞在時間）も、径数 $s$ では特異性なく扱える。∎

被積分関数は $\lVert\gamma'\rVert\lVert b\rVert(1-\cos\theta)$（$\theta$ は $\gamma'$ と $b$ のなす角）で、流れに沿う部分はコスト0、勾配系で流れに逆らう部分は $2\lvert\nabla U\rvert\lvert\gamma'\rvert$ となって定理 4.4 を再現する。最適な速さ $\lVert\dot\varphi\rVert_{a^{-1}}=\lVert b\rVert_{a^{-1}}$ は $H=0$ と同値である。gMAM（Heymann–Vanden-Eijnden 2008）はこの幾何的作用を、弧長で等間隔に再配置しながら最小化する。$V$ 全体を格子上で求めるには、Hamilton–Jacobi 方程式に対する ordered upwind 法（Cameron 2012）がある。次元が高いと格子法は使えず、経路ごとの計算に限られる。

### 7.2 string method

勾配系では最適経路は最小エネルギー経路（MEP: 各点で $\nabla U$ が曲線に平行な曲線）であり、string method（E–Ren–Vanden-Eijnden 2002）は、曲線上の点列を勾配流で動かし、弧長で再配置することを繰り返して MEP を求める。鞍点と障壁の高さが得られる。**勾配系専用** であり、非勾配系に使うと、得られる曲線は最適脱出経路ではない（5.4節）。非勾配系には gMAM を使う。

### 7.3 transition path theory（TPT）と committor 関数

TPT は有限の $\varepsilon$ での遷移の統計を記述する。互いに交わらない閉集合 $A,B$ に対し、前向き committor 関数 $q(x)=P_x(\tau_B<\tau_A)$ は

$$
Lq=0\ \ (x\notin A\cup B),\qquad q|_A=0,\quad q|_B=1
$$

の解である【引用：標準的な事実。$q$ が滑らかなら Dynkin の公式から従う】。可逆な場合、$A$ から $B$ への反応流と反応率は

$$
J_R=\frac\varepsilon2\,p_{ss}\,a\nabla q,\qquad\nu_{AB}=\frac\varepsilon2\int_{(A\cup B)^c}p_{ss}\,\nabla q^{\mathsf T}a\nabla q\,dx
$$

で与えられ【引用：E–Vanden-Eijnden 2006。規約Aに書き直した】、$\nu_{AB}$ は 6.3節の容量（に規格化定数を掛けたもの）にほかならない。不可逆な場合は、時間反転過程の committor 関数 $q^-$ が別に必要で、$J_R=q\,q^-J_{ss}+\frac\varepsilon2p_{ss}\,a(q^-\nabla q-q\nabla q^-)$ となる（$q^-(x)$ は、時刻をさかのぼると $B$ より先に $A$ に出会う確率）。これは、反応軌道の密度 $\rho_R=p_{ss}\,q\,q^-$ を、$B$ に先に着くと条件づけた過程のドリフト $b+\varepsilon a\nabla\log q$ で運ぶ確率流 $(b+\varepsilon a\nabla\log q)\rho_R-\frac\varepsilon2\nabla\cdot(a\rho_R)$ を整理したもので、$A\cup B$ の外で発散0になる。

committor 関数は「いまの状態から、$A$ より先に $B$ に到達する確率」で、反応座標として最適であり、等値面 $q=\frac12$ が遷移状態の集合である。細胞運命の文脈では、ある細胞状態が各終端状態に至る確率（fate probability）がまさにこれで、1細胞データから推定した Markov 連鎖の吸収確率として計算される量は committor 関数の離散版である。高次元では $Lq=0$ を格子で解けないので、変分原理（$q$ は境界条件のもとで Dirichlet 形式を最小化する）に基づく関数近似が使われる。

### 7.4 稀事象サンプリング

遷移率が $e^{-\bar V/\varepsilon}$ のとき、素朴な模擬の計算量は $e^{\bar V/\varepsilon}$ に比例する。

**重点サンプリングと Girsanov の定理。** 制御 $u$ を加えた $dX=(b+\sigma u)dt+\sqrt\varepsilon\,\sigma\,d\tilde W$ を模擬し、尤度比

$$
\frac{dP}{dQ}=\exp\Bigl(-\frac1{\sqrt\varepsilon}\int_0^Tu\cdot d\tilde W-\frac1{2\varepsilon}\int_0^T\lvert u\rvert^2dt\Bigr)
$$

で重みづける【証明】。実際、$P$ のもとでの Brown 運動 $W$ に対し $\tilde W=W-\varepsilon^{-1/2}\int_0^{\cdot}u\,dt$ とおくと、元の SDE は上の形に書ける。Girsanov の定理（$u$ は Novikov 条件をみたすとする）より、$\tilde W$ を Brown 運動にする測度 $Q$ は $\frac{dQ}{dP}=\exp(\varepsilon^{-1/2}\int u\cdot dW-\frac1{2\varepsilon}\int\lvert u\rvert^2dt)$ で、これを $\tilde W$ で書き直して逆数をとればよい。分散0の理想的な制御は、$h(t,x)$ を「$(t,x)$ から出発して稀事象が起こる確率」として $u^*=\varepsilon\,\sigma^{\mathsf T}\nabla\log h$（Doob の $h$ 変換）である。$-\varepsilon\log h$ は $\varepsilon\to0$ で Freidlin–Wentzell の変分問題の値関数に収束するので、Hamilton–Jacobi 方程式の（劣）解から漸近的に最適な制御が作れる（Dupuis–Wang、Vanden-Eijnden–Weare 2012）。**注意:** 最適経路に沿うだけの状態によらない（開ループの）傾け方は、経路から外れた標本の重みが爆発して分散が無限大になりうる。状態フィードバック型の制御が必要である。

**分割法（splitting）。** 測度変換を使わず、有望な標本を複製する。

- forward flux sampling（FFS; Allen–Warren–ten Wolde 2005）: 秩序変数の界面 $\lambda_0<\dots<\lambda_n$ を置き、遷移率を $\Phi_{A,0}\prod_iP(\lambda_{i+1}\mid\lambda_i)$ と分解して各因子を推定する。詳細釣り合いも定常分布の知識も不要で、Gillespie 法にそのまま使える。遺伝子スイッチの切り替えを対象として導入された手法である。
- adaptive multilevel splitting（AMS; Cérou–Guyader 2007）: 界面を事前に決めず、反応座標の最大到達値が最も低い標本を捨て、他の標本をその水準から分岐させて補う。反応座標の選び方によらず不偏な推定量が作れる（離散時間での正しい実装が条件）が、分散は反応座標に依存し、最適な反応座標は committor 関数である【引用：Bréhier ら 2016】。

どの方法でも、反応座標（秩序変数）の選択が効率を支配し、悪い選択は「見かけ上収束した誤った値」を与えうる。検証には、$\varepsilon$ が大きめの領域で素朴な模擬と比較し、指数の傾き $\varepsilon\log k$ が gMAM の $\bar V$ と整合するかを確かめる。

## 8. ジャンプ過程（化学マスター方程式）の大偏差

### 8.1 設定と Hamiltonian

分子数 $n\in\mathbb Z_{\ge0}^d$、濃度 $x=n/N$（$N$ は系のサイズ）とし、反応 $r$ が量論ベクトル $\nu_r$ と速度 $N\,a_r(x)$（$a_r$ は傾向関数を $N$ で割ったもの。添字のない $a$ は拡散行列）をもつ密度依存 Markov 連鎖を考える。生成作用素は

$$
L_Nf(x)=N\sum_ra_r(x)\bigl[f(x+\nu_r/N)-f(x)\bigr]
$$

で、小さいパラメータは $\varepsilon=1/N$ である。$N\to\infty$ で $x$ は反応速度式 $\dot x=F(x)=\sum_r\nu_ra_r(x)$ の解に収束する（Kurtz の大数の法則）。3.3節の処方で Hamiltonian を求めると

$$
H(x,p)=\lim_{N\to\infty}\frac1Ne^{-Np\cdot x}L_Ne^{Np\cdot x}=\sum_ra_r(x)\bigl(e^{p\cdot\nu_r}-1\bigr)
$$

【証明：代入すれば極限をとる前から等式】。各反応チャネルは Poisson 過程なので、Poisson 分布のキュムラント母関数 $\lambda(e^\theta-1)$ が現れる。

**定理 8.1【引用】** $a_r$ が有界 Lipschitz で下から正の定数で抑えられるなど適切な条件のもとで、$X^N$ の道の法則は速度 $N$、レート関数 $I(\varphi)=\int_0^TL(\varphi,\dot\varphi)dt$、$L(x,v)=\sup_p\{p\cdot v-H(x,p)\}$ の LDP をみたす（Shwartz–Weiss 1995、Feng–Kurtz 2006）。化学反応系では境界（分子数0）で速度が0になるため条件が微妙で、Agazzi–Dembo–Eckmann（2018）などの扱いが必要になる【条件の詳細は要確認】。

準ポテンシャル、Hamilton–Jacobi 方程式 $H(x,\nabla V)=0$、$V$ が $\dot x=F(x)$ の Lyapunov 関数であることは、拡散の場合と同じ構造で成り立つ（$H$ は $p$ について凸で $H(x,0)=0$、$\partial_pH(x,0)=F$ なので、$H(x,\nabla V)=0$ なら凸性より $F\cdot\nabla V\le0$）。gMAM は一般の Hamiltonian に対して定式化されているので、ジャンプ過程にも使える。

### 8.2 拡散近似は Hamiltonian の2次打ち切りである

化学 Langevin 方程式（CLE）$dX=F(X)dt+N^{-1/2}\sum_r\nu_r\sqrt{a_r(X)}\,dW_r$ の Hamiltonian は、$a(x)=\sum_r\nu_r\nu_r^{\mathsf T}a_r(x)$ として

$$
H_{\mathrm{CLE}}(x,p)=F(x)\cdot p+\tfrac12p^{\mathsf T}a(x)p
$$

であり、これは $H$ の $p$ についての2次までの Taylor 展開にほかならない（Kramers–Moyal 展開の2次打ち切りに対応）。したがって CLE の準ポテンシャルが正しいのは、最適経路に沿って $\lvert p\cdot\nu_r\rvert\ll1$ の場合に限られる。中心極限定理の領域（典型的なゆらぎ、$p=O(N^{-1/2})$）では正しいが、大偏差の領域（$p=O(1)$）では一般に誤る。誤差は指数の中に $N$ 倍されて入るので、遷移率・絶滅時間の誤差は $N$ について指数的に増大する。

### 8.3 出生死滅過程：厳密な準ポテンシャル

1種、出生率 $N\lambda(x)$、死亡率 $N\mu(x)$（$\nu=\pm1$）とする。

**命題 8.2【証明】** $\lambda,\mu$ が $[x_0,x]$ で連続かつ正とする。

1. $H(x,p)=\lambda(e^p-1)+\mu(e^{-p}-1)=(e^p-1)(\lambda-\mu e^{-p})$ なので、$H=0$ の根は $p=0$ と $p=\log(\mu/\lambda)$。
2. 定常分布 $\pi$ が存在するとき、$n/N\to x$、$n_0/N\to x_0$ として

$$
-\frac1N\log\frac{\pi_n}{\pi_{n_0}}\ \longrightarrow\ \Phi(x)-\Phi(x_0),\qquad\Phi(x)=\int^x\log\frac{\mu(y)}{\lambda(y)}\,dy.
$$

**証明** (2) 出生死滅連鎖の詳細釣り合いより $\pi_n/\pi_{n-1}=\lambda((n-1)/N)/\mu(n/N)$。対数をとって和をとると $\frac1N\sum_{k=n_0+1}^n[\log\lambda(\frac{k-1}N)-\log\mu(\frac kN)]$ で、これは Riemann 和として $\int_{x_0}^x\log(\lambda/\mu)dy$ に収束する。∎

対応する CLE では $H_{\mathrm{CLE}}=(\lambda-\mu)p+\frac12(\lambda+\mu)p^2=0$ より $p_{\mathrm{CLE}}=2(\mu-\lambda)/(\mu+\lambda)$。

**命題 8.3（出生死滅過程では CLE は障壁を必ず過小評価する）【証明】** $u=(\mu-\lambda)/(\mu+\lambda)\in(-1,1)$ とおくと

$$
p_{\mathrm{exact}}=\log\frac\mu\lambda=2\operatorname{artanh}u=2u+\tfrac23u^3+\tfrac25u^5+\cdots,\qquad p_{\mathrm{CLE}}=2u.
$$

$\lvert\operatorname{artanh}u\rvert\ge\lvert u\rvert$ で符号は等しいから、安定点 $x_0$ から登るどの向きでも $V_{\mathrm{CLE}}(x_0,x)\le V_{\mathrm{exact}}(x_0,x)$ で、差は主要項で $\frac23\lvert\int_{x_0}^xu^3dy\rvert$。等号は $u\equiv0$ のときのみ。∎

つまり CLE は遷移率を因子 $\approx e^{N\Delta S}$（$\Delta S=V_{\mathrm{exact}}-V_{\mathrm{CLE}}>0$）だけ **過大評価** する。誤差の大きさを決めるのは、経路に沿った出生と死亡の不均衡 $u$ である。

### 8.4 具体的な比較計算

**SIS モデル（絶滅時間）** 感染 $a_+=R_0x(1-x)$、回復 $a_-=x$。流行平衡 $x^*=1-1/R_0$ から絶滅（$x=0$）までの指数は

$$
S_{\mathrm{exact}}=\int_0^{x^*}\log\bigl(R_0(1-y)\bigr)dy=\log R_0-1+\frac1{R_0},\qquad S_{\mathrm{CLE}}=2\Bigl(1-\frac1{R_0}\Bigr)-\frac4{R_0}\log\frac{R_0+1}2
$$

（SymPy で確認）。$R_0=1+\delta$ の近くでは $S_{\mathrm{exact}}=\frac{\delta^2}2-\frac{2\delta^3}3+\frac{3\delta^4}4-\cdots$、$S_{\mathrm{CLE}}=\frac{\delta^2}2-\frac{2\delta^3}3+\frac{35\delta^4}{48}-\cdots$ で、分岐点の近くでのみ一致する。

| $R_0$ | $S_{\mathrm{exact}}$ | $S_{\mathrm{CLE}}$ | $\Delta S$ | $e^{N\Delta S}$（$N=100$） | $e^{N\Delta S}$（$N=400$） |
|---|---|---|---|---|---|
| 1.5 | 0.07213 | 0.07162 | 0.00051 | 1.05 | 1.23 |
| 2 | 0.19315 | 0.18907 | 0.00408 | 1.50 | 5.11 |
| 5 | 0.80944 | 0.72111 | 0.08833 | $6.9\times10^3$ | $2.2\times10^{15}$ |

有限の $N$ で、連鎖の平均絶滅時間（漸化式による厳密な値）と Fokker–Planck 近似の平均初到達時刻（積分公式の数値積分）を直接比べると、$R_0=2$ で比は $1.42$（$N=100$）、$4.82$（$N=400$）、$642$（$N=1600$）、$R_0=5$ で $5.1\times10^3$（$N=100$）、$1.6\times10^{15}$（$N=400$）となり、$e^{N\Delta S}$ に $N$ によらない定数（それぞれ約 $0.94$、$0.75$）を掛けたものとよく一致した。また厳密な平均絶滅時間は $\frac{R_0}{(R_0-1)^2}\sqrt{\frac{2\pi}N}\,e^{NS_{\mathrm{exact}}}$ と、$N=1600$ で相対誤差 $0.3\%$ 以内で一致した（前因子の公式の文献との照合は要確認）。Fokker–Planck 近似が絶滅時間を指数的に誤ることは Doering–Sargsyan–Sander（2005）が厳密解と比較して示しており、双安定系については Hänggi ら（1984）に遡る。

**双安定な自己活性化遺伝子** $\lambda(x)=0.1+\frac{2x^2}{1+x^2}$、$\mu(x)=x$（不動点 $x_L=0.137$、$x_U=0.5$、$x_H=1.463$）。

| 遷移 | $V_{\mathrm{exact}}$ | $V_{\mathrm{CLE}}$ | 差 |
|---|---|---|---|
| $x_L\to x_U$ | 0.030560 | 0.030529 | $3.2\times10^{-5}$ |
| $x_H\to x_U$ | 0.062983 | 0.062947 | $3.6\times10^{-5}$ |

このパラメータでは経路に沿って $\lvert u\rvert$ が小さく、CLE の誤差は指数で $0.1\%$、$N=800$ でも遷移時間の比は $1.026$ にとどまる（連鎖の厳密な平均初到達時刻と直接比較して確認）。**「拡散近似は稀事象で必ず大きく誤る」わけではなく、誤差は $\int u^3dy$ で定量的に評価できる。** 絶滅（$x\to0$ で $\lambda/\mu\to R_0$）のように不均衡が大きい経路で破綻が顕著になる。

### 8.5 遺伝子発現への注意

- **バースト的な産生。** バーストが速度 $N\alpha(x)$ で起こり、1回のサイズが分布 $G$（積率母関数 $M_G$）に従うとき $H(x,p)=\alpha(x)(M_G(p)-1)+\delta x(e^{-p}-1)$。平均 $B$ の幾何分布なら $M_G(p)=1/(1-B(e^p-1))$ で、非自明な根は $e^p=\frac{\delta x(1+B)}{B(\alpha(x)+\delta x)}$。$\alpha$ が定数のとき、これは厳密な定常分布（負の二項分布）の対数の微分と一致する（手計算で確認）。高発現側の裾の傾きは $p\to\log\frac{1+B}B$ であるのに対し、CLE では $p_{\mathrm{CLE}}\to2$ となり、$B$ が大きいと CLE は高発現へのゆらぎの確率を極端に過小評価する。$\alpha$ が定数のとき、平均より低発現側では、誤差の向きは命題 8.3 と同じ（CLE は障壁を過小評価する）。**高発現側では、$B\ge1/(e^2-1)\approx0.157$ なら向きが命題 8.3 と逆になる。** $B$ がこれより小さいと、平均の近くでは逆向きだが、十分遠い裾では $\log\frac{1+B}B>2$ なので同じ向きに戻る。このように、ジャンプの大きさが1でない系には命題 8.3 を使えない。
- **プロモーターの切り替えが遅い場合。** 転写バーストの主因であるプロモーター状態の切り替えは、$N\to\infty$ で速くなるとは限らない。切り替えが分子数の変化と同程度に遅ければ、極限は区分的決定論的 Markov 過程で、小さいパラメータは切り替えの速さの逆数になり、Hamiltonian は行列の主固有値として与えられる【引用：Kifer、Faggionato–Gabrielli–Ribezzi Crivellari、Bressloff–Newby らの研究。書誌は要確認】。どのノイズ源が小さいと見なせるかで、地形の定義そのものが変わる。

## 9. 生物学的含意：Waddington 地形の定式化

### 9.1 3つの候補

| 候補 | 定義 | 長所 | 限界 |
|---|---|---|---|
| (a) 定常分布の地形 | $\phi_\varepsilon=-\varepsilon\log p_{ss}$ | 定常分布があれば必ず定義できる。スナップショットデータから推定できる | 力学を決めない。座標変換で変わる。障壁から遷移率は読めない（5.7節） |
| (b) 準ポテンシャル | $V(x_0,x)$、大域的には $W$ | 力学 $(b,a)$ から内在的に決まる。Lyapunov 関数。遷移率の指数を与える | $\varepsilon\to0$ の量。基準のアトラクターに依存。非滑らか。高次元で計算困難 |
| (c) 勾配＋回転の分解 | $b=-\frac12a\nabla V+\ell$、$\ell\cdot\nabla V=0$ | 「地形」と「流れ」を分離し、不可逆性を定量化する | 分解の取り方が複数ある。$\ell$ まで含めないと力学を再現しない |

**(a) の限界の内訳**

- **力学を決めない。** 同じ $p_{ss}$ をもつ力学は無数にある（5.4節の例: $c$ の値によらず $p_{ss}\propto e^{-2U/\varepsilon}$）。確率流 $J_{ss}$ はスナップショットからは見えない。
- **座標に依存する。** 密度は変数変換 $y=g(x)$ で Jacobian を伴って変換されるので $-\log p_Y=-\log p_X+\log\lvert\det Dg\rvert$。発現量を対数変換するかどうかで、峰の数と位置が変わりうる。準ポテンシャルは（$a$ を反変テンソルとして変換すれば）スカラーとして不変である。
- **有限ノイズの効果。** 状態依存ノイズがあると、$p_{ss}$ の極大点は決定論的な安定点と一致しない（9.4節）。
- **定常性の仮定。** 発生は非定常な過程であり、細胞の増殖・死があると集団の分布は1細胞系譜の分布と異なる。

**(c) についての注意** 分解には少なくとも3種類があり、混同されやすい。(i) 小ノイズ極限の直交分解（定理 5.2）。(ii) 有限ノイズでの厳密な分解 $b=-\frac12a\nabla\phi_\varepsilon+\frac\varepsilon2\nabla\cdot a+J_{ss}/p_{ss}$（Wang らの「ポテンシャル＋流束」の地形。流束項は発散が0だが勾配と直交しない）。(iii) Helmholtz 分解 $b=-\nabla U_H+(\text{発散0の場})$。(iii) の $U_H$ は一般に Lyapunov 関数にならず、境界条件に依存し、ノイズの構造 $a$ を反映しないので、地形の定義としては不適切である。(i) と (ii) は $\varepsilon\to0$ でつながる（Zhou ら 2012、Zhou–Li 2016）。

### 9.2 「地形」の比喩で正しいことと誤りうること

- 正しい: 決定論的な運動は $V$ を下る（定理 5.2）。谷底がアトラクター（細胞型）、峠が遷移状態に当たる。
- 誤りうる: 「球は最急降下方向に転がる」。実際には $\ell$ による回転成分がある。
- 誤りうる: 「分化の逆をたどればリプログラミングになる」。非勾配系では脱出経路は緩和経路の逆ではない（5.4節）。
- 誤りうる: 「地形は1つ」。$V(x_0,\cdot)$ は基準に依存し、大域的な $W$ は尾根で折れている。ノイズの構造 $a$ を変えると、$b$ が同じでも地形は変わる。
- 誤りうる: 「障壁が高いほど遷移は遅い」。指数については正しいが、前因子（幅、$\nabla\cdot\ell$）と $\varepsilon$ の実効的な大きさに依存する。細胞内の分子数は多くないので、$\varepsilon\to0$ の漸近が定量的に使える保証はない。

### 9.3 細胞運命転換率の推定

- **理論から。** $k\simeq C\,e^{-\bar V/\varepsilon}$。指数は gMAM、前因子は稀事象サンプリングで求める。$\frac{\partial\log k}{\partial\log\varepsilon}=\bar V/\varepsilon$ なので、ノイズ強度の推定誤差が指数的に効く。$\bar V/\varepsilon=10$ なら、$\varepsilon$ の10%の誤差が $k$ を約 $e^{1}\approx2.7$ 倍変える。モデルから遷移率の絶対値を予測するのは難しく、比や傾向の予測のほうが頑健である。
- **データから。** 遷移時刻が観測できる時系列・系譜データでは、準安定性のもとで遷移時刻はほぼ指数分布（定理 4.3）なので、$\hat k=(\text{遷移数})/(\text{総観測時間})$ が最尤推定量であり、観測打ち切りを含めて生存時間解析（SV1, SV2）の枠組みがそのまま使える。ハザードが一定でないなら、状態の定義か時間スケール分離を疑う（4.2節）。
- **スナップショットデータの限界。** 定常分布からわかるのは占有確率の比（2状態なら $k_{12}/k_{21}$）までで、遷移率の絶対値は時間の情報なしには識別できない。これは MB6・PR9 の逆問題で扱う識別可能性の典型例である。

### 9.4 状態依存ノイズの影響

- **安定性の順位が入れ替わる。** 1次元では $V(x_0,x)=-2\int_{x_0}^xb/a\,dy$ なので、$b$ が同じでも $a(x)$ によって障壁が変わる。極小点の位置（$b=0$）は変わらないが、どちらの状態が安定か（$W$ の大小）は $a$ に依存する。発現量に依存する内因性ノイズをもつ GRN では、決定論的モデルだけからは相対的な安定性を判定できない。
- **$p_{ss}$ の極大点がずれる。** 1次元の Itô 型では $p_{ss}=\frac Ca\exp\bigl(\frac2\varepsilon\int\frac ba\,dy\bigr)$（SymPy で確認）で、極大点は $b-\frac\varepsilon2a'=0$ の解であり、$b=0$ の解ではない。ノイズが大きいと、決定論的には単安定な系が二峰性を示すこと（ノイズ誘起転移）も、その逆もある。「$p_{ss}$ の峰＝アトラクター」という同一視は $\varepsilon\to0$ でしか正しくない。
- **Itô か Stratonovich か。** 解釈の違いは $O(\varepsilon)$ のドリフトで、準ポテンシャルは変えないが $p_{ss}$ の前因子と極大点を変える。CME から導いた CLE は Itô 型で意味が確定している。現象論的にノイズを加えたモデルでは、解釈を明示しなければ $p_{ss}$ は定まらない。
- **ノイズが Gauss 型でない場合。** 内因性ノイズは本来ジャンプ過程であり、8節のとおり、地形は CLE ではなく CME の Hamiltonian から定義すべきである。

## 10. 検証状況

検算スクリプトは3本で、`00_学習管理/総合強化計画/検算スクリプト/ldp/` に置いた（`check1_symbolic.py`、`check2_kramers1d.py`、`check3_birthdeath.py`）。

### 10.1 検算した主張

| 主張 | 節 | 方法 | 結果 |
|---|---|---|---|
| $L$ と $H$ の Legendre 双対（2次元、一般の対称正定値 $a$） | 3.3 | SymPy | 一致 |
| $H=\varepsilon e^{-px/\varepsilon}L_\varepsilon e^{px/\varepsilon}$（1次元、$b,a$ は $x$ の関数） | 3.3 | SymPy | 一致 |
| 平方完成の恒等式と $H(x,\nabla\Phi)=0$（2次元、一般の $a$） | 5.2, 5.3 | SymPy | 差は0 |
| 1次元で $p=\frac Cae^{-V/\varepsilon}$、$V=-2\int b/a$ が定常 FP 方程式と HJ 方程式をみたす（$b=x-x^3$、$a=1+x^2$） | 4.3, 9.4 | SymPy | 残差0 |
| $b=-(I+cJ)\nabla U$ で $e^{-2U/\varepsilon}$ が厳密な定常密度、$\ell\cdot\nabla V=0$、$\nabla\cdot\ell=0$、$J_{ss}=\ell p$ | 5.4 | SymPy | 一致 |
| 線形系の $V=\frac12x^{\mathsf T}\Sigma^{-1}x$ が HJ 方程式をみたす（非正規な $B$、非対角な $a$ の具体例） | 5.4 | SymPy | 一致 |
| WKB 展開の $O(\varepsilon^{-1})$ と $O(\varepsilon^0)$（2次元、$a=I$、一般の $b,V,K$） | 5.5 | SymPy | 一致 |
| 幾何的作用（速さについての最小化） | 7.1 | SymPy | 一致 |
| Kramers 公式、因子2、補正係数 $\frac34$、$\lambda_1\approx2/E\tau$、指数分布性 | 6.2, 6.4, 6.6 | 数値積分、差分固有値、Euler–Maruyama法 | 6.6節の表 |
| SIS の $S_{\mathrm{exact}}$、$S_{\mathrm{CLE}}$ の閉形式と級数 | 8.4 | SymPy | 一致 |
| 出生死滅過程の HJ 方程式の根、$\log(\mu/\lambda)=2\operatorname{artanh}u$ | 8.3 | SymPy | 一致 |
| CLE による絶滅時間・遷移時間の誤差が $e^{N\Delta S}$ に比例 | 8.4 | 連鎖の厳密な平均初到達時刻と FP の積分公式の比較 | 8.4節 |
| $V(-1,x)$ の区分的表示、巡回的な3状態の $W$、バースト産生の $H$ と負の二項分布の整合 | 4.3, 5.7, 8.5 | 手計算のみ | — |

### 10.2 未検証・要確認の主張

- 【引用】とした定理すべての精密な仮定と定理番号（Dembo–Zeitouni 定理 5.2.3、5.6.7、5.7.11、Freidlin–Wentzell 第4章・第6章）。原典での照合が必要である。
- 局所 Lipschitz なドリフトへの Freidlin–Wentzell 理論の拡張の条件（3.1節）。
- 特性境界（吸引域そのもの）からの脱出で指数が保たれるための条件（4.2節）。
- 「道に沿った $U$ の登りの総量」による一般公式の上界（4.3節、構成の概略のみ）。
- 時間反転過程のドリフトの小ノイズ極限（5.4節、形式的）。定常分布の近傍確率の漸近の仮定（5.5節）。
- Maier–Stein モデルで $\alpha>\alpha_c$ のときに現れる火線の構造（5.6節。臨界値 $\alpha_c=4$ は査読と第三者検証で確認済み）。
- Eyring–Kramers 公式の誤差項の次数、小固有値の定理の一般性の仮定（6.3節、6.4節）。
- Bouchet–Reygner の公式の正確な形と符号、非可逆系の厳密な結果の適用範囲（6.5節）。
- 多次元の Eyring–Kramers 公式の数値検証は、有限ノイズの補正が大きく、極限値を確定するには至っていない（6.6節）。
- AMS の不偏性の条件（7.4節）。TPT の反応率の式（7.3節）は、可逆な場合を査読で、不可逆な場合を第三者検証で、数値でも確かめた。
- ジャンプ過程の LDP の条件、SIS の平均絶滅時間の前因子の公式と文献の照合、区分的決定論的 Markov 過程の大偏差の文献（8節）。バースト産生の Hamiltonian は執筆時には手計算だけで導き、査読で検算した。
- 8.5節で挙げた区分的決定論的 Markov 過程の文献の書誌。12節で「要確認」としていた書誌は Crossref で確認して補った。

## 11. 後続モデルへの指示

### 11.1 参考書の章への展開

このノートは1章には収まらない。次のように分けることを勧める。

| 配置先 | 章の案 | このノートの対応節 |
|---|---|---|
| PR5 | 大偏差原理（一般論、Cramér、縮約原理、Varadhan） | 1 |
| PR5 | Schilder の定理と Freidlin–Wentzell 理論 | 2, 3 |
| PR5 | 準ポテンシャルと脱出問題 | 4, 5 |
| PR6 | 準安定性：Eyring–Kramers 公式、容量、小固有値 | 6.3, 6.4 |
| PH7 | Kramers 問題（1次元の完全な導出、低減衰領域、Arrhenius 則） | 6.1, 6.2, 6.6 |
| MB2 | 化学マスター方程式の大偏差と拡散近似の限界 | 8 |
| MB3 | 地形の数学的定式化と細胞運命転換 | 5.7, 9 |
| SIM | 稀事象の計算（gMAM、string method、FFS、AMS） | 7 |

PR5 の章では、Girsanov の定理の直後に Schilder の下界の証明を置くと、測度変換の動機づけになる。PH7 では、このノートで省いた低減衰領域（Kramers の turnover、エネルギー拡散領域）を Hänggi–Talkner–Borkovec（1990）に基づいて補う。

### 11.2 追加すべき演習（難易度つき）

1. （易）正規分布、Bernoulli 分布、Poisson 分布、指数分布の $\Lambda^*$ を求める。
2. （易）規約Aと規約Bの対応表を、$\varepsilon_A=2\varepsilon_B$ から自分で導く。
3. （中）Ornstein–Uhlenbeck 過程 $dX=-\theta X\,dt+\sqrt\varepsilon\,dW$ で、$V(0,x)=\theta x^2$ を (i) 定理 4.4、(ii) 定常分布、(iii) Euler–Lagrange 方程式を解いて $T\to\infty$ とする、の3通りで求める。
4. （中）1次元で $a(x)$ が状態依存のとき $V=-2\int b/a$ を定理 5.3 から導き、$b=x-x^3$ で $a=1$ と $a=1+x^2$ の障壁を比べる。
5. （中）線形系で Lyapunov 方程式と Riccati 方程式の関係を確かめ、$B$ が正規でない例で $\ell$ を計算する。
6. （中）定理 6.1 の公式から $c=z$ の場合の因子 $\frac12$ を導く。
7. （難）$U=x^4/4-x^2/2$ の補正係数 $\frac34$ を Laplace 展開で導く。
8. （難）定理 5.3 の証明で、LaSalle の不変性原理を使う部分を詳細に書く。
9. （中）出生死滅過程で命題 8.3 を示し、自分で選んだ $\lambda,\mu$ で $\Delta S$ を計算する。
10. （難）幾何分布のバーストをもつ産生・分解モデルで、$H$ の根と負の二項分布の整合を確かめる（8.5節）。
11. （難）3つのアトラクターをもつ系で、有向全域木の公式から $W(K_i)$ を計算し、勾配系なら $W=2U$ に一致することを確かめる。
12. （中）反例を作る: $-\log p_{ss}$ の峰の数が変数変換 $y=\log x$ で変わる分布（対数正規分布とガンマ分布で調べる）。

### 11.3 追加すべき数値実験

- 6.6節の再現と、$\varepsilon$ を変えた Arrhenius プロット（$\log E\tau$ 対 $1/\varepsilon$。傾きが $2\Delta U$、切片が前因子）。
- 多次元の Eyring–Kramers 公式の精密な検証。模擬ではなく、境界値問題 $LT=-1$ を2次元で差分法により解くか、AMS で小さい $\varepsilon$ まで下げる。
- Maier–Stein モデルで gMAM を実装し、$\alpha$ を変えて最適経路の分岐を見る。同じ系で string method を誤用した場合との差を示す。
- 5.4節の例 $b=-(I+cJ)\nabla U$ で、脱出経路と緩和経路の経験的な分布（遷移経路の密度）を比べる。
- SIS と双安定スイッチで、Gillespie 法、CLE、厳密な漸化式の遷移時間を比較する（8.4節の再現）。FFS を Gillespie 法に適用する。
- トグルスイッチ（2遺伝子）で、$-\log p_{ss}$、CLE の準ポテンシャル、CME の準ポテンシャルを同じ図に描く。

### 11.4 執筆上の注意

- 冒頭で規約を固定し、規約Bの文献の式を引くときは必ず換算する。係数 $\frac12$ と $\frac14$、$2U$ と $U$ の取り違えが最も起こりやすい誤りである。
- 「$\asymp$」（指数の一致）と「$\simeq$」（前因子まで一致）を区別して使う。
- 準ポテンシャルを「エネルギー」と呼ばない。熱平衡系でなければ自由エネルギーとしての意味はない。
- 【引用】の定理は、10.2節の項目を原典で確認してから本文に入れる。確認できないものは「要確認」を残す。
- $V$ が滑らかであるかのように書かない。$\nabla V$ を使う式には「微分可能な点で」と付ける。
- 図（二重井戸の $V(-1,x)$、脱出経路と緩和経路、SIS の $p_{\mathrm{exact}}$ と $p_{\mathrm{CLE}}$）を入れる。
- 既存ノート「フォッカープランク方程式調査_1021」はドリフトを $a$、拡散を $b^2$ と書いている。本ノートの $(b,\sigma,a=\sigma\sigma^{\mathsf T})$ と文字が入れ替わっているので、相互参照するときは対応を注記する。

## 12. 参考文献

執筆時に「要確認」とした6件は、Crossref の登録情報と照合して巻・ページを補った。残りの項目は照合していない。

**教科書・モノグラフ**

- A. Dembo, O. Zeitouni, *Large Deviations Techniques and Applications*, 2nd ed., Springer, 1998.
- M. I. Freidlin, A. D. Wentzell, *Random Perturbations of Dynamical Systems*, 3rd ed., Springer, 2012.
- S. R. S. Varadhan, *Large Deviations and Applications*, SIAM, 1984.
- F. den Hollander, *Large Deviations*, American Mathematical Society, 2000.
- E. Olivieri, M. E. Vares, *Large Deviations and Metastability*, Cambridge University Press, 2005.
- A. Bovier, F. den Hollander, *Metastability: A Potential-Theoretic Approach*, Springer, 2015.
- A. Shwartz, A. Weiss, *Large Deviations for Performance Analysis*, Chapman & Hall, 1995.
- J. Feng, T. G. Kurtz, *Large Deviations for Stochastic Processes*, American Mathematical Society, 2006.
- P. Dupuis, R. S. Ellis, *A Weak Convergence Approach to the Theory of Large Deviations*, Wiley, 1997.
- A. Budhiraja, P. Dupuis, *Analysis and Approximation of Rare Events*, Springer, 2019.

**遷移率・準安定性**

- H. A. Kramers, Brownian motion in a field of force and the diffusion model of chemical reactions, *Physica* 7 (1940) 284–304.
- P. Hänggi, P. Talkner, M. Borkovec, Reaction-rate theory: fifty years after Kramers, *Rev. Mod. Phys.* 62 (1990) 251–341.
- N. Berglund, Kramers' law: Validity, derivations and generalisations, *Markov Process. Related Fields* 19 (2013) 459–490.
- A. Bovier, M. Eckhoff, V. Gayrard, M. Klein, Metastability in reversible diffusion processes I: Sharp asymptotics for capacities and exit times, *J. Eur. Math. Soc.* 6 (2004) 399–424.
- A. Bovier, V. Gayrard, M. Klein, Metastability in reversible diffusion processes II: Precise asymptotics for small eigenvalues, *J. Eur. Math. Soc.* 7 (2005) 69–99.
- B. Helffer, M. Klein, F. Nier, Quantitative analysis of metastability in reversible diffusion processes via a Witten complex approach, *Mat. Contemp.* 26 (2004) 41–85.
- M. V. Day, On the exponential exit law in the small parameter exit problem, *Stochastics* 8 (1983) 297–323.
- R. S. Maier, D. L. Stein, Escape problem for irreversible systems, *Phys. Rev. E* 48 (1993) 931–938.
- R. S. Maier, D. L. Stein, A scaling theory of bifurcations in the symmetric weak-noise escape problem, *J. Stat. Phys.* 83 (1996) 291–357.
- F. Bouchet, J. Reygner, Generalisation of the Eyring–Kramers transition rate formula to irreversible diffusion processes, *Ann. Henri Poincaré* 17 (2016) 3499–3532.
- C. Landim, M. Mariani, I. Seo, Dirichlet's and Thomson's principles for non-selfadjoint elliptic operators with application to non-reversible metastable diffusion processes, *Arch. Ration. Mech. Anal.* 231 (2019) 887–938.
- D. Le Peutrec, L. Michel, Sharp spectral asymptotics for nonreversible metastable diffusion processes, *Probab. Math. Phys.* 1 (2020) 3–53.

**計算手法**

- W. E, W. Ren, E. Vanden-Eijnden, String method for the study of rare events, *Phys. Rev. B* 66 (2002) 052301.
- M. Heymann, E. Vanden-Eijnden, The geometric minimum action method: A least action principle on the space of curves, *Comm. Pure Appl. Math.* 61 (2008) 1052–1117.
- W. E, E. Vanden-Eijnden, Towards a theory of transition paths, *J. Stat. Phys.* 123 (2006) 503–523.
- W. E, E. Vanden-Eijnden, Transition-path theory and path-finding algorithms for the study of rare events, *Annu. Rev. Phys. Chem.* 61 (2010) 391–420.
- M. K. Cameron, Finding the quasipotential for nongradient SDEs, *Physica D* 241 (2012) 1532–1550.
- E. Vanden-Eijnden, J. Weare, Rare event simulation of small noise diffusions, *Comm. Pure Appl. Math.* 65 (2012) 1770–1803.
- P. Dupuis, H. Wang, Importance sampling, large deviations, and differential games, *Stoch. Stoch. Rep.* 76 (2004) 481–508.
- R. J. Allen, P. B. Warren, P. R. ten Wolde, Sampling rare switching events in biochemical networks, *Phys. Rev. Lett.* 94 (2005) 018104.
- F. Cérou, A. Guyader, Adaptive multilevel splitting for rare event analysis, *Stoch. Anal. Appl.* 25 (2007) 417–443.
- C.-E. Bréhier, M. Gazeau, L. Goudenège, T. Lelièvre, M. Rousset, Unbiasedness of some generalized adaptive multilevel splitting algorithms, *Ann. Appl. Probab.* 26 (2016) 3559–3601.

**ジャンプ過程・集団の確率モデル**

- C. R. Doering, K. V. Sargsyan, L. M. Sander, Extinction times for birth-death processes: Exact results, continuum asymptotics, and the failure of the Fokker–Planck approximation, *Multiscale Model. Simul.* 3 (2005) 283–299.
- P. Hänggi, H. Grabert, P. Talkner, H. Thomas, Bistable systems: Master equation versus Fokker–Planck modeling, *Phys. Rev. A* 29 (1984) 371–378.
- M. Assaf, B. Meerson, WKB theory of large deviations in stochastic populations, *J. Phys. A* 50 (2017) 263001.
- A. Agazzi, A. Dembo, J.-P. Eckmann, Large deviations theory for Markov jump models of chemical reaction networks, *Ann. Appl. Probab.* 28 (2018) 1821–1855.

**地形・細胞運命**

- E. Aurell, K. Sneppen, Epigenetics as a first exit problem, *Phys. Rev. Lett.* 88 (2002) 048101.
- P. Ao, Potential in stochastic differential equations: novel construction, *J. Phys. A* 37 (2004) L25–L30.
- J. Wang, L. Xu, E. Wang, Potential landscape and flux framework of nonequilibrium networks: Robustness, dissipation, and coherence of biochemical oscillations, *Proc. Natl. Acad. Sci. USA* 105 (2008) 12271–12276.
- J. Wang, K. Zhang, L. Xu, E. Wang, Quantifying the Waddington landscape and biological paths for development and differentiation, *Proc. Natl. Acad. Sci. USA* 108 (2011) 8257–8262.
- J. X. Zhou, M. D. S. Aliyu, E. Aurell, S. Huang, Quasi-potential landscape in complex multi-stable systems, *J. R. Soc. Interface* 9 (2012) 3539–3553.
- P. Zhou, T. Li, Construction of the landscape for multi-stable systems: Potential landscape, quasi-potential, A-type integral and beyond, *J. Chem. Phys.* 144 (2016) 094109.
- H. Touchette, The large deviation approach to statistical mechanics, *Phys. Rep.* 478 (2009) 1–69.
