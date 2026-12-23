---
tags:
  - 確率微分方程式
  - Fokker–Planck方程式
  - 拡散過程
  - 境界分類
  - 定常分布
  - 初到達時刻
source: AI作成（Claude Fable 5.2）
created: 2026-12-23
updated: 2026-12-23
---

# 代表的SDEカタログ

> [!note] このノートの状態
> 全節を執筆済み。公式・係数のうち検算したものと未検証のものは §8「検証状況」に分けて列挙した。【引用】とした主張と「要確認」を付した書誌は、参考書の章に展開する前に原典で確認すること。

## 0. このノートの位置づけと読み方

このノートは、PR4（Itô解析とSDE基礎）・PR5（SDEの確率論）・PR6（Fokker–Planck方程式）・PR9（統計的推測）と、PH7（確率物理学）・MB2（確率的数理生物学）・SV4（初到達時刻モデル）から共通に参照する「具体例の基準点」である。一般論の定理は、手で最後まで計算できる例を十数個もっていて初めて使える。逆に、例だけを暗記すると「OUで成り立つことが一般に成り立つ」と誤解する。そこで各SDEを同じ項目で並べ、**どの性質がそのSDEに固有で、どの性質が一般論から出るか**を見分けられるようにした。

並べる順序は「解ける理由」の順である。線形・Gauss型（§2、積分因子で解ける）→ 変数変換で線形や2乗Bessel過程に帰着するもの（§3）→ 有界区間で境界分類が本質になるもの（§4）→ 明示解は一部しかなく定性的結論がモデルの形に依存するもの（§5）→ 物理的構造（勾配・Hamilton・散逸）が定常分布を決めるもの（§6）。後ろへ行くほど §1 の道具（境界分類、Lyapunov関数、可逆性）への依存が増える。

**主張のラベル**

- 【証明】このノートの中で厳密に示した（または既出の定理へ機械的に代入しただけの）主張。
- 【形式的導出】物理的・発見的議論。厳密化に必要な条件を付記する。
- 【引用】文献の定理。証明は書かない。

**記法**　SDEは $dX_t = b(X_t)\,dt + \sigma(X_t)\,dW_t$（Itô型）、$a=\sigma\sigma^{\top}$（1次元では $a=\sigma^2$）。Stratonovich型は $\circ\,dW$。既存ノート「フォッカープランク方程式調査_1021」はドリフトを $a(x,t)$、拡散を $b^2(x,t)$ と書いている。対応は **旧 $a$ ↔ 新 $b$、旧 $b^2$ ↔ 新 $a=\sigma^2$** である。各SDEに固有のパラメータ（$\kappa,\theta,\mu,r,K$ など）は節ごとに定義し直す。$\theta$ は §2・§3 では平均回帰水準、§4 では突然変異率パラメータ $\theta_1,\theta_2$ に使うので注意する。

**各項目の読み方**　「存在と一意性」は §1.2 の定理 (E1)〜(E4) のどれを使うかを示す。「境界」は §1.3 の Feller の分類で述べる。「遷移密度」「初到達時刻」は、閉形式がない場合は「閉形式なし」と明記する。「定常分布」は存在条件つきで述べ、存在しない場合は「存在しない」と書く。

## 1. 共通の道具

### 1.1 生成作用素・Fokker–Planck方程式・確率流（1次元）

$$
Lf = b f' + \tfrac12 a f'', \qquad \partial_t p = L^{*}p = -\partial_y (b p) + \tfrac12 \partial_y^2 (a p), \qquad J = b p - \tfrac12 \partial_y (a p).
$$

FP方程式は連続の式 $\partial_t p + \partial_y J = 0$ である。定常状態では $J$ は定数で、区間の両端で確率の出入りがなければ $J \equiv 0$。これを解くと

$$
p_s(x) \propto \frac{1}{a(x)} \exp\!\left( \int^{x} \frac{2 b(y)}{a(y)}\,dy \right)
$$

となる【証明：$J=0$ は $(a p)' = (2b/a)(a p)$ という1階線形ODE】。これが正規化できるかどうか、また境界で本当に流れがないかどうかは別問題で、§1.3・§1.4 で判定する。**この式を書けることと定常分布が存在することは同値ではない。**

### 1.2 存在と一意性の定理

以下、係数は時間によらないとする。

- **(E1) 大域Lipschitz【引用：Itô】**　$|b(x)-b(y)| + |\sigma(x)-\sigma(y)| \le K|x-y|$ ならば、任意の初期値に対し強解が存在し、道ごとの一意性が成り立つ。爆発しない。
- **(E2) 局所Lipschitz＋Lyapunov関数【引用：Khasminskii】**　$b,\sigma$ が局所Lipschitzなら、爆発時刻 $\zeta$ までの強解が一意に存在する。さらに $C^2$ 関数 $V\ge 0$ で、状態空間の「果て」（無限遠および到達してはならない境界）で $V\to\infty$ となり、ある定数 $c$ で $LV \le c(1+V)$ を満たすものがあれば $\zeta=\infty$ a.s.
- **(E3) Yamada–Watanabe（1次元）【引用】**　$|\sigma(x)-\sigma(y)| \le h(|x-y|)$、$h$ は狭義単調増加、$h(0)=0$、$\int_{0+} h(u)^{-2}\,du = \infty$（例：$h(u)=C\sqrt{u}$、すなわち1/2-Hölder連続）で、$b$ がLipschitz（より一般には凹な連続度 $\kappa$ で $\int_{0+} du/\kappa(u)=\infty$）ならば、道ごとの一意性が成り立つ。係数が連続で線形増大なら弱解は存在し（Skorokhod）、「弱解の存在＋道ごとの一意性 ⇒ 強解の存在と法則の一意性」（Yamada–Watanabeの定理）により一意な強解を得る。条件が局所的にしか成り立たない場合（$b$ が局所Lipschitz）は、コンパクト集合からの脱出時刻で局所化して、爆発時刻までの一意性を得る。
- **(E4) 片側Lipschitz（単調性）条件【引用：Krylov；Prévôt–Röckner】**　$b,\sigma$ は連続とする。局所的に $\langle x-y, b(x)-b(y)\rangle + \tfrac12\|\sigma(x)-\sigma(y)\|^2 \le K_R |x-y|^2$（$|x|,|y|\le R$）、かつ $\langle x, b(x)\rangle + \tfrac12\|\sigma(x)\|^2 \le K(1+|x|^2)$ ならば、大域的な強解が一意に存在する。$b(x) = x - x^3$ のように超線形に増大するが「内向き」のドリフトを扱える。

**反例（定理の仮定は外せない）**

- Tanakaの方程式 $dX = \operatorname{sgn}(X)\,dW$：弱解は存在し法則は一意（解はBrown運動）だが、強解は存在せず、道ごとの一意性も成り立たない【引用】。「弱解」と「強解」が本当に違う概念であることを示す。
- $dX = |X|^{\alpha}\,dW$、$0<\alpha<1/2$、$X_0=0$：$X\equiv 0$ 以外にも解があり、法則の一意性すら破れる【引用：Girsanov】。(E3) の指数 $1/2$ が限界であることを示す。
- $dX = X^2\,dt$（ノイズなし）は有限時間で爆発する。ノイズを加えても一般には爆発は防げない。局所Lipschitzだけでは大域解は保証されない。

### 1.3 尺度関数・速度測度・Fellerの境界分類（1次元）

区間 $I=(l,r)$ 上で $a>0$ とする。基準点 $c\in I$ を固定し

$$
s(x) = \exp\!\left(-\int_c^x \frac{2b(y)}{a(y)}\,dy\right), \qquad S(x) = \int_c^x s(y)\,dy, \qquad m(x) = \frac{2}{a(x)\,s(x)}
$$

を尺度密度・尺度関数・速度密度と呼ぶ（$m$ の定数倍の規約は文献により異なる）。このとき

$$
Lf = \frac{1}{m}\,\frac{d}{dx}\!\left(\frac{f'}{s}\right)
$$

【証明：$s'/s = -2b/a$ を使って右辺を展開すると $\tfrac12 a f'' + b f'$】。したがって $LS=0$ で、$S(X_t)$ は局所マルチンゲールである。$l<\alpha<x<\beta<r$ に対し

$$
P_x(\tau_\alpha < \tau_\beta) = \frac{S(\beta)-S(x)}{S(\beta)-S(\alpha)}
$$

【証明：$S(X_{t\wedge\tau_\alpha\wedge\tau_\beta})$ は有界マルチンゲールなので任意停止定理】。また §1.1 の $p_s$ は $m$ に比例する。

境界 $l$ について次の2つの量を定義する（$r$ も同様）。

$$
\Sigma(l) = \int_l^c \left(\int_l^{\xi} s(\eta)\,d\eta\right) m(\xi)\,d\xi = \int_l^c s(\eta)\left(\int_\eta^c m(\xi)\,d\xi\right)d\eta, \qquad
N(l) = \int_l^c \left(\int_l^{\xi} m(\eta)\,d\eta\right) s(\xi)\,d\xi .
$$

| $\Sigma(l)$ | $N(l)$ | 分類 | 内部から有限時間で到達 | 境界から内部へ出発 | 境界条件 |
|---|---|---|---|---|---|
| 有限 | 有限 | 正則 (regular) | する | できる | 必要（反射・吸収など） |
| 有限 | 無限 | 流出 (exit) | する | できない | 不要（自動的に吸収） |
| 無限 | 有限 | 流入 (entrance) | しない | できる | 不要 |
| 無限 | 無限 | 自然 (natural) | しない | できない | 不要 |

【引用：Feller；Karlin–Taylor 第15章】。**Fellerの爆発判定**【引用：Karatzas–Shreve §5.5】は「$I$ からの脱出時刻が a.s. で無限 $\iff$ $\Sigma(l)=\Sigma(r)=\infty$」である。

注意点が2つある。

1. 係数が境界まで込めて定義され (E3) で道ごとの一意性が成り立つSDE（CIR、2乗Bessel、Wright–Fisher）では、正則境界での挙動はSDE自身が決めており、それは**瞬間反射**である。「吸収」は到達時刻で過程を止めた別の過程であり、SDEの解としては到達時刻までしか一致しない。FP方程式を解くときは、どちらの過程の密度を求めているのかを境界条件で指定しなければならない。
2. 拡散係数が境界で $0$ になる場合、密度が境界で発散することがあり、吸収条件を素朴に「$p=0$」とは書けない。反射は $J=0$ で、吸収は尺度・速度測度の言葉（あるいは生成作用素の定義域）で述べるのが安全である。

### 1.4 再帰性と定常分布（1次元）

【引用】$S(l+)=-\infty$ かつ $S(r-)=+\infty$ なら過程は再帰的で、さらに $M=\int_l^r m\,dx<\infty$ なら正再帰的である。このとき定常分布は一意で密度は $m/M$、任意の初期値から $X_t$ の法則は定常分布へ収束し、$\pi$-可積分な $f$ について時間平均 $\frac1T\int_0^T f(X_t)\,dt$ は $\int f\,d\pi$ に概収束する。瞬間反射する正則境界をもつ場合も、もう一方の端が同じく反射するか、そこで $S$ が発散していて、$M<\infty$ なら、同じ式が定常密度を与える。$M=\infty$ なら、反射境界の有無によらず $I$ 上に定常分布は存在しない。反射しない端で $S$ が有限の場合（過渡的、またはその境界に吸引される）も、$I$ 上に定常分布は存在しない。

区間上の1次元拡散で両端に流れがなければ定常状態で $J\equiv 0$ なので、定常過程は常に可逆（$L$ は $L^2(m)$ で対称）である。非可逆な定常状態は、円周上の拡散か2次元以上で初めて現れる。

### 1.5 モーメント方程式と線形SDEの一般解

$f\in C^2$ に対し $f(X_t)-f(X_0)-\int_0^t Lf(X_s)\,ds$ は局所マルチンゲールである（Itôの公式）。これが真のマルチンゲールなら（たとえば $E\int_0^t |\sigma f'|^2(X_s)\,ds<\infty$）、$\frac{d}{dt}E[f(X_t)] = E[Lf(X_t)]$。$b$ が1次式で $a$ が2次以下の多項式なら、$n$ 次モーメントの方程式が $n$ 次以下で閉じる（§3.5 のPearson拡散族）。**局所マルチンゲールを無条件にマルチンゲールとして扱うと誤る**（§3.4 に反例）。

スカラー線形SDE $dX = (\alpha X + c)\,dt + (\beta X + d)\,dW$ の解は、$\Phi_t = \exp\{(\alpha-\beta^2/2)t + \beta W_t\}$ として

$$
X_t = \Phi_t\left[ X_0 + \int_0^t \Phi_s^{-1}(c - \beta d)\,ds + \int_0^t \Phi_s^{-1}\,d\,dW_s \right]
$$

【証明：$d\Phi = \Phi(\alpha\,dt+\beta\,dW)$。括弧内を $Z$ とすると $dX = Z\,d\Phi + \Phi\,dZ + d[\Phi,Z] = (\alpha X + c-\beta d + \beta d)\,dt + (\beta X + d)\,dW$。最後の $\beta d\,dt$ が交差変分】。$\beta d\neq 0$ のとき補正項 $-\beta d$ を落とす誤りが多い。

### 1.6 Lamperti変換と次元

$F'(x)=1/\sigma(x)$ となる $F$ で $Y=F(X)$ とすると

$$
dY = \left(\frac{b}{\sigma} - \frac{\sigma'}{2}\right)\!\big(F^{-1}(Y)\big)\,dt + dW
$$

【証明：Itôの公式で $F''=-\sigma'/\sigma^2$】。拡散係数が1になるので、数値解法の強収束次数が上がり、尤度の近似展開（PR9）もこの形で行う。ただし境界で $\sigma\to 0$ のSDEではドリフトが特異になる。

次元は $[W_t]=\mathsf{T}^{1/2}$ より $[b]=[X]\,\mathsf{T}^{-1}$、$[\sigma]=[X]\,\mathsf{T}^{-1/2}$、$[a]=[X]^2\,\mathsf{T}^{-1}$。各SDEのパラメータの次元はここから決まり、無次元量（CIRの $2\kappa\theta/\sigma^2$、ロジスティックの $2r/\sigma^2$ など）が定性的挙動を支配する。

### 1.7 多次元の可逆性

定常密度 $p_s$ に対し定常確率流 $J_s = b\,p_s - \tfrac12\nabla\!\cdot(a\,p_s)$（$(\nabla\!\cdot(ap))_i=\sum_j\partial_j(a_{ij}p)$）は $\nabla\!\cdot J_s=0$ を満たすが、多次元では $J_s\neq 0$ でありうる。すべての変数が時間反転で符号を変えない（偶の）場合、定常過程が可逆 $\iff$ $J_s\equiv 0$（詳細釣り合い）$\iff$ $L$ が $L^2(p_s)$ で対称【引用】。速度のように時間反転で符号を変える変数を含む場合は、この判定条件をそのまま使ってはならない（§6.2）。

## 2. 線形・Gauss型のSDE

係数が状態の1次式で、ノイズが加法的なSDEは積分因子で解け、解はGauss過程になる。平均と共分散だけで法則が決まるので、遷移密度・尤度・定常分布がすべて閉形式で書ける。PR9で最初に扱う推測の例は必ずここから取る。

### 2.1 ドリフトつきBrown運動

- **方程式と由来**　$dX = \mu\,dt + \sigma\,dW$。独立同分布な微小変化の累積（ランダムウォークのスケール極限）。累積劣化、証拠の蓄積、対数価格。
- **状態空間・次元**　$\mathbb{R}$。$[\mu]=[X]\mathsf{T}^{-1}$、$[\sigma]=[X]\mathsf{T}^{-1/2}$。
- **存在と一意性**　(E1)。強解 $X_t = x + \mu t + \sigma W_t$。
- **境界・爆発**　$\pm\infty$ は自然境界。爆発しない。
- **遷移密度**　$X_t\mid X_0=x \sim N(x+\mu t,\ \sigma^2 t)$。
- **モーメント・自己共分散**　$E[X_t]=x+\mu t$、$\operatorname{Cov}(X_s,X_t)=\sigma^2\min(s,t)$。増分は定常だが過程自体は非定常。
- **定常分布**　**存在しない**。$\mu=0$ のときLebesgue測度は不変測度だが正規化できない（零再帰）。$\mu\ne0$ では過渡的。
- **初到達時刻**　水準 $\ell>x$ への初到達時刻 $\tau$ の密度は逆Gauss型

$$
f_\tau(t) = \frac{\ell-x}{\sigma\sqrt{2\pi t^3}} \exp\!\left(-\frac{(\ell-x-\mu t)^2}{2\sigma^2 t}\right),
\qquad
P(\tau<\infty) = \begin{cases} 1 & (\mu\ge 0) \\ e^{2\mu(\ell-x)/\sigma^2} & (\mu<0) \end{cases}
$$

　【引用。導出の筋：指数マルチンゲール $\exp\{\vartheta X_t-(\vartheta\mu+\vartheta^2\sigma^2/2)t\}$ に任意停止定理を使うとLaplace変換 $E[e^{-\lambda\tau}] = \exp\{(\ell-x)(\mu-\sqrt{\mu^2+2\lambda\sigma^2})/\sigma^2\}$ を得る】。$\mu>0$ なら $E[\tau]=(\ell-x)/\mu$、$\operatorname{Var}(\tau)=(\ell-x)\sigma^2/\mu^3$。$\mu=0$ なら $\tau<\infty$ a.s. だが $E[\tau]=\infty$。$\ell$ に吸収壁を置いたときの遷移密度は鏡像法で

$$
p_{\mathrm{abs}}(t,x,y) = \frac{1}{\sigma\sqrt{t}}\left[\varphi\!\left(\frac{y-x-\mu t}{\sigma\sqrt t}\right) - e^{2\mu(\ell-x)/\sigma^2}\,\varphi\!\left(\frac{y-(2\ell-x)-\mu t}{\sigma\sqrt t}\right)\right], \quad x,y<\ell
$$

　【証明：各項はFP方程式の解。$y=\ell$ で $(\ell-x+\mu t)^2=(\ell-x-\mu t)^2+4\mu t(\ell-x)$ より2項が相殺】。$\varphi$ は標準正規密度。
- **生成作用素とFP**　$L=\mu\partial_x+\tfrac{\sigma^2}{2}\partial_x^2$、$\partial_t p=-\mu\partial_y p+\tfrac{\sigma^2}{2}\partial_y^2 p$。
- **数値解法の注意**　Euler–Maruyama（以下EM）は分布として厳密。ただし初到達時刻を離散時刻の監視だけで求めると、刻みの間の通過を見落として $O(\sqrt{\Delta})$ の偏りが出る。両端 $x_n,x_{n+1}<\ell$ のBrown橋が $\ell$ を越える確率 $\exp\{-2(\ell-x_n)(\ell-x_{n+1})/(\sigma^2\Delta)\}$ で補正する。
- **応用**　SV4：Wiener過程による劣化モデル（寿命が逆Gauss分布）。意思決定のdrift–diffusionモデル。$\mu<0$ のとき「一生到達しない確率が正」という、治癒モデル型の不完全な生存時間分布の最も簡単な例。
- **演習の種**　(1) 上のLaplace変換を導き、$\lambda\to0$ で $P(\tau<\infty)$ を確かめよ。(2) 区間 $(-A,B)$ からの脱出確率と平均脱出時間を尺度関数で求めよ。(3) 離散監視の偏りをシミュレーションで測り、Brown橋補正の効果を確かめよ。

### 2.2 Ornstein–Uhlenbeck過程

- **方程式と由来**　$dX=\kappa(\theta-X)\,dt+\sigma\,dW$。速度に比例する摩擦を受けるBrown粒子の速度（Langevin方程式）、調和ポテンシャル中の過減衰粒子、任意のSDEの安定固定点まわりの線形化（線形ノイズ近似）。
- **状態空間・次元**　$\mathbb{R}$。$[\kappa]=\mathsf{T}^{-1}$（緩和率）、$[\theta]=[X]$、$[\sigma]=[X]\mathsf{T}^{-1/2}$。
- **存在と一意性**　(E1)。
- **解析解**　$X_t=\theta+(x-\theta)e^{-\kappa t}+\sigma\int_0^t e^{-\kappa(t-s)}\,dW_s$【証明：$e^{\kappa t}(X_t-\theta)$ にItôの公式】。Wiener積分は時間変更したBrown運動で、$\int_0^te^{\kappa s}dW_s=B\big((e^{2\kappa t}-1)/(2\kappa)\big)$ と書ける。
- **遷移密度**　$\kappa\neq0$ で

$$
X_t\mid X_0=x \ \sim\ N\!\left(\theta+(x-\theta)e^{-\kappa t},\ \frac{\sigma^2}{2\kappa}\big(1-e^{-2\kappa t}\big)\right).
$$

- **定常分布**　$\kappa>0$ のときに限り存在し $N(\theta,\sigma^2/(2\kappa))$。可逆。$\kappa\le0$ では**存在しない**（$\kappa=0$ はBrown運動、$\kappa<0$ は分散が指数的に増大）。
- **自己共分散**　定常状態で $\operatorname{Cov}(X_t,X_{t+\tau})=\frac{\sigma^2}{2\kappa}e^{-\kappa|\tau|}$、スペクトル密度 $\int C(\tau)e^{-i\omega\tau}d\tau=\sigma^2/(\kappa^2+\omega^2)$（Lorentz型）。確定的な初期値からは $\operatorname{Cov}(X_s,X_t)=\frac{\sigma^2}{2\kappa}\big(e^{-\kappa|t-s|}-e^{-\kappa(t+s)}\big)$。
- **スペクトル**　$L$ の固有関数はHermite多項式 $\mathrm{He}_n\big((x-\theta)\sqrt{2\kappa}/\sigma\big)$、固有値 $-n\kappa$。スペクトルギャップ $\kappa$ が定常分布への収束率を与える。
- **初到達時刻**　一般の水準については密度の初等的な閉形式は**ない**（Laplace変換はHermite関数（放物柱関数）の比。Borodin–Salminen）。平均水準 $\theta$ への到達だけは閉形式がある：$c=|x-\theta|\sqrt{2\kappa}/\sigma$ として

$$
P_x(\tau_\theta\le t)=2\left[1-\Phi\!\left(\frac{c}{\sqrt{e^{2\kappa t}-1}}\right)\right]
$$

　【証明：解の表示より $X_t=\theta$ $\iff$ $\sigma B(u)=-(x-\theta)$、$u=(e^{2\kappa t}-1)/(2\kappa)$。Brown運動の到達時刻分布（鏡像原理）に単調な時間変更を代入】。
- **生成作用素とFP**　$L=\kappa(\theta-x)\partial_x+\tfrac{\sigma^2}{2}\partial_x^2$。
- **数値解法の注意**　EMは不要。厳密な更新 $X_{t+\Delta}=\theta+(X_t-\theta)e^{-\kappa\Delta}+\sqrt{\sigma^2(1-e^{-2\kappa\Delta})/(2\kappa)}\,Z$ を使う。等間隔観測はAR(1)そのものなので最尤推定量が閉形式で書ける。EMを使う場合は $\kappa\Delta<2$ でないと数値的に不安定。
- **応用**　PH7（速度過程、揺動散逸関係）、MB2（線形ノイズ近似）、金融のVasicekモデル、神経の膜電位（leaky integrate-and-fire）。
- **演習の種**　(1) Doobの定理「定常Gauss–Markov過程で確率連続なものはOU過程に限る」を、共分散の関数方程式 $C(s+t)C(0)=C(s)C(t)$ から示せ。(2) 等間隔観測の尤度をAR(1)として書き、$(\kappa,\theta,\sigma^2)$ の最尤推定量を求めよ。$\Delta\to0$ で $\kappa$ と $\sigma^2$ の推定精度がどう違うか（高頻度極限で $\sigma^2$ は確定するが $\kappa$ は観測期間 $T$ でしか決まらない）。(3) $\theta$ への初到達時刻の密度を時間変更で求め、全積分が1になることを確かめよ。

### 2.3 多変量OU過程（多次元線形SDE）

- **方程式と由来**　$dX=AX\,dt+\Sigma\,dW$、$X\in\mathbb{R}^n$、$D=\Sigma\Sigma^{\top}$（この節の $D$ は共通記法の $a$ である。PH7の拡散係数 $D=k_BT/\gamma$ は $a/2$ にあたり、2倍違う）。平均回帰水準があれば $X-m$ に読み替える。非線形SDEの安定固定点まわりの線形化、連成振動子、線形状態空間モデルの連続時間版。
- **存在と一意性**　(E1)。
- **解析解・遷移分布**　$X_t=e^{At}x+\int_0^te^{A(t-s)}\Sigma\,dW_s\sim N\big(e^{At}x,\ S(t)\big)$、

$$
S(t)=\int_0^te^{As}De^{A^{\top}s}\,ds,\qquad \dot S=AS+SA^{\top}+D .
$$

- **定常分布**　$A$ が安定（すべての固有値の実部が負）なら $N(0,S)$ が一意な定常分布で、$S=\int_0^\infty e^{As}De^{A^{\top}s}ds$ は**Lyapunov方程式**

$$
AS+SA^{\top}+D=0
$$

　の一意解【証明：$\dot S=AS+SA^\top+D$ の $t\to\infty$ 極限。一意性は $A$ と $-A^\top$ が共通固有値をもたないことによる】。$S$ が正定値 $\iff$ $(A,\Sigma)$ が可制御（$\operatorname{rank}[\Sigma,A\Sigma,\dots,A^{n-1}\Sigma]=n$）。$D$ が退化していても可制御なら遷移密度は滑らかである（準楕円性。§6.2 が典型例）。$(A,\Sigma)$ が可制御で $A$ が安定でないなら定常分布は**存在しない**【証明：$w^*A=\mu w^*$、$\operatorname{Re}\mu\ge0$ となる左固有ベクトル $w$ をとる。可制御性から $w^*\Sigma\ne0$ なので、$w^*X_t$ のうち初期値と独立なGaussノイズの分散 $|w^*\Sigma|^2\int_0^te^{2\operatorname{Re}\mu\,s}ds$ は発散する。よって任意の初期分布と任意の $R$ について $P(|w^*X_t|\le R)\to0$ となり、定常性と矛盾】（Zakai–Snyders 1970 も参照）。
- **自己共分散**　定常状態で $C(\tau)=E[X_{t+\tau}X_t^{\top}]=e^{A\tau}S$（$\tau\ge0$）、$C(-\tau)=C(\tau)^{\top}$。スペクトル密度行列は $(i\omega-A)^{-1}D(-i\omega-A^{\top})^{-1}$。
- **可逆性**　すべての成分が偶の変数のとき、定常過程が可逆 $\iff$ $C(\tau)=C(\tau)^\top$ $\iff$ **$AS$ が対称**。$D$ が正則なら、これは $AD=DA^{\top}$ と同値で、このとき $S=-\tfrac12A^{-1}D$、ドリフトは $Ax=\tfrac12D\nabla\log p_s$（勾配型）【証明：$AS$ 対称ならLyapunov方程式より $AS=-D/2$。逆に $AD=DA^\top$ なら $-\tfrac12A^{-1}D$ は対称でLyapunov方程式を満たすので、一意性から $S$ に等しい】。
- **非可逆な場合の構造**　$Q=-(AS+D/2)$ は反対称で、$A=-(D/2+Q)S^{-1}$。定常確率流は $J_s=-QS^{-1}x\,p_s$ で、$p_s$ の等高面に沿って回る。$D$ が正則のとき定常エントロピー生成率は

$$
\dot e_p=2\int\frac{J_s^{\top}D^{-1}J_s}{p_s}\,dx=-2\operatorname{tr}\big(QD^{-1}QS^{-1}\big)=2\operatorname{tr}\big(A^{\top}D^{-1}AS\big)+\operatorname{tr}A\ \ge 0
$$

　【形式的導出：最初の等号はエントロピー生成率の定義（PH7で導出。PH7の $D$ は $a/2$ なので、そこでは係数2のない $\int J_s^\top D^{-1}J_s/p_s\,dx$ と書かれる。値は同じ）、残りはGauss積分と $2\operatorname{tr}A=-\operatorname{tr}(DS^{-1})$】。$\dot e_p=0\iff Q=0\iff$ 可逆。
- **初到達時刻**　閉形式なし。
- **生成作用素とFP**　$Lf=(Ax)\cdot\nabla f+\tfrac12\sum_{ij}D_{ij}\partial_i\partial_jf$。
- **数値解法の注意**　厳密な離散化（$e^{A\Delta}$ と $S(\Delta)$）が使える。$S(\Delta)$ はLyapunov方程式から $S(\Delta)=S-e^{A\Delta}Se^{A^\top\Delta}$（$A$ 安定のとき）で計算できる。
- **応用**　GRNの固定点まわりのゆらぎ（MB3：共分散からJacobi行列を推定する逆問題は、$S$ だけでは $A$ が決まらず $Q$ の自由度が残る。時間相関 $C(\tau)$ が必要）、Kalmanフィルタ、PH7。
- **演習の種**　(1) $A=\begin{pmatrix}-1&\omega\\-\omega&-1\end{pmatrix}$、$D=2I$ で $S=I$、$J_s$、$\dot e_p=2\omega^2$ を求めよ。(2) $AS$ 対称 $\iff AD=DA^\top$ を示せ。(3) 同じ $S$ を与える $(A,D)$ の族を記述し、「定常分布だけからは動力学を同定できない」ことを説明せよ。

### 2.4 Brown橋

- **方程式と由来**　$dX=\dfrac{\beta-X}{T-t}\,dt+\sigma\,dW$、$X_0=\alpha$、$0\le t<T$。$\sigma W$ を「$X_T=\beta$」で条件づけた過程。Doobの $h$ 変換で $h(t,x)=$（$x$ から時刻 $T$ に $\beta$ へ至る遷移密度）とすると、追加ドリフトは $\sigma^2\partial_x\log h=(\beta-x)/(T-t)$ で、$\sigma$ によらない【証明：Gauss密度の対数微分】。
- **状態空間**　$\mathbb{R}$。時間非斉次で、ドリフト係数は $t\to T$ で発散する。
- **存在と一意性**　各 $[0,T']$、$T'<T$ で (E1)（時間依存版）。$t\uparrow T$ で $X_t\to\beta$ a.s.【引用】。
- **解析解**　$X_t=\alpha\big(1-\tfrac tT\big)+\beta\tfrac tT+\sigma(T-t)\int_0^t\dfrac{dW_s}{T-s}$。
- **モーメント**　Gauss過程で $E[X_t]=\alpha+(\beta-\alpha)t/T$、$\operatorname{Cov}(X_s,X_t)=\sigma^2s(T-t)/T$（$s\le t$）。
- **定常分布**　時間非斉次で有限区間の過程なので**定義されない**。
- **初到達時刻・最大値**　$\alpha=\beta=0$、$\sigma=1$、$T=1$ で $P(\max_tX_t\ge z)=e^{-2z^2}$、$P(\sup_t|X_t|\le z)=1-2\sum_{k\ge1}(-1)^{k-1}e^{-2k^2z^2}$（Kolmogorov分布）【引用】。
- **数値解法の注意**　終端近くでEMのドリフトが $1/(T-t)$ で大きくなる。厳密なサンプリング $X_t=W_t-\tfrac tT(W_T-\beta+\alpha)+\alpha$（$\sigma=1$）を使う。
- **応用**　経験過程の極限（Kolmogorov–Smirnov統計量）、離散観測SDEの推測における観測間の補完（diffusion bridge。PR9）、§2.1 の離散監視補正。
- **演習の種**　(1) 解の表示から共分散を計算せよ。(2) $h$ 変換のドリフトを導け。(3) 一般のSDEの橋のドリフトは $b+a\,\partial_x\log p(T-t,x,\beta)$ で、遷移密度が未知だと閉形式にならない。OU橋では閉形式になることを確かめよ。

## 3. 乗法ノイズと正値過程

状態に依存するノイズは「状態が小さいほどゆらぎも小さい」ことを表し、正値性を保つ。その代償として、拡散係数が境界で消える（非Lipschitz、あるいは退化する）ので、(E1) が使えず、境界の分類が必要になる。この節の中心は2乗Bessel過程で、CIR・CEV・Wright–Fisherの境界挙動はすべてこれとの比較で理解できる。

### 3.1 幾何Brown運動

- **方程式と由来**　$dX=\mu X\,dt+\sigma X\,dW$。成長率がゆらぐ乗法的成長（$dX/X$ が定常増分）。Malthus増殖の環境ノイズ版、Black–Scholesの株価。
- **状態空間・次元**　$(0,\infty)$（$x=0$ から出発すれば $0$ に留まる）。$[\mu]=\mathsf{T}^{-1}$、$[\sigma]=\mathsf{T}^{-1/2}$。
- **存在と一意性**　(E1)（係数は線形）。
- **解析解**　$X_t=x\exp\{(\mu-\sigma^2/2)t+\sigma W_t\}$【証明：$\log X$ にItôの公式】。Stratonovich型 $dX=\mu X\,dt+\sigma X\circ dW$ の解は $x\exp\{\mu t+\sigma W_t\}$ で、Itô型のドリフト $\mu+\sigma^2/2$ に対応する。
- **境界・爆発**　$0$ と $\infty$ はともに自然境界。有限時間で $0$ に到達しない。
- **遷移密度**　対数正規：$\log X_t\sim N\big(\log x+(\mu-\sigma^2/2)t,\ \sigma^2t\big)$。
- **モーメント**　$E[X_t^p]=x^p\exp\{(p\mu+\tfrac12p(p-1)\sigma^2)t\}$。特に $E[X_t]=xe^{\mu t}$、$\operatorname{Var}(X_t)=x^2e^{2\mu t}(e^{\sigma^2t}-1)$。
- **長時間挙動（誤りやすい）**　$\tfrac1t\log X_t\to\mu-\sigma^2/2$ a.s.【証明：$W_t/t\to0$ a.s.】。したがって
    - $\mu<\sigma^2/2$ なら $X_t\to0$ a.s.
    - それでも $0<\mu<\sigma^2/2$ なら $E[X_t]=xe^{\mu t}\to\infty$。平均は、確率が指数的に小さく値が指数的に大きい道に支配される。「概収束で $0$」と「平均が発散」は両立する。
    - $\mu=\sigma^2/2$ なら $\log X$ はドリフトのないBrown運動で、$\limsup X_t=\infty$、$\liminf X_t=0$。
    - $p$ 次モーメントが $0$ に収束 $\iff$ $\mu<(1-p)\sigma^2/2$。安定性の概念（概収束、平均、2乗平均）ごとに閾値が違う。
- **定常分布**　$(0,\infty)$ 上には**存在しない**（速度密度 $m\propto x^{2\mu/\sigma^2-2}$ はどの $\mu$ でも $(0,\infty)$ で可積分でない）。
- **初到達時刻**　$\log X$ がドリフト $\nu=\mu-\sigma^2/2$ のBrown運動なので §2.1 に帰着する。水準 $\ell>x$ について $P(\tau<\infty)=1$（$\nu\ge0$）、$(\ell/x)^{2\nu/\sigma^2}$（$\nu<0$）。
- **生成作用素**　$L=\mu x\partial_x+\tfrac12\sigma^2x^2\partial_x^2$（Euler型。$x=e^y$ で定数係数になる）。
- **数値解法の注意**　EMは $1+\mu\Delta+\sigma\Delta W<0$ で負になる。$\log X$ を厳密に更新する。EMの2乗平均安定条件は $(1+\mu\Delta)^2+\sigma^2\Delta<1$ で、真の解が2乗平均安定（$2\mu+\sigma^2<0$）でも $\Delta<-(2\mu+\sigma^2)/\mu^2$ でなければ数値解は発散する。また $0<\mu<\sigma^2/2$ では標本平均が $E[X_t]$ を大きく過小評価する（§8）。
- **応用**　個体群の環境確率性、金融。腫瘍体積・細胞数の乗法的成長（MB5）。
- **演習の種**　(1) $\mu=0.1,\sigma=1$ で $X_{40}$ を $10^5$ 個生成し、標本平均・中央値を $e^{\mu t}$、$e^{(\mu-\sigma^2/2)t}$ と比べ、標本平均が合わない理由を説明せよ。(2) Itô型とStratonovich型で「絶滅条件」が $\mu<\sigma^2/2$ と $\mu<0$ に分かれることを示せ。(3) EMの2乗平均安定領域を $(\mu\Delta,\sigma^2\Delta)$ 平面に図示せよ。

### 3.2 CIR過程（平方根拡散）

- **方程式と由来**　$dX=\kappa(\theta-X)\,dt+\sigma\sqrt{X}\,dW$、$\kappa,\theta,\sigma>0$。分散が状態に比例する（個体数 $X$ の独立な寄与の和）平均回帰過程。移入つき連続状態分枝過程、金利、Hestonモデルの分散。$d=4\kappa\theta/\sigma^2$ が整数なら、$d$ 個の独立なOU過程 $dY_i=-\tfrac\kappa2Y_i\,dt+\tfrac\sigma2dW_i$ の2乗和が満たす【証明：Itôの公式とLévyの特徴づけ】。
- **状態空間・次元**　$[0,\infty)$。$[\kappa]=\mathsf{T}^{-1}$、$[\theta]=[X]$、$[\sigma^2]=[X]\mathsf{T}^{-1}$。無次元量 $q=2\kappa\theta/\sigma^2=d/2$。
- **存在と一意性**　(E3)（$\sqrt{x^+}$ は1/2-Hölder、ドリフトはLipschitz）。非負性は比較定理による【引用】。
- **境界（Feller条件）**　$s(x)=x^{-q}e^{2\kappa x/\sigma^2}$、$m(x)=\tfrac{2}{\sigma^2}x^{q-1}e^{-2\kappa x/\sigma^2}$。$\Sigma(0)<\infty\iff q<1$。したがって
    - **$2\kappa\theta\ge\sigma^2$**：$0$ に到達しない（流入境界）。等号の場合も到達しない。
    - $0<2\kappa\theta<\sigma^2$：$0$ に到達する（正則境界）。SDEの解は瞬間反射し、$0$ にいる時間のLebesgue測度は $0$。これは $[0,\infty)$ 上のSDEとして見た場合である。$(0,\infty)$ 上の生成作用素やFP方程式だけから出発する場合は、$0$ での境界条件（瞬間反射）を別に指定しないと過程が決まらない（エルゴード性のノート §10.3 はこの見方で書かれている）。
    - $\infty$ は自然境界で、爆発しない。
- **解析解**　閉形式なし（道ごとの陽な表示はない）。ただし時間変更で2乗Bessel過程に帰着する：$X_t=e^{-\kappa t}Z\big(\sigma^2(e^{\kappa t}-1)/(4\kappa)\big)$、$Z$ は次元 $d$ のBESQ（§3.3）【引用】。
- **遷移密度**　$c_t=\sigma^2(1-e^{-\kappa t})/(4\kappa)$ として

$$
\frac{X_t}{c_t}\ \Big|\ X_0=x\ \sim\ \chi'^2_d(\lambda_t),\qquad d=\frac{4\kappa\theta}{\sigma^2},\quad \lambda_t=\frac{xe^{-\kappa t}}{c_t}
$$

　（自由度 $d$、非心度 $\lambda_t$ の非心カイ二乗分布。$d$ は整数でなくてよい）【引用：Feller 1951；Cox–Ingersoll–Ross 1985】。Feller条件が破れていてもこの式は瞬間反射する解の遷移分布を与える。Laplace変換は $E[e^{-uX_t}]=(1+2uc_t)^{-d/2}\exp\{-uxe^{-\kappa t}/(1+2uc_t)\}$。
- **モーメント**　$E[X_t]=\theta+(x-\theta)e^{-\kappa t}$、$\operatorname{Var}(X_t)=\dfrac{x\sigma^2}{\kappa}(e^{-\kappa t}-e^{-2\kappa t})+\dfrac{\theta\sigma^2}{2\kappa}(1-e^{-\kappa t})^2$。
- **定常分布**　常に存在し、ガンマ分布（形状 $2\kappa\theta/\sigma^2$、率 $2\kappa/\sigma^2$）。平均 $\theta$、分散 $\theta\sigma^2/(2\kappa)$。$q<1$ では密度が $0$ で発散する。可逆。
- **自己相関**　定常状態で $\operatorname{Corr}(X_t,X_{t+\tau})=e^{-\kappa|\tau|}$（条件つき期待値が1次式であることから）。
- **スペクトル**　固有関数は一般化Laguerre多項式、固有値 $-n\kappa$。
- **初到達時刻**　密度の初等的な閉形式なし（Laplace変換は合流型超幾何関数の比）。
- **生成作用素とFP**　$L=\kappa(\theta-x)\partial_x+\tfrac12\sigma^2x\partial_x^2$。
- **数値解法の注意**　EMは負の値を出し、次のステップで $\sqrt{X}$ が計算できない。対処は (i) full truncation（係数の中の $X$ を $X^+$ に置き換える。Lord–Koekkoek–van Dijk 2010）、(ii) 非心カイ二乗分布からの厳密サンプリング、(iii) 陰的スキーム。Lamperti変換 $Y=\sqrt X$ は $dY=\big[(\tfrac{\kappa\theta}2-\tfrac{\sigma^2}8)Y^{-1}-\tfrac\kappa2Y\big]dt+\tfrac\sigma2dW$ となり、$Y^{-1}$ の係数が正になるのは $4\kappa\theta>\sigma^2$ のときだけである。
- **応用**　MB2（§3.6 の遺伝子発現拡散近似はCIRの平行移動）、SV4（非負のハザード過程・frailty過程）、金融。
- **演習の種**　(1) $\Sigma(0)$ を評価してFeller条件を導け。(2) $d$ 個のOU過程の2乗和がCIRになることを示し、$\kappa\theta=d\sigma^2/4$ を確かめよ。(3) full truncation EMと厳密サンプリングで $2\kappa\theta/\sigma^2=0.4$ の場合の分布を比べよ。

### 3.3 2乗Bessel過程・Bessel過程

- **方程式と由来**　BESQ$^\delta$：$dZ=\delta\,dt+2\sqrt Z\,dW$、$Z_0=z\ge0$、$\delta\ge0$。$\delta=n$ が整数なら $n$ 次元Brown運動の2乗ノルム $|B_t|^2$【証明：$d|B|^2=2\sum B_i\,dB_i+n\,dt$ で、$\sum\int B_i|B|^{-1}dB_i$ は二次変分 $t$ の連続局所マルチンゲールなのでLévyの特徴づけによりBrown運動】。Bessel過程は $R=\sqrt Z$ で、$\delta>1$ のとき $dR=\dfrac{\delta-1}{2R}\,dt+dW$。$\delta=1$ では $R=|B|$（反射Brown運動）で局所時間の項が要り、$\delta<1$ ではこの形のSDEは成り立たない【引用】。
- **状態空間**　$[0,\infty)$。$\delta$ は無次元（「次元」）。
- **存在と一意性**　(E3)。
- **境界 $0$ の分類**　$s(x)=x^{-\delta/2}$、$m(x)=\tfrac12x^{\delta/2-1}$ より【証明：§1.3 の積分を直接評価】

| $\delta$ | $0$ の分類 | 挙動 |
|---|---|---|
| $\delta=0$ | 流出 | 有限時間で到達し、吸収される |
| $0<\delta<2$ | 正則 | 到達し、瞬間反射する |
| $\delta\ge2$ | 流入 | **到達しない**（$\delta=2$ でも到達しないが、いくらでも近づく） |

- **再帰性**　$0<\delta\le2$ で再帰的（$\delta=0$ では $0$ に吸収される）、$\delta>2$ で過渡的（$Z_t\to\infty$ a.s.）。尺度関数（$R$ について）は $r^{2-\delta}$（$\delta\ne2$）、$\log r$（$\delta=2$）で、$P_r(\tau_\alpha<\tau_\beta)=\dfrac{\beta^{2-\delta}-r^{2-\delta}}{\beta^{2-\delta}-\alpha^{2-\delta}}$。3次元では $P_r(\tau_\alpha<\infty)=\alpha/r$（$\alpha<r$）。
- **遷移密度**　$\delta>0$、$\nu=\delta/2-1$、$x>0$ で

$$
q_t(x,y)=\frac{1}{2t}\left(\frac yx\right)^{\nu/2}\exp\!\left(-\frac{x+y}{2t}\right)I_\nu\!\left(\frac{\sqrt{xy}}{t}\right),
$$

　すなわち $Z_t/t\sim\chi'^2_\delta(x/t)$【引用：Revuz–Yor 第XI章】。$I_\nu$ は変形Bessel関数。
- **モーメント**　$E[Z_t]=z+\delta t$。加法性：独立な BESQ$^{\delta}(z)$ と BESQ$^{\delta'}(z')$ の和は BESQ$^{\delta+\delta'}(z+z')$【引用：Shiga–Watanabe】。
- **定常分布**　**存在しない**（$\delta=0$ では吸収点の $\delta_0$ のみ）。
- **生成作用素**　$L=\delta\partial_x+2x\partial_x^2$。
- **数値解法の注意**　CIRと同じ（負値）。$\delta$ が整数ならBrown運動から厳密に作れる。
- **応用**　境界挙動の「標準形」。境界近くで $dX\approx\beta_0\,dt+\sqrt{\gamma_0X}\,dW$ と書けるSDEは、$Z=4X/\gamma_0$ がBESQ$^{4\beta_0/\gamma_0}$ に近いので、**$2\beta_0\ge\gamma_0$ なら到達しない**と判定できる（CIR：$\beta_0=\kappa\theta,\gamma_0=\sigma^2$。Wright–Fisher：§4.1）。$\delta=3$ のBessel過程は「正にとどまるよう条件づけたBrown運動」。
- **演習の種**　(1) 上の表を $\Sigma(0),N(0)$ の計算で確かめよ。(2) 2次元Brown運動が原点に到達しないが任意の近傍に無限回戻ることを尺度関数 $\log r$ から示せ。(3) $q_t$ が $\partial_tq=-\delta\partial_yq+2\partial_y^2(yq)$ を満たすことを数値微分で確かめよ。

### 3.4 CEVモデルと、マルチンゲールでない局所マルチンゲール

- **方程式**　$dX=\mu X\,dt+\sigma X^\gamma\,dW$。$\gamma=1$ は幾何Brown運動、$\gamma=1/2$ は分枝拡散（§5.2）。
- **BESQへの帰着**　$\mu=0$、$\gamma\ne1$ のとき $Z=X^{2(1-\gamma)}/(\sigma^2(1-\gamma)^2)$ は次元 $\delta=(1-2\gamma)/(1-\gamma)$ のBESQの方程式を満たす【証明：Itôの公式。§8で記号計算により確認】。$\gamma<1$ では $\delta<1$、$\gamma>1$ では $\delta>2$。
- **存在と一意性・境界（$\mu=0$ の場合）**　$1/2\le\gamma<1$：(E3) で一意。$0$ に到達し吸収される（流出境界）。$0<\gamma<1/2$：$0$ は正則境界で、$0$ 以降の一意性が破れるので境界条件を指定する必要がある（§1.2 のGirsanovの例と同じ機構）。$\gamma>1$：$(0,\infty)$ 上で局所Lipschitz。$Z$ が次元 $>2$ のBESQなので $0$ にも $\infty$ にも到達しない。
- **反例：真のマルチンゲールでない局所マルチンゲール**　$\mu=0$、$\gamma=2$、$\sigma=1$：$dX=X^2\,dW$（符号は $W\to-W$ で吸収できる）。$X=1/R$、$R$ は $1/x$ から出発する3次元Bessel過程である。$X$ は非負の局所マルチンゲールだが

$$
E[X_t]=x\left(2\Phi\!\left(\frac{1}{x\sqrt t}\right)-1\right)<x
$$

　【証明：$\delta=3$ のBessel過程は $h(r)=r$ による $h$ 変換で、$E_r[1/R_t]=r^{-1}P_r^{\mathrm{BM}}(\tau_0>t)=r^{-1}(2\Phi(r/\sqrt t)-1)$】。期待値は一定でなく、$t\to\infty$ で $0$ に向かう。§1.5 のモーメント方程式 $\tfrac{d}{dt}E[X_t]=E[LX_t]=0$ は成り立たない。ドリフトのないSDEの解を無条件にマルチンゲールとして扱ってはならない。
- **遷移密度**　BESQの遷移密度から変数変換で得られる（閉形式あり。$\mu\ne0$ も時間変更で帰着できる【引用】）。
- **定常分布**　$\mu=0$ では $(0,\infty)$ 上に**存在しない**（$0$ が吸収点なら $\delta_0$ は不変）。
- **数値解法の注意**　$\gamma>1$ は超線形増大でEMのモーメントが発散しうる（§6.1 と同じ）。$\gamma<1$ は負値の問題。
- **演習の種**　(1) $Z$ の方程式を導け。(2) $dX=X^2dW$ をEMでシミュレートし、$E[X_t]$ の推定値が理論値と合うか、刻み幅依存性を調べよ。(3) $\gamma=1/2,\mu=0$ で絶滅確率が1であることをBESQ$^0$ から説明せよ。

### 3.5 Pearson拡散族

- **方程式**　$dX=-\kappa(X-\theta)\,dt+\sqrt{2\kappa(a_2X^2+a_1X+a_0)}\,dW$、$\kappa>0$。ドリフトが1次式、拡散係数の2乗が2次以下の多項式である拡散の全体。定常密度は $p_s'/p_s=$（1次式）/（2次式）を満たし、Pearson分布族になる【証明：§1.1 の $J=0$】。
- **分類**【引用：Forman–Sørensen 2008】

| $a(x)$ の形 | 過程 | 状態空間 | 定常分布 |
|---|---|---|---|
| 定数 | OU（§2.2） | $\mathbb{R}$ | 正規 |
| $\propto x$ | CIR（§3.2） | $(0,\infty)$ | ガンマ |
| $\propto x(1-x)$ | Jacobi（§4.1） | $(0,1)$ | ベータ |
| $\propto x(x+1)$ | Fisher–Snedecor型 | $(0,\infty)$ | $F$ 分布（の定数倍） |
| $\propto x^2$ | 逆ガンマ型 | $(0,\infty)$ | 逆ガンマ |
| $\propto x^2+1$ | Student型 | $\mathbb{R}$ | Student $t$（一般には歪んだ $t$） |

- **共通の性質**　(i) $L$ は $n$ 次多項式を $n$ 次多項式に写し、固有値は $-\lambda_n$、$\lambda_n=n\kappa\{1-(n-1)a_2\}$【証明：$Lx^n$ の最高次係数】。(ii) モーメント方程式が閉じる。(iii) 分散が有限なら定常自己相関は $e^{-\kappa|\tau|}$。(iv) $a_2>0$ の3つは裾が重く、$p$ 次モーメントが存在するのは $a_2<1/(p-1)$ のときだけで、多項式固有関数は有限個、その先は連続スペクトルになる。
- **具体例**　Student型 $dX=-\kappa X\,dt+\sqrt{2\kappa a_2(X^2+1)}\,dW$ の定常密度は $(1+x^2)^{-(1+1/(2a_2))}$ に比例し、自由度 $1+1/a_2$。逆ガンマ型 $dX=\kappa(\theta-X)\,dt+\sigma X\,dW$ の定常分布は形状 $1+2\kappa/\sigma^2$、尺度 $2\kappa\theta/\sigma^2$ の逆ガンマ分布（平均 $\theta$）で、§5.1 の確率ロジスティックモデルの逆数がこれに当たる。
- **統計的含意**　**自己相関関数だけでは拡散係数の形は識別できない**（すべて指数関数）。周辺分布の形が $a(x)$ を識別する。Pearson拡散は多項式の推定関数（マルチンゲール推定関数）が陽に書けるので、PR9の題材になる。
- **演習の種**　(1) 6つの型の定常密度を $J=0$ から導け。(2) Student型で $a_2\ge1$ のとき定常分散が無限大になるにもかかわらず定常分布は存在することを確かめよ。(3) 逆ガンマ型の解を §1.5 の公式で書け。

### 3.6 遺伝子発現の拡散近似（化学Langevin方程式）

- **方程式と由来**　生成 $\varnothing\to X$（率 $k$）と分解 $X\to\varnothing$（率 $\gamma X$）の化学マスター方程式（CME）に対する化学Langevin方程式（Gillespie 2000）：

$$
dX=(k-\gamma X)\,dt+\sqrt{k+\gamma X}\,dW .
$$

　ドリフトは反応の正味の速度、拡散係数の2乗は両反応の率の**和**である。【形式的導出：各反応の発火回数を、微小時間内でPoisson分布、さらに正規分布で近似する。各反応の発火回数が多いことが条件で、分子数が小さいと破綻する】
- **状態空間（誤りやすい）**　拡散係数が消えるのは $x=0$ ではなく $x=-k/\gamma$ である。自然な状態空間は $[-k/\gamma,\infty)$ で、**負の分子数が正の確率で現れる**。$[k]=\mathsf{T}^{-1}$（分子数は無次元）、$[\gamma]=\mathsf{T}^{-1}$。
- **CIRへの帰着**　$Y=X+k/\gamma$ とすると $dY=(2k-\gamma Y)\,dt+\sqrt{\gamma Y}\,dW$。これは $\kappa=\gamma$、$\kappa\theta=2k$、$\sigma^2=\gamma$ のCIR。存在と一意性は (E3)。境界 $-k/\gamma$ に到達しない条件は $4k\ge\gamma$。
- **遷移密度**　$Y_t/c_t\sim\chi'^2_d(\lambda_t)$、$c_t=(1-e^{-\gamma t})/4$、$d=8k/\gamma$、$\lambda_t=(x+k/\gamma)e^{-\gamma t}/c_t$。
- **定常分布**　$Y\sim$ ガンマ（形状 $4k/\gamma$、率 $2$）。$X=Y-k/\gamma$ の平均・分散はともに $k/\gamma$ で、CMEの定常分布 Poisson$(k/\gamma)$ と一致する。3次キュムラントも一致するが、4次は $3k/(2\gamma)$ でPoissonの $k/\gamma$ と異なる【証明：ガンマ分布のキュムラント $(n-1)!\,\alpha/\beta^n$】。$k/\gamma=1$ のとき $P(X<0)=P(Y<1)=1-e^{-2}(1+2+2+\tfrac43)\approx0.143$。
- **自己相関**　$e^{-\gamma|\tau|}$（CMEと一致）。
- **線形ノイズ近似との比較**　固定点 $k/\gamma$ まわりで拡散係数を定数 $2k$ に凍結すると $d\xi=-\gamma\xi\,dt+\sqrt{2k}\,dW$（OU）で、分散 $k/\gamma$ は同じだが分布は正規になり歪みを失う。
- **数値解法の注意**　$\sqrt{k+\gamma X}$ の中が負になる。$X^+$ への切り詰めや反射は、もとのSDEとは別の過程を定義し、平均が $k/\gamma$ からずれる。分子数が小さい領域ではCLEを使わずGillespie法（SIM教材）を使う。
- **応用**　MB2の出発点。転写バーストを入れる場合（telegraphモデル）はプロモーター状態が離散のままなので、純粋なSDEではなく区分的決定論的Markov過程や切り替え拡散になる（§9）。
- **演習の種**　(1) CME、CLE、線形ノイズ近似の定常分布を $k/\gamma=1,10,100$ で比較せよ。(2) CLEとCMEの3次モーメント方程式の差が $E[k-\gamma X]$ であることを示し、定常状態で3次キュムラントが一致する理由を説明せよ。(3) 2つの独立なノイズで書いた $dX=(k-\gamma X)dt+\sqrt k\,dW_1-\sqrt{\gamma X}\,dW_2$ は内部では同じ生成作用素をもつが、$X<0$ で定義できない。境界での違いを論ぜよ。

## 4. 有界区間上の拡散

### 4.1 Wright–Fisher拡散（突然変異・選択つき）とJacobi拡散

- **方程式と由来**　遺伝子コピー数 $M$（二倍体 $N$ 個体なら $M=2N$）のWright–Fisherモデルで、対立遺伝子 $A$ の頻度を $X$ とする。世代あたり突然変異率を $A\to a$ が $u$、$a\to A$ が $v$、$A$ の選択係数を $s$（半優性。一倍体では $A$ の適応度 $1+s$、二倍体では遺伝子型 $aa,Aa,AA$ の適応度 $1,1+s,1+2s$。$1,1+\tfrac s2,1+s$ とする文献では、以下の $s$ を $s/2$ に置き換える）とし、**時間を $M$ 世代を単位に測る**と、$M\to\infty$、$2Mv\to\theta_1$、$2Mu\to\theta_2$、$Ms\to\alpha$ の極限で

$$
dX=\left[\frac{\theta_1}{2}(1-X)-\frac{\theta_2}{2}X+\alpha X(1-X)\right]dt+\sqrt{X(1-X)}\,dW
$$

　【引用：Ethier–Kurtz 第10章。導出の筋：1世代の頻度変化の条件つき平均が $v(1-x)-ux+sx(1-x)+o(1/M)$、条件つき分散が $x(1-x)/M+o(1/M)$】。
- **時間スケールの規約**

| 規約 | 時間の単位 | $a(x)$ | 突然変異 | 選択 |
|---|---|---|---|---|
| 本ノート | $M$ 世代（二倍体なら $2N$ 世代） | $x(1-x)$ | $\theta_1=2Mv=4Nv$、$\theta_2=2Mu=4Nu$ | $\alpha=Ms=2Ns$ |
| 世代単位 | 1世代 | $x(1-x)/M$ | $v,\ u$ | $s$ |

　文献によって時間単位（$N$ 世代、$2N_e$ 世代）、$\theta$ の定義（$2Nu$ か $4Nu$）、優性の扱いが異なる。公式を写すときは必ずドリフトと $a(x)$ を書き下して照合する。
- **状態空間・次元**　$[0,1]$。この規約ではすべて無次元。
- **存在と一意性**　(E3)（$\sqrt{(x(1-x))^+}$ は1/2-Hölder、ドリフトは $[0,1]$ 上でLipschitz）。$\theta_1,\theta_2\ge0$ なら解は $[0,1]$ に留まる。
- **境界**　$s(x)=x^{-\theta_1}(1-x)^{-\theta_2}e^{-2\alpha x}$、$m(x)=2x^{\theta_1-1}(1-x)^{\theta_2-1}e^{2\alpha x}$。$0$ の近くでは $Z=4X$ がBESQ$^{2\theta_1}$ に近い。したがって（$1$ については $\theta_2$ で同様）

| $\theta_1$ | $0$ の分類 | 意味 |
|---|---|---|
| $\theta_1=0$ | 流出 | 到達して吸収（$A$ の消失） |
| $0<\theta_1<1$ | 正則（瞬間反射） | 到達するが突然変異で直ちに戻る |
| $\theta_1\ge1$ | 流入 | **到達しない** |

　選択 $\alpha$ は境界の分類を変えない（$e^{\pm2\alpha x}$ は有界な因子）。
- **解析解**　閉形式なし。
- **遷移密度**　$\alpha=0$ ではJacobi多項式による固有関数展開で書ける（固有値 $-\tfrac n2(n-1+\theta_1+\theta_2)$）【証明：固有値は $Lx^n$ の最高次係数。固有関数がJacobi多項式であることは引用】。有限項の閉形式ではない。$\alpha\ne0$ では初等的な閉形式なし。
- **モーメント**　$\alpha=0$ で $\tfrac{d}{dt}E[X]=\tfrac{\theta_1}2-\tfrac{\theta_1+\theta_2}2E[X]$。$\theta_1=\theta_2=0$ ではヘテロ接合度 $E[2X(1-X)]$ が $e^{-t}$ で減衰する（世代単位で $e^{-t/(2N)}$）。$\alpha\ne0$ ではモーメント方程式は閉じない。
- **定常分布**　$\theta_1,\theta_2>0$ のとき存在し

$$
p_s(x)\propto x^{\theta_1-1}(1-x)^{\theta_2-1}e^{2\alpha x}
$$

　（Wrightの公式）。$\alpha=0$ ならBeta$(\theta_1,\theta_2)$。$\theta_i<1$ では密度が端で発散する（ほぼ固定した状態に長く留まる）。可逆。$\theta_1=0$ または $\theta_2=0$ では $(0,1)$ 上に定常分布は**存在しない**（吸収状態のデルタ測度のみ）。
- **自己相関**　$\alpha=0$ の定常状態で $e^{-(\theta_1+\theta_2)|\tau|/2}$。
- **初到達時刻（固定）**　$\theta_1=\theta_2=0$ のとき、$A$ が固定する確率は

$$
u(x)=P_x(\tau_1<\tau_0)=\frac{1-e^{-2\alpha x}}{1-e^{-2\alpha}}\quad(\alpha\ne0),\qquad u(x)=x\quad(\alpha=0)
$$

　【証明：§1.3 の脱出確率に $s(x)=e^{-2\alpha x}$ を代入】（Kimura 1962。$2\alpha x=4Nsx$）。中立のとき吸収までの平均時間は $E_x[\tau]=-2\{x\log x+(1-x)\log(1-x)\}$（$M$ 世代単位）【証明：$\tfrac12x(1-x)T''=-1$、$T(0)=T(1)=0$ の解】。
- **Jacobi拡散との関係**　$dX=\kappa(\vartheta-X)\,dt+\sigma\sqrt{X(1-X)}\,dW$（$0<\vartheta<1$）は、時間を $\sigma^2$ 倍すれば $\alpha=0$、$\theta_1=2\kappa\vartheta/\sigma^2$、$\theta_2=2\kappa(1-\vartheta)/\sigma^2$ のWright–Fisher拡散である。定常分布はBeta$(\theta_1,\theta_2)$、固有値は $-n\{\kappa+(n-1)\sigma^2/2\}$、$0$ に到達しない条件は $2\kappa\vartheta\ge\sigma^2$。
- **生成作用素**　$L=\big[\tfrac{\theta_1}2(1-x)-\tfrac{\theta_2}2x+\alpha x(1-x)\big]\partial_x+\tfrac12x(1-x)\partial_x^2$。
- **数値解法の注意**　EMは $[0,1]$ の外に出る。切り詰めは境界近くの分布を歪める（$\theta_i<1$ では境界近くにこそ質量がある）。厳密シミュレーション法（Jenkins–Spanò 2017）か、離散Wright–Fisher連鎖そのものを使う。
- **応用**　集団遺伝学。比率データ（メチル化率、細胞集団の構成比、相関係数）の確率モデル。MB2・MB5（クローン進化）。
- **演習の種**　(1) $\theta_1$ による $0$ の分類をBESQとの比較と $\Sigma(0),N(0)$ の両方で確かめよ。(2) $M=400$ の離散Wright–Fisher連鎖をシミュレートし、定常分布と固定確率を拡散近似と比べよ。(3) 世代単位の規約で定常密度を導き、同じ結果になることを確かめよ。

## 5. 個体群動態のSDE

同じ決定論的モデルでも、ノイズの入れ方で結論が質的に変わる。環境ノイズ（全個体が同じ乱れを受ける。大きさ $\propto X$）と人口学的ノイズ（個体ごとの出生・死亡の偶然。大きさ $\propto\sqrt X$）を必ず区別する。前者では $0$ は到達不能で「絶滅」は $t\to\infty$ の漸近的な意味、後者では $0$ は有限時間で到達する吸収境界である。

### 5.1 確率ロジスティックモデル（環境ノイズ型）

- **方程式と由来**　$dX=rX(1-X/K)\,dt+\sigma X\,dW$。内的自然増加率 $r$ が白色雑音でゆらぐ（$r\to r+\sigma\dot W$）と解釈した場合のItô型。
- **状態空間・次元**　$(0,\infty)$。$[r]=\mathsf{T}^{-1}$、$[K]=[X]$、$[\sigma^2]=\mathsf{T}^{-1}$。無次元量 $2r/\sigma^2$。
- **解析解**　$Y=1/X$ は線形SDE $dY=\{(\sigma^2-r)Y+r/K\}\,dt-\sigma Y\,dW$ を満たす【証明：Itôの公式】。§1.5 の公式より、$\Phi_t=\exp\{(r-\sigma^2/2)t+\sigma W_t\}$ として

$$
X_t=\frac{x\,\Phi_t}{1+\dfrac{rx}{K}\displaystyle\int_0^t\Phi_s\,ds}.
$$

- **存在と一意性・境界**　係数は局所Lipschitzで、上の表示は分母が $1$ 以上なので $0<X_t\le x\Phi_t<\infty$。爆発せず、有限時間で $0$ に到達しない【証明：明示解】。$0$ は自然境界、$\infty$ は流入境界。
- **定常分布と絶滅**　$m(x)\propto x^{2r/\sigma^2-2}e^{-2rx/(\sigma^2K)}$ より
    - **$2r>\sigma^2$**：定常分布が一意に存在し、**ガンマ分布（形状 $2r/\sigma^2-1$、率 $2r/(\sigma^2K)$）**。平均 $K(1-\sigma^2/(2r))<K$、分散 $K^2\sigma^2(2r-\sigma^2)/(4r^2)$。可逆。
    - **$2r<\sigma^2$**：$X_t\to0$ a.s.（絶滅。ただし有限時間では $0$ に到達しない）【証明：$X_t\le x\Phi_t$ と §3.1】。定常分布は $(0,\infty)$ 上に**存在しない**。
    - $2r=\sigma^2$：零再帰的で定常分布は**存在しない**。
    - 密度の形は $\sigma^2<r$ で内部に単峰（最頻値 $K(1-\sigma^2/r)$）、$r\le\sigma^2<2r$ で $0$ に向かって単調増加（$\sigma^2>r$ では発散）。平均が正のまま最頻値が $0$ に移る（ノイズ誘起転移）。
- **別経路の検算**　定常状態で $E[L\log X]=0$、$L\log x=r(1-x/K)-\sigma^2/2$ より $E[X]=K(1-\sigma^2/(2r))$。ガンマ分布の平均と一致する。
- **Itô型とStratonovich型**　$\sigma X\circ dW$ と解釈するとItô型の $r$ が $r+\sigma^2/2$ に変わり、存続条件は $r>0$、定常分布の形状は $2r/\sigma^2$ になる。**絶滅するかどうかという定性的結論が解釈に依存する**。どちらが正しいかは数学ではなくモデル化（ノイズの相関時間と個体群の応答時間の関係、離散世代か連続か）の問題である（Turelli 1977）。
- **遷移密度・モーメント**　遷移密度は初等的な閉形式なし。モーメント方程式は閉じない（$\tfrac{d}{dt}E[X]=rE[X]-\tfrac rKE[X^2]$）。
- **自己相関**　$X$ については閉形式なし。$1/X$ は逆ガンマ型Pearson拡散（§3.5）で、$2r>3\sigma^2$ なら定常自己相関 $e^{-(r-\sigma^2)|\tau|}$。
- **初到達時刻**　閉形式なし（平均は尺度・速度測度の積分で書ける）。
- **生成作用素**　$L=rx(1-x/K)\partial_x+\tfrac12\sigma^2x^2\partial_x^2$。
- **数値解法の注意**　EMは負値を出しうる。$U=\log X$ は加法ノイズのSDE $dU=\{r(1-e^U/K)-\sigma^2/2\}\,dt+\sigma\,dW$ になり、正値性が自動的に保たれる。
- **応用**　環境変動下の個体群、腫瘍増殖（MB5）、確率的Gompertzモデルとの対比。
- **演習の種**　(1) 逆数変換で明示解を導け。(2) $\sigma^2/r$ を $0$ から $3$ まで動かして定常密度の形の変化と絶滅を図示せよ。(3) Itô型とStratonovich型の存続条件の違いを、色つきノイズ（OU過程）で駆動したODEのシミュレーションと比べよ。

### 5.2 分枝拡散と確率ロジスティックモデル（人口学的ノイズ型）

- **方程式と由来**　1個体あたり出生率 $\beta$、死亡率 $\delta+cX$ の出生死滅過程の拡散近似。$r=\beta-\delta$、$K=r/c$、$\sigma^2\approx\beta+\delta$ として

$$
dX=rX\,dt+\sigma\sqrt X\,dW\quad(\text{分枝拡散}),\qquad dX=rX(1-X/K)\,dt+\sigma\sqrt X\,dW\quad(\text{ロジスティック型}).
$$

　【形式的導出：個体数が大きいことが条件。競争による死亡の分散への寄与 $cX^2$ は省いた】
- **状態空間・次元**　$[0,\infty)$。$[\sigma^2]=[X]\mathsf{T}^{-1}$。
- **存在と一意性**　(E3)（ロジスティック型は局所化。$X(1-X/K)\le X$ と比較定理で爆発しない）【引用】。
- **境界**　どちらも $0$ は**流出境界**：有限時間で到達し、吸収される【証明：$0$ の近くで $s\approx$ 定数、$m\approx2/(\sigma^2x)$ より $\Sigma(0)<\infty$、$N(0)=\infty$】。ロジスティック型の $\infty$ は流入境界。
- **分枝拡散の閉形式**　$E[e^{-\lambda X_t}]=e^{-xu_t(\lambda)}$、$u_t(\lambda)=\dfrac{\lambda e^{rt}}{1+\frac{\lambda\sigma^2}{2r}(e^{rt}-1)}$【証明：$v(t,x)=e^{-xu_t}$ が後退方程式 $\partial_tv=Lv$ を満たす条件が $\dot u=ru-\tfrac{\sigma^2}{2}u^2$、$u_0=\lambda$】。$\lambda\to\infty$ として

$$
P_x(X_t=0)=\exp\!\left(-\frac{2rx}{\sigma^2}\,\frac{e^{rt}}{e^{rt}-1}\right),\qquad P_x(\text{絶滅})=\begin{cases}e^{-2rx/\sigma^2}&(r>0)\\1&(r\le0)\end{cases}
$$

　（$r=0$ では $P_x(X_t=0)=e^{-2x/(\sigma^2t)}$）。絶滅確率は尺度関数 $s=e^{-2rx/\sigma^2}$ からも同じ値が出る。$E[X_t]=xe^{rt}$、$\operatorname{Var}(X_t)=x\sigma^2e^{rt}(e^{rt}-1)/r$。遷移分布は $0$ に原子をもつ。
- **ロジスティック型の絶滅**　$S(\infty)=\infty$ なので、どのパラメータでも $P_x(\tau_0<\infty)=1$【証明：$P_x(\tau_0<\tau_\beta)=\frac{S(\beta)-S(x)}{S(\beta)-S(0)}\to1$】。平均絶滅時間は

$$
E_x[\tau_0]=\int_0^xs(y)\int_y^\infty m(z)\,dz\,dy,\qquad s(y)=\exp\!\left\{-\frac{2r}{\sigma^2}\Big(y-\frac{y^2}{2K}\Big)\right\},\quad m=\frac{2}{\sigma^2zs(z)}
$$

　【証明：$T$ を右辺とすると $(T'/s)'=-m$ すなわち $LT=-1$、$T(0)=0$、$T$ は有界。最小の非負解であることは引用】。$x\to\infty$ でも有界である。$K\to\infty$ で $\tfrac1K\log E_x[\tau_0]\to r/\sigma^2$ であり【形式的導出：$\int_0^K2b/a\,dx=rK/\sigma^2$】、Laplaceの方法で前因子まで求めると $E_K[\tau_0]\simeq\dfrac{1}{rK}\sqrt{\dfrac{\pi\sigma^2K}{r}}\;e^{rK/\sigma^2}$ である【形式的導出：内側の積分は $z=K$ のまわりのGauss積分、外側は $\int_0^\infty e^{-2ry/\sigma^2}dy=\sigma^2/(2r)$】。前因子は $K^{-1/2}$ に比例し、$e^{rK/\sigma^2}$ の定数倍では挟めない。
- **定常分布**　$(0,\infty)$ 上には**存在しない**（$\delta_0$ のみ）。ただし絶滅までの時間が指数的に長いので、観測されるのは準定常分布（絶滅していないという条件つきの極限分布）であり、その存在と一意性が知られている【引用：Cattiaux ほか 2009】。
- **遷移密度・初到達時刻の分布**　ロジスティック型は閉形式なし。
- **数値解法の注意**　$0$ の近くでEMは吸収時刻を偏らせる。$X\le0$ で停止する規則を明示する。厳密さが要るなら元の出生死滅過程をGillespie法で扱う。
- **§5.1 との対比**

| | 環境ノイズ $\sigma X\,dW$ | 人口学的ノイズ $\sigma\sqrt X\,dW$ |
|---|---|---|
| $0$ の分類 | 自然（到達不能） | 流出（有限時間で吸収） |
| 絶滅 | $2r<\sigma^2$ のとき漸近的に | 常に確率1、有限時間 |
| 定常分布 | $2r>\sigma^2$ でガンマ | なし（準定常分布） |
| $K$ 依存性 | 存続条件は $K$ によらない | 平均絶滅時間の指数部が $rK/\sigma^2$（前因子は $K^{-1/2}$ に比例） |

- **応用**　小集団の絶滅リスク、腫瘍の初期増殖・治療後の根絶確率（MB5）、感染症の流行初期（分枝過程近似）。
- **演習の種**　(1) $u_t(\lambda)$ を導き、絶滅確率を尺度関数による方法と比べよ。(2) 平均絶滅時間の積分を $K=2,5,10$ で数値計算し、$\exp(rK/\sigma^2)$ との比を調べよ。(3) 分散を $(\beta+\delta)X+cX^2$ とした場合に境界の分類が変わるかを調べよ。

### 5.3 確率Lotka–Volterraモデル

モデルの形によって結論が変わるので、確実に言えることと文献依存のことを分ける。

- **モデル(A)：古典型＋環境ノイズ**　$W_1,W_2$ を独立として

$$
dX=X(\alpha-\beta Y)\,dt+\sigma_1X\,dW_1,\qquad dY=Y(-\gamma+\delta X)\,dt+\sigma_2Y\,dW_2 .
$$

- **確実に言えること（正値性と非爆発）**　係数は $(0,\infty)^2$ で局所Lipschitz。決定論的系の保存量 $V(x,y)=\delta x-\gamma\log x+\beta y-\alpha\log y$ は下に有界で、象限の境界と無限遠で $V\to\infty$ となり、

$$
LV=\tfrac12(\gamma\sigma_1^2+\alpha\sigma_2^2)\quad(\text{定数})
$$

　【証明：直接計算。ドリフト項は $(\delta x-\gamma)(\alpha-\beta y)+(\beta y-\alpha)(\delta x-\gamma)=0$ で消え、Itô補正だけが残る】。(E2) により、解は $(0,\infty)^2$ の中に大域的に一意に存在する。どちらの種も有限時間では絶滅しない。
- **その帰結**　局所化とFatouの補題から $E[V(X_t,Y_t)]\le V(x_0,y_0)+\tfrac t2(\gamma\sigma_1^2+\alpha\sigma_2^2)$。決定論的には保存される $V$ にノイズが一定の割合で「注入」される構造で、§6.3 の減衰のない振動子と同じである。この加熱に対応して、定常分布は存在しない（次項）。
- **定常分布は $(0,\infty)^2$ 上に存在しない**（$\alpha,\beta,\gamma,\delta>0$、$(\sigma_1,\sigma_2)\ne(0,0)$。$V$ の可積分性は仮定しない）【証明】　定常分布 $\pi$ があるとして、$\pi$ から出発する定常過程を考える。
    1. $d\log X=(\alpha-\tfrac{\sigma_1^2}2-\beta Y)\,dt+\sigma_1dW_1$ を $[0,T]$ で積分して $T$ で割る。定常性から $\tfrac1T(\log X_T-\log X_0)\to0$（確率収束）なので $\tfrac1T\int_0^TY\,dt\to(\alpha-\sigma_1^2/2)/\beta$。非負関数に対するBirkhoffのエルゴード定理より、$E_\pi[Y]=(\alpha-\sigma_1^2/2)/\beta<\infty$。同様に $E_\pi[X]=(\gamma+\sigma_2^2/2)/\delta<\infty$。
    2. $Z=\delta X+\beta Y$ とおくと $LZ=\alpha\delta X-\beta\gamma Y$ で、1より $Z$ と $LZ$ は可積分。$[0,R]$ で傾き $1$、$[2R,\infty)$ で定数、$|\varphi_R''|\le C/R$ となる $\varphi_R\in C^2$ をとると、$\varphi_R(Z)$ と確率積分の被積分関数は有界なので $E_\pi[L\varphi_R(Z)]=0$。2階の項は $C'E_\pi[Z;Z>R]\to0$ で抑えられるので、$R\to\infty$ として $E_\pi[LZ]=0$。
    3. ところが1の値を代入すると $E_\pi[LZ]=\tfrac12(\alpha\sigma_2^2+\gamma\sigma_1^2)>0$ となり矛盾する。$\square$
- **文献依存のこと**　モデル(A)の長時間挙動の精密な記述。Khasminskii–Klebaner（2001）は、餌の増加率と捕食者の死亡率に大きさ $\varepsilon$ の独立な白色雑音を入れ、$1/\varepsilon^2$ のオーダーの時間で、振動が大きくなり、ほとんどの時間はどちらかの個体数が指数的に小さくなることを確率平均化法で示した（要旨で確認。定理の仮定は要確認）。
- **モデル(B)：種内競争つき**　$dX=X(\alpha-\eta_1X-\beta Y)dt+\sigma_1XdW_1$ など。正値の大域解が存在することは同様のLyapunov関数で示される【引用：Mao–Marion–Renshaw 2002 はより一般の系でノイズが爆発を抑えることを示す】。内部の定常分布の存在、存続・絶滅の閾値は、ノイズの入り方（$r$ に入るか相互作用係数に入るか、相関の有無）ごとに条件が異なり、個々の論文の仮定に依存する。「ノイズが小さければ共存の定常分布が存在し、大きければ絶滅する」という型の結果が多いが、閾値の式を一般公式として書いてはならない。
- **モデル(C)：反応系からの化学Langevin方程式**　$X\to2X$（率 $\alpha x$）、$X+Y\to2Y$（率 $\beta xy$）、$Y\to\varnothing$（率 $\gamma y$）から導くと、捕食反応が $X$ を1減らし $Y$ を1増やすので、ノイズは**相関する**：

$$
a(x,y)=\begin{pmatrix}\alpha x+\beta xy&-\beta xy\\-\beta xy&\beta xy+\gamma y\end{pmatrix}.
$$

　この型では軸の近くでノイズが $\sqrt X$、$\sqrt Y$ のオーダーになり（§5.2 と同じ局所構造）、軸が有限時間で到達可能な吸収集合になる。有限時間での絶滅が起こりうるという点で、結論は(A)と質的に異なる。
- **解析解・遷移密度・定常分布の閉形式・初到達時刻**　いずれのモデルでも閉形式なし。
- **数値解法の注意**　(A)(B)は $(\log X,\log Y)$ に変換すると加法ノイズになり正値性が保たれる。(C)は §5.2 と同じ境界の問題がある。
- **演習の種**　(1) $LV$ を計算し、(E2) の仮定を確認せよ。(2) (A)をシミュレートし、$V$ の標本平均が時間に比例して増えることを確かめよ。(3) (C)の $a(x,y)$ を化学量論行列から導け。

## 6. 物理系のSDE

物理のSDEでは、ドリフトの構造（勾配か、Hamilton的か、散逸があるか）とノイズの強さの関係（揺動散逸関係）が定常分布を決める。「保存系にノイズだけを加えると定常分布はなく、散逸と釣り合って初めてGibbs分布になる」ことを、線形の例で確かめるのがこの節の目的である。

### 6.1 二重井戸ポテンシャル中の過減衰Langevin方程式

- **方程式と由来**　$\gamma\,dX=-U'(X)\,dt+\sqrt{2\gamma k_BT}\,dW$。無次元化して $U(x)=x^4/4-x^2/2$、$\varepsilon=k_BT$（障壁を単位とする温度に比例）とすると

$$
dX=(X-X^3)\,dt+\sqrt{2\varepsilon}\,dW .
$$

　極小は $x=\pm1$、極大は $x=0$、障壁 $\Delta U=1/4$。双安定スイッチの標準形。
- **存在と一意性**　ドリフトは大域Lipschitzでないが、$(x-y)(b(x)-b(y))=(x-y)^2\{1-(x^2+xy+y^2)\}\le(x-y)^2$ かつ $xb(x)\le x^2$ なので (E4) により大域的な強解が一意に存在する【証明：$x^2+xy+y^2\ge0$】。爆発しない。$\pm\infty$ は流入境界。
- **解析解・遷移密度**　閉形式なし。
- **定常分布**　$p_s(x)\propto e^{-U(x)/\varepsilon}$（二峰性）。常に存在する。可逆。
- **モーメント**　方程式は閉じない（$\tfrac{d}{dt}E[X]=E[X]-E[X^3]$）。定常状態では対称性から $E[X]=0$ だが、これは「典型的な値が $0$」を意味しない。
- **自己相関**　$\varepsilon\ll\Delta U$ では、井戸内の速い緩和（率 $\approx U''(\pm1)=2$）と、井戸間の遅い遷移（率 $\lambda_1\approx2r_K$）の2つの時間スケールに分かれる【形式的導出】。
- **初到達時刻（Kramersの公式）**　$x<\ell$ から $\ell$ への平均初到達時間は

$$
T(x\to\ell)=\frac1\varepsilon\int_x^\ell e^{U(y)/\varepsilon}\int_{-\infty}^ye^{-U(z)/\varepsilon}\,dz\,dy
$$

　【証明：$LT=-1$、$T(\ell)=0$、$-\infty$ が流入境界であることから定まる解】。$\varepsilon\to0$ でLaplaceの方法を使うと【形式的導出】

$$
T(-1\to0)\simeq\frac{\pi}{\sqrt{U''(-1)\,|U''(0)|}}\,e^{\Delta U/\varepsilon}=\frac{\pi}{\sqrt2}e^{1/(4\varepsilon)},\qquad T(-1\to1)\simeq2\,T(-1\to0).
$$

　次元つきでは遷移率 $r_K=\dfrac{\sqrt{U''(x_{\min})|U''(x_{\max})|}}{2\pi\gamma}e^{-\Delta U/(k_BT)}$（Kramers 1940）。相対誤差は $O(\varepsilon)$ で、$\varepsilon=0.03$ でも約5%ある（§8）。初到達時刻の分布は $\varepsilon\to0$ で指数分布に近づく【引用】。
- **生成作用素とFP**　$L=-U'\partial_x+\varepsilon\partial_x^2$、$\partial_tp=\partial_y(U'p)+\varepsilon\partial_y^2p$。
- **数値解法の注意（重要）**　陽的EMは、$|x|>\sqrt{1+2/\Delta}$ で決定論的部分 $x\mapsto x+\Delta(x-x^3)$ が $|x|$ を増大させ発散する【証明：$|x+\Delta(x-x^3)|>|x|\iff\Delta(x^2-1)>2$】。Gaussノイズはこの領域に正の確率で入るので、超線形に増大する係数に対しては、EM近似のモーメントが刻み幅 $\Delta\to0$ で真の値に収束せず発散する【引用：Hutzenthaler–Jentzen–Kloeden 2011】。対処は tamed Euler（ドリフト増分を $\Delta b/(1+\Delta|b|)$ に置き換える。同 2012）、陰的Euler、打ち切りEM。発散の確率は小さいので短い試行では気づかない。
- **応用**　化学反応速度、双安定な遺伝子スイッチと細胞運命（MB3）、確率共鳴。ただしGRNの力学は一般に勾配系ではなく、$p_s\propto e^{-U/\varepsilon}$ という形は期待できない（§6.5、準ポテンシャル）。
- **演習の種**　(1) $T(-1\to0)$ を数値積分し、$\varepsilon=0.1,0.05,0.03$ でKramersの公式との比を求めよ。(2) $\Delta=0.4$ で初期値 $x=3$ から陽的EMと tamed Euler を走らせよ。(3) 非対称な $U=x^4/4-x^2/2+hx$ で、両方向の遷移率の比が $e^{-(U(x_+)-U(x_-))/\varepsilon}$ に（前因子を除き）なることを詳細釣り合いから説明せよ。

### 6.2 低減衰Langevin方程式と確率調和振動子

- **方程式と由来**　$dX=V\,dt$、$m\,dV=-\gamma V\,dt-U'(X)\,dt+\sqrt{2\gamma k_BT}\,dW$。Newtonの運動方程式に、熱浴からの摩擦とランダム力を加えたもの。ノイズの強さ $2\gamma k_BT$ が摩擦係数と温度で決まるのが揺動散逸関係。
- **状態空間・次元**　$\mathbb{R}^2$（位相空間）。$[\gamma]=\mathsf{M}\mathsf{T}^{-1}$、$[k_BT]=$ エネルギー。ノイズは $V$ にしか入らない（退化）。
- **存在と一意性**　$U'$ が局所Lipschitzで $U$ が下に有界かつ $U\to\infty$ なら、$H=\tfrac12mv^2+U(x)$ に対し $LH=-\gamma v^2+\gamma k_BT/m\le\gamma k_BT/m$ なので (E2) により大域解【証明：直接計算】。
- **定常分布**　$e^{-U/(k_BT)}$ が可積分なら Gibbs分布 $p_s\propto\exp\{-H(x,v)/(k_BT)\}$【証明：$L^*$ のうちHamilton流の部分は $H$ の関数を保ち、残りは $V$ のOU過程で $N(0,k_BT/m)$ が定常】。位置の周辺分布は過減衰の場合（§6.1）と同じである。
- **可逆性（誤りやすい）**　$J_s=(v\,p_s,\,-U'p_s/m)\ne0$ で、§1.7 の意味では可逆でない。しかし熱平衡であり、**速度の符号を反転させる時間反転**のもとで可逆である（一般化された詳細釣り合い）。「$J_s\ne0$ ならば非平衡」は、速度のような奇の変数があると成り立たない。
- **調和振動子**　$U=\tfrac12m\omega_0^2x^2$ のとき §2.3 の形で $A=\begin{pmatrix}0&1\\-\omega_0^2&-\Gamma\end{pmatrix}$、$\Sigma=\begin{pmatrix}0\\\sqrt{2\gamma k_BT}/m\end{pmatrix}$、$\Gamma=\gamma/m$。Lyapunov方程式の解は

$$
S=\operatorname{diag}\!\left(\frac{k_BT}{m\omega_0^2},\ \frac{k_BT}{m}\right)
$$

　（エネルギー等分配）【証明：代入】。$AS$ は対称でないが、$\epsilon=\operatorname{diag}(1,-1)$ として $AS=\epsilon(AS)^\top\epsilon$ が成り立つ。$(A,\Sigma)$ は可制御なので、$D$ が退化していても遷移密度は滑らかなGauss密度である。
- **自己相関とスペクトル**　$\omega_0>\Gamma/2$（低減衰）で $\omega_1=\sqrt{\omega_0^2-\Gamma^2/4}$ として

$$
C_{xx}(\tau)=\frac{k_BT}{m\omega_0^2}e^{-\Gamma|\tau|/2}\left[\cos\omega_1\tau+\frac{\Gamma}{2\omega_1}\sin\omega_1|\tau|\right],\qquad S_{xx}(\omega)=\frac{2\gamma k_BT/m^2}{(\omega_0^2-\omega^2)^2+\Gamma^2\omega^2}
$$

　【証明：$C(\tau)=e^{A\tau}S$ の $(1,1)$ 成分は、$\ddot x+\Gamma\dot x+\omega_0^2x=0$、$x(0)=1,\dot x(0)=0$ の解に $S_{11}$ を掛けたもの】。$\omega_0<\Gamma/2$ では振動せず2つの指数関数の和になる。
- **過減衰極限**　$\gamma\to\infty$（時間を $\gamma$ 倍に伸ばす）または $m\to0$ で、位置の過程は $\gamma\,dX=-U'dt+\sqrt{2\gamma k_BT}\,dW$ の解に収束する（Smoluchowski–Kramers近似）【引用】。$\gamma$ が位置に依存する場合は極限に付加的なドリフトが現れる【引用】ので、定数の場合の結果をそのまま使ってはならない。
- **遷移密度・初到達時刻**　調和の場合の遷移密度はGauss（閉形式）。一般の $U$ では閉形式なし。位置の初到達時刻は調和の場合も閉形式なし。
- **生成作用素とFP（Klein–Kramers方程式）**　$L=v\partial_x-\tfrac{U'}{m}\partial_v-\Gamma v\partial_v+\tfrac{\gamma k_BT}{m^2}\partial_v^2$。
- **数値解法の注意**　EMは低摩擦でエネルギーを系統的に誤る。分割法（Hamilton部分をシンプレクティックに、OU部分を厳密に解く。BAOABなど。Leimkuhler–Matthews）を使う。
- **応用**　PH7、分子動力学の温度制御、MCMC（underdamped Langevinサンプラー）。
- **演習の種**　(1) $S$ をLyapunov方程式から求め、ノイズ強度を $2\gamma k_BT$ から変えると等分配が破れることを確かめよ。(2) $C_{xx}$ のFourier変換が $S_{xx}$ になること、$\tfrac1{2\pi}\int S_{xx}d\omega=k_BT/(m\omega_0^2)$ を確かめよ。(3) Gibbs分布が $L^*p=0$ を満たすことを一般の $U$ で示せ。

### 6.3 減衰のない振動子＋加法ノイズ（保存系＋ノイズ）

- **方程式**　$dX=V\,dt$、$dV=-\omega^2X\,dt+\sigma\,dW$。
- **存在と一意性・解**　(E1)。線形でGauss過程（$A$ の固有値は $\pm i\omega$ で安定でない）。
- **エネルギー**　$H=\tfrac12(V^2+\omega^2X^2)$ について $dH=\sigma V\,dW+\tfrac{\sigma^2}{2}dt$ なので

$$
E[H_t]=H_0+\tfrac{\sigma^2}{2}t
$$

　【証明：Itôの公式。$V$ はGaussで2次モーメント有限なので確率積分は真のマルチンゲール】。エネルギーは線形に増大し続ける。
- **定常分布**　**存在しない**（Lebesgue測度は不変だが正規化できない）。§6.2 との違いは摩擦の有無だけで、摩擦項 $-\gamma V\,dt$ を加えれば $E[H]$ は $\sigma^2/(2\gamma)$ に飽和する（単位質量。§2.3 のLyapunov方程式から $S=\operatorname{diag}(\sigma^2/(2\gamma\omega^2),\sigma^2/(2\gamma))$）。ノイズによる加熱と散逸による冷却の釣り合いが定常分布を作る。
- **数値解法の注意**　陽的EMでは1ステップごとに $E[H_{n+1}]=(1+\omega^2\Delta^2)E[H_n]+\sigma^2\Delta/2$ となり【証明：直接計算】、エネルギーが指数的に増える誤った挙動を示す。シンプレクティックEuler（$V$ を先に更新し、その値で $X$ を更新）は線形増大を再現する。長時間シミュレーションでは「構造を保つスキーム」が精度の次数より重要になる。
- **応用**　構造保存型数値解法の試験問題。§5.3(A) の理解。
- **演習の種**　(1) $E[H_t]$ を導け。(2) EMの1ステップのエネルギー増幅率を導け。(3) 一般のHamilton系 $H=p^2/(2m)+U(q)$ で運動量に加法ノイズを加えたとき $\tfrac{d}{dt}E[H]=\sigma^2/(2m)$ を示せ。

### 6.4 Kubo振動子（乗法ノイズで位相がゆらぐ振動子）

- **方程式と由来**　複素数値 $Z$ について $dZ=i\omega Z\,dt+i\sigma Z\circ dW$（Stratonovich型）。振動数が白色雑音でゆらぐ振動子（Kuboによるスペクトル線形状の確率理論の、白色雑音極限）。Itô型では $dZ=(i\omega-\sigma^2/2)Z\,dt+i\sigma Z\,dW$。
- **解析解**　$Z_t=Z_0\exp\{i(\omega t+\sigma W_t)\}$。**$|Z_t|=|Z_0|$ が道ごとに保存される**【証明：Stratonovich型では通常の連鎖律が使える】。
- **状態空間**　円周 $\{|z|=|Z_0|\}$（保存量の等位集合）。
- **モーメント・自己相関**　$E[Z_t]=Z_0e^{i\omega t-\sigma^2t/2}$。振幅は保存されるのに平均は減衰する（位相の拡散による脱位相）。$E[Z_t\overline{Z_0}]=|Z_0|^2e^{i\omega t-\sigma^2|t|/2}$ で、スペクトルは中心 $\omega$、半値半幅 $\sigma^2/2$ のLorentz型。
- **定常分布**　各円周上の一様分布が不変。半径ごとに不変分布があるので、$\mathbb{C}$ 全体では**一意でない**（保存量があるとエルゴード的でない）。
- **数値解法の注意**　Itô型にEMを適用すると $E|Z_{n+1}|^2=|Z_n|^2(1+\omega^2\Delta^2+\sigma^4\Delta^2/4)$ で半径が系統的に増える【証明：直接計算】。陰的中点則（Stratonovich型の離散化）は2次の保存量を保つ。
- **応用**　構造保存型スキームの試験問題、磁気共鳴・分光の線形、位相振動子の位相拡散。
- **演習の種**　(1) Itô型への変換を導け。(2) EMで半径が増えることを確かめ、中点則と比べよ。(3) 振動数ゆらぎをOU過程にしたとき、スペクトルがGauss型からLorentz型へ移る（運動による尖鋭化）ことを調べよ。

### 6.5 保存系・散逸系・勾配系の整理

拡散行列を $a=2\varepsilon I$ とする。

| ドリフトの構造 | 定常分布 | 可逆性 | 例 |
|---|---|---|---|
| 勾配系 $b=-\nabla U$ | $\propto e^{-U/\varepsilon}$（可積分のとき） | 可逆 | §2.2、§6.1 |
| 勾配＋回転 $b=-\nabla U+c$、$\nabla\!\cdot c=0$、$c\cdot\nabla U=0$ | $\propto e^{-U/\varepsilon}$（同じ） | 非可逆、$J_s=c\,p_s$ | §2.3 の演習(1)、下の例 |
| Hamilton系＋摩擦＋熱ノイズ | Gibbs分布 | 速度反転のもとで可逆 | §6.2 |
| Hamilton系＋ノイズのみ | 存在しない（加熱） | — | §6.3、§5.3(A) |
| 保存量をもつ乗法ノイズ | 等位集合ごとに存在、一意でない | — | §6.4 |
| 一般の非勾配系 | 存在しても閉形式なし | 非可逆 | GRNの多く |

2行目は【証明：$L^*e^{-U/\varepsilon}$ への $c$ の寄与は $-\nabla\!\cdot(ce^{-U/\varepsilon})=-e^{-U/\varepsilon}(\nabla\!\cdot c-c\cdot\nabla U/\varepsilon)=0$】。最後の行では、$\varepsilon\to0$ で $p_s\asymp e^{-\Phi/\varepsilon}$ となる準ポテンシャル $\Phi$ が $U$ の役割を引き継ぐが、$\Phi$ は一般に滑らかでなく、$b=-\nabla\Phi+c$ と分解したときの $c$ は消えない（Freidlin–Wentzell理論のノートを参照）。

**例：ノイズつきHopf標準形（Stuart–Landau振動子）**　$dZ=(\mu+i\omega-|Z|^2)Z\,dt+\sigma\,dW^{\mathbb{C}}$、$W^{\mathbb{C}}=W_1+iW_2$。実座標では $U=-\mu r^2/2+r^4/4$、$c=\omega(-y,x)$、$\varepsilon=\sigma^2/2$ で2行目に当たり、

$$
p_s(x,y)\propto\exp\!\left(\frac{\mu r^2-r^4/2}{\sigma^2}\right),\qquad r^2=x^2+y^2
$$

【証明：$c$ は発散がなく、$U$ が動径関数なので $c\cdot\nabla U=0$】。定常分布は $\omega$ によらないが、$\omega\ne0$ なら確率流が円周に沿って回り、非可逆である。$\mu>0$ では半径 $\sqrt\mu$ のリミットサイクルのまわりに集中し、$\mu<0$ では原点に単峰。**定常分布だけを見ても振動の有無（$\omega$）は分からない**。生物の振動子（概日時計、細胞周期）のデータ解析で、スナップショットの分布と時系列の情報量が違うことの原型である。

## 7. 全SDEの比較表

「可逆性」は定常分布が存在する場合の定常過程について述べる。「遷移密度」は閉形式の有無。

| SDE | 状態空間 | 定常分布 | 可逆性 | 遷移密度 | 境界 |
|---|---|---|---|---|---|
| ドリフトつきBrown運動（§2.1） | $\mathbb{R}$ | 存在しない | — | あり（正規） | $\pm\infty$ 自然 |
| OU（§2.2） | $\mathbb{R}$ | $\kappa>0$ で $N(\theta,\sigma^2/(2\kappa))$ | 可逆 | あり（正規） | $\pm\infty$ 自然 |
| 多変量OU（§2.3） | $\mathbb{R}^n$ | $A$ 安定で $N(0,S)$、$AS+SA^\top+D=0$ | $AS$ 対称のときのみ可逆 | あり（正規） | — |
| Brown橋（§2.4） | $\mathbb{R}$、$t<T$ | 定義されない | — | あり（正規） | 終端 $t=T$ で固定 |
| 幾何Brown運動（§3.1） | $(0,\infty)$ | 存在しない | — | あり（対数正規） | $0,\infty$ 自然 |
| CIR（§3.2） | $[0,\infty)$ | ガンマ（$2\kappa\theta/\sigma^2$、率 $2\kappa/\sigma^2$） | 可逆 | あり（非心カイ二乗） | $0$：$2\kappa\theta\ge\sigma^2$ で到達不能、未満で瞬間反射 |
| 2乗Bessel（§3.3） | $[0,\infty)$ | 存在しない（$\delta=0$ では $\delta_0$ のみ） | — | あり（非心カイ二乗） | $0$：$\delta=0$ 流出、$0<\delta<2$ 正則、$\delta\ge2$ 流入 |
| CEV、$\mu=0$（§3.4） | $[0,\infty)$ | 存在しない | — | あり（BESQ経由） | $\gamma$ による |
| Pearson族（§3.5） | 型による | Pearson分布族 | 可逆 | 型による | 型による |
| 遺伝子発現CLE（§3.6） | $[-k/\gamma,\infty)$ | 平行移動したガンマ | 可逆 | あり（非心カイ二乗） | $-k/\gamma$：$4k\ge\gamma$ で到達不能 |
| Wright–Fisher（§4.1） | $[0,1]$ | $\theta_1,\theta_2>0$ で $\propto x^{\theta_1-1}(1-x)^{\theta_2-1}e^{2\alpha x}$ | 可逆 | $\alpha=0$ で級数、$\alpha\ne0$ でなし | 各端：$\theta_i=0$ 流出、$<1$ 正則、$\ge1$ 流入 |
| ロジスティック・環境ノイズ（§5.1） | $(0,\infty)$ | $2r>\sigma^2$ でガンマ（$2r/\sigma^2-1$、率 $2r/(\sigma^2K)$）。他は存在しない | 可逆 | なし（道の明示解はあり） | $0$ 自然、$\infty$ 流入 |
| 分枝拡散（§5.2） | $[0,\infty)$ | 存在しない（$\delta_0$ のみ） | — | Laplace変換が閉形式（$0$ に原子） | $0$ 流出 |
| ロジスティック・人口学的ノイズ（§5.2） | $[0,\infty)$ | 存在しない（準定常分布あり） | — | なし | $0$ 流出、$\infty$ 流入 |
| 確率Lotka–Volterra (A)（§5.3） | $(0,\infty)^2$ | 存在しない | — | なし | 軸に到達しない |
| 二重井戸（§6.1） | $\mathbb{R}$ | $\propto e^{-U/\varepsilon}$ | 可逆 | なし | $\pm\infty$ 流入 |
| 低減衰Langevin（§6.2） | $\mathbb{R}^2$ | Gibbs分布 | 速度反転のもとで可逆 | 調和ならあり（Gauss） | — |
| 減衰なし振動子＋加法ノイズ（§6.3） | $\mathbb{R}^2$ | 存在しない | — | あり（Gauss） | — |
| Kubo振動子（§6.4） | 円周 | 円周ごとに一様（全体では一意でない） | $\omega\ne0$ で非可逆 | あり（位相が正規） | — |
| Stuart–Landau（§6.5） | $\mathbb{R}^2$ | $\propto\exp\{(\mu r^2-r^4/2)/\sigma^2\}$ | $\omega\ne0$ で非可逆 | なし | — |

表から読み取れる一般的な教訓：(i) 閉形式の遷移密度をもつのは、Gauss型と、2乗Bessel過程に帰着するものにほぼ限られる。(ii) 定常分布の閉形式は、1次元（常に $J=0$ が解ける）と、勾配・Hamilton構造をもつ多次元系に限られる。(iii) 定常分布が存在しない理由は、過渡性、零再帰、吸収、加熱の4種類があり、区別して述べる必要がある。

## 8. 検証状況

検算スクリプトは2本（SymPy・mpmath・SciPyによる記号計算と数値積分、NumPyによるモンテカルロ）。リポジトリの外の作業領域で実行した。

**記号計算または高精度数値で確認した主張**

- 定常密度が $-(bp)'+\tfrac12(ap)''=0$ を満たすこと：CIR、Wright–Fisher（選択つき）、Jacobi、ロジスティック（環境ノイズ）、遺伝子発現CLE、Student型・逆ガンマ型Pearson拡散、二重井戸、Stuart–Landauの動径方程式。すべて残差 $0$。
- OUの遷移密度がFP方程式を満たすこと、スペクトル密度 $\sigma^2/(\kappa^2+\omega^2)$。
- BESQの遷移密度：前進・後退方程式の残差（30桁精度の数値微分で $10^{-30}$ 以下）、全積分 $=1$、SciPyの非心カイ二乗密度との一致。CIRの遷移密度：前進方程式の残差（$2\kappa\theta/\sigma^2=2$ と $0.4$ の両方）、平均・分散の2通りの式の一致。
- 多変量OU：Lyapunov方程式と積分表示の一致、勾配型 $A=-\tfrac12DH$ で $S=H^{-1}$・$AS$ 対称・$AD=DA^\top$、$Q$ の反対称性、エントロピー生成率の3つの式の一致、勾配型で $0$。
- 調和振動子：$S$ の等分配、$AS=\epsilon(AS)^\top\epsilon$、$C_{xx}(\tau)$ の式と $e^{A\tau}S$ の一致、$\tfrac1{2\pi}\int S_{xx}=k_BT/(m\omega_0^2)$、可制御性の階数。
- Wright–Fisher：固定確率と平均吸収時間がODEを満たすこと、$Lx^n$ の最高次係数（$n=1,\dots,4$）、尺度密度。
- 二重井戸：平均初到達時間の2重積分とKramersの公式の比（$\varepsilon=0.08,0.05,0.03$ で $1.14,1.10,1.05$。$1$ に近づく）、EMの不安定閾値 $\sqrt{1+2/\Delta}$。
- 初到達時刻：OUの平均水準への到達の分布関数（密度の数値積分と一致）、$\mu<0$ のBrown運動の到達確率 $e^{2\mu(\ell-x)/\sigma^2}$、$\mu>0$ の平均と分散。
- Itôの公式の代数：ロジスティックの逆数変換、CIRのLamperti変換、CEVからBESQへの変換と次元 $(1-2\gamma)/(1-\gamma)$、分枝拡散の $u_t(\lambda)$、Lotka–Volterraの $LV$、Brown橋の共分散、幾何Brown運動の $Lx^p$、遺伝子発現CLEのキュムラント。

**モンテカルロで確認した主張**

- ロジスティック（環境ノイズ）の明示解：同じBrown運動の道でMilstein法と比較し、$T=5$ で4桁一致。定常分布：$r=1,K=10,\sigma=0.5$ で標本平均・分散 $8.77,\ 11.00$（理論 $8.75,\ 10.94$）。$2r<\sigma^2$ での絶滅（$t=60$ で中央値 $4\times10^{-6}$）。
- CIR：full truncation EMと非心カイ二乗分布の比較。$2\kappa\theta/\sigma^2=2$ ではKolmogorov–Smirnov統計量 $0.003$。$0.4$ では $0.019$ で、平均・分散は1%以内で一致するが、$0$ 付近の離散化の偏りが見える（厳密サンプリングとの比較は未実施）。
- Wright–Fisher：$M=400$ の離散連鎖で、時間スケールの規約（$\theta_1=2Mv$、$\theta_2=2Mu$、$\alpha=Ms$、時間単位 $M$ 世代）を確認。定常平均 $0.460$（理論 $0.462$）、中立時のBeta分布、固定確率 $0.207,\ 0.524$（Kimuraの式 $0.210,\ 0.522$）、中立の平均吸収時間 $1.21$（理論 $1.22$）。
- OUの平均水準への初到達時刻：分布関数が離散監視の偏りの範囲で一致。
- ロジスティック（人口学的ノイズ）：$r=1,K=2,\sigma=1$ で全標本が絶滅、平均絶滅時間 $7.97\pm0.17$、$12.37\pm0.17$（積分公式 $7.79$、$12.35$）。
- 幾何Brown運動：$\mu=0.1,\sigma=1,t=40$ で、厳密な平均 $54.6$ に対し $4\times10^5$ 標本の標本平均は $11.9$、中央値 $10^{-7}$。
- 減衰なし振動子：$E[H]$ の線形増大（理論 $6.90$、シンプレクティックEuler $6.91$）、陽的EMのエネルギー増幅（$11.92$、予測 $11.95$）。

**査読と第三者検証で追加確認した主張**（詳細は `00_学習管理/総合強化計画/レビュー/査読_E3_カタログとSPDE.md`）

- 境界分類の表：$\Sigma,N$ の数値積分による収束・発散の判定。
- §3.4 の $E[X_t]$：$0$ で消えるBrown運動の密度からの求積で一致。
- CIRの時間変更によるBESQ表示：係数の一致。
- §3.2：$2\kappa\theta/\sigma^2=0.4$ でも、厳密な遷移がガンマ分布を保つこと。
- §5.2 の前因子：$r=\sigma=1$、$K=20,40,80,160$ で数値積分と漸近式の比 $1.055,1.026,1.013,1.006$。
- Kramersの公式の $O(\varepsilon)$ の誤差と $\lambda_1\approx2r_K$：数値計算で一致。

**未検証の主張（文献に基づく、または手計算のみ）**

- §1.2 の存在・一意性定理の正確な仮定（特に (E3) の一般形と (E4)）、Tanaka・Girsanovの反例。
- §1.4 の再帰性とエルゴード定理の主張、$2r=\sigma^2$ での零再帰性。
- BESQの加法性、Bessel過程の $\delta\le1$ での記述。
- $\mu\ne0$ のCEVの遷移密度。
- Pearson拡散の6分類と、$a_2>0$ でのスペクトルの記述、Fisher–Snedecor型の詳細。
- Wright–Fisher拡散への収束定理、Jacobi多項式が固有関数であること。
- 準定常分布の存在と一意性、平均絶滅時間の式が最小の非負解であること。
- §5.3 の文献依存とした部分すべて。
- 初到達時刻の指数分布への収束。
- EMのモーメント発散の定理の正確な主張（引用のみ）。Smoluchowski–Kramers近似と、位置依存摩擦での付加ドリフト。
- 多変量OUのエントロピー生成率の「定義」の部分（代数的な等式は確認済み）。
- 書誌で「要確認」としたもの（§10）。

## 9. 後続モデルへの指示

**このノートの展開先**

- PR4（Itô解析とSDE基礎）：§2.1〜§2.2、§3.1、§5.1 を「解けるSDE」の章の例題にする。§1.5 の線形SDEの公式は定理として本文に置き、補正項 $-\beta d$ の落とし穴を演習にする。数値解法の章では §3.1（負値と2乗平均安定性）、§3.2（full truncation）、§6.1（EMの発散と tamed Euler）、§6.3〜§6.4（構造保存）を、それぞれ「何が壊れるか」の実例として使う。
- PR5（SDEの確率論）：§1.2 の4定理と3つの反例を「解の概念」の章の骨格にする。§1.3〜§1.4 は「1次元拡散の完全な理論」として1章を立て、BESQ → CIR → Wright–Fisher の順で境界分類を演習させる。§3.4 の反例は「局所マルチンゲール」の節に置く。
- PR6（FP方程式）：§1.1、§1.7、§2.3、§6.5 を「定常解と可逆性」の章に。各SDEの固有関数展開（Hermite、Laguerre、Jacobi）は「スペクトル理論」の章の例にする。境界条件（§1.3 の注意2点）は独立した節にする。
- PR9（推測）：閉形式の遷移密度をもつSDE（§7 の表）は厳密な尤度の例。もたないSDE（§5.1、§6.1）は近似尤度・推定関数の動機づけ。§3.5 の「自己相関では拡散係数を識別できない」、§2.3 の「定常分布だけでは $A$ を識別できない」、§6.5 の「定常分布からは $\omega$ が分からない」は識別可能性の章の3つの基本例にする。
- PH7：§6 全体。MB2：§3.6、§5。SV4：§2.1（逆Gauss）、§2.2（OUの初到達）、§5.2（絶滅時間）。

**章に展開するときの構成案**　各SDEを1節とし、このノートの項目順を保つ。ただし参考書では (a) 冒頭に軌道のシミュレーション図を置く、(b)【引用】とした主張のうち学部〜修士の範囲で証明できるもの（OUの初到達、分枝拡散のLaplace変換、境界分類の計算）は証明を本文に書く、(c) §7 の比較表を章末のまとめにする。

**追加すべき演習・数値実験**

1. 境界分類の数値確認：$\Sigma(l),N(l)$ を数値積分し、パラメータを動かして有限・無限の切り替わりを見る（発散は積分下限を $10^{-k}$ として $k$ 依存性で判定する）。
2. CIRの3つのスキーム（full truncation、反射、厳密サンプリング）の弱誤差の比較。$2\kappa\theta/\sigma^2\in\{0.2,0.5,1,2\}$。
3. $dX=X^2dW$ のシミュレーションで $E[X_t]$ が減少することの確認（刻み幅と打ち切りへの依存性に注意）。
4. CME（Gillespie法）・CLE・線形ノイズ近似の比較を $k/\gamma=1,10,100$ で行い、負値の確率を報告する。
5. 二重井戸の遷移時間の分布が指数分布になることの確認と、tamed Eulerと陰的Eulerの比較。
6. 多変量OUで、同じ $S$ をもち $Q$ が異なる2つの系の軌道と相互相関関数 $C_{12}(\tau)-C_{21}(\tau)$ の比較。

**注意点**

- Wright–Fisherの公式を別の文献から追加するときは、§4.1 の規約表と必ず照合する。$\theta$ の因子2と時間単位の違いによる誤りが最も起きやすい。
- 「Feller条件」は $2\kappa\theta\ge\sigma^2$（等号を含む）。「定常分布が存在する条件」とは別物で、CIRの定常分布はFeller条件が破れていても存在する。
- 「絶滅」という語は、§5.1 では $t\to\infty$ での $0$ への収束、§5.2 では有限時間での吸収を指す。本文では必ずどちらかを明示する。
- 確率Lotka–Volterraについて、閾値の公式を一般的な形で書かない。引用する論文のモデル式を必ず併記する。
- 「$J_s\ne0$ ならば非平衡」は速度変数を含む系では誤り（§6.2）。
- Stratonovich型を使うときは $\circ\,dW$ と書き、Itô型への変換式をその場に書く。
- このノートで扱わなかった重要な例：telegraphモデル（区分的決定論的Markov過程・切り替え拡散）、ジャンプ拡散、Dyson Brown運動・Wishart過程、球面・円周上のBrown運動、Heston等の多因子モデル、分数Brown運動駆動のOU過程。前の2つは「特殊な確率微分方程式の体系」のノートの範囲である。

## 10. 参考文献

書誌に確信がもてないものには「要確認」を付した。

**教科書・ハンドブック**

- I. Karatzas, S. E. Shreve, *Brownian Motion and Stochastic Calculus*, 2nd ed., Springer, 1991.（§5.2〜5.5：Yamada–Watanabe、1次元拡散、Fellerの判定）
- D. Revuz, M. Yor, *Continuous Martingales and Brownian Motion*, 3rd ed., Springer, 1999.（第IX章：SDE、第XI章：Bessel過程）
- S. Karlin, H. M. Taylor, *A Second Course in Stochastic Processes*, Academic Press, 1981.（第15章：拡散過程、境界分類）
- N. Ikeda, S. Watanabe, *Stochastic Differential Equations and Diffusion Processes*, 2nd ed., North-Holland / Kodansha, 1989.
- B. Øksendal, *Stochastic Differential Equations*, 6th ed., Springer, 2003.
- S. N. Ethier, T. G. Kurtz, *Markov Processes: Characterization and Convergence*, Wiley, 1986.（第10章：遺伝モデルの拡散近似）
- A. N. Borodin, P. Salminen, *Handbook of Brownian Motion — Facts and Formulae*, 2nd ed., Birkhäuser, 2002.
- R. Khasminskii, *Stochastic Stability of Differential Equations*, 2nd ed., Springer, 2012.
- X. Mao, *Stochastic Differential Equations and Applications*, 2nd ed., Horwood, 2007.
- C. Prévôt, M. Röckner, *A Concise Course on Stochastic Partial Differential Equations*, Lecture Notes in Mathematics 1905, Springer, 2007.（単調係数のSDE）
- P. E. Kloeden, E. Platen, *Numerical Solution of Stochastic Differential Equations*, Springer, 1992.
- P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer, 2004.（CIRの厳密サンプリング）
- C. Gardiner, *Stochastic Methods*, 4th ed., Springer, 2009.
- H. Risken, *The Fokker–Planck Equation*, 2nd ed., Springer, 1989.
- G. A. Pavliotis, *Stochastic Processes and Applications*, Springer, 2014.
- W. Horsthemke, R. Lefever, *Noise-Induced Transitions*, Springer, 1984.
- B. Leimkuhler, C. Matthews, *Molecular Dynamics*, Springer, 2015.
- W. J. Ewens, *Mathematical Population Genetics I*, 2nd ed., Springer, 2004.
- A. Etheridge, *Some Mathematical Models from Population Genetics*, Lecture Notes in Mathematics 2012, Springer, 2011.
- 舟木直久『確率微分方程式』岩波書店, 2005.
- 渡辺信三『確率微分方程式』産業図書, 1975.

**論文**

- G. E. Uhlenbeck, L. S. Ornstein, On the theory of the Brownian motion, *Physical Review* 36 (1930), 823–841.
- H. A. Kramers, Brownian motion in a field of force and the diffusion model of chemical reactions, *Physica* 7 (1940), 284–304.
- W. Feller, Two singular diffusion problems, *Annals of Mathematics* 54 (1951), 173–182.
- M. Kimura, On the probability of fixation of mutant genes in a population, *Genetics* 47 (1962), 713–719.
- R. Kubo, Stochastic Liouville equations, *Journal of Mathematical Physics* 4 (1963), 174–183.
- T. Yamada, S. Watanabe, On the uniqueness of solutions of stochastic differential equations, *Journal of Mathematics of Kyoto University* 11 (1971), 155–167.
- M. Turelli, Random environments and stochastic calculus, *Theoretical Population Biology* 12 (1977), 140–178.
- J. C. Cox, J. E. Ingersoll, S. A. Ross, A theory of the term structure of interest rates, *Econometrica* 53 (1985), 385–407.
- P. Hänggi, P. Talkner, M. Borkovec, Reaction-rate theory: fifty years after Kramers, *Reviews of Modern Physics* 62 (1990), 251–341.
- D. T. Gillespie, The chemical Langevin equation, *Journal of Chemical Physics* 113 (2000), 297–306.
- X. Mao, G. Marion, E. Renshaw, Environmental Brownian noise suppresses explosions in population dynamics, *Stochastic Processes and their Applications* 97 (2002), 95–110.
- A. Göing-Jaeschke, M. Yor, A survey and some generalizations of Bessel processes, *Bernoulli* 9 (2003), 313–349.
- A. Lambert, The branching process with logistic growth, *Annals of Applied Probability* 15 (2005), 1506–1535.
- J. L. Forman, M. Sørensen, The Pearson diffusions: a class of statistically tractable diffusion processes, *Scandinavian Journal of Statistics* 35 (2008), 438–465.
- P. Cattiaux, P. Collet, A. Lambert, S. Martínez, S. Méléard, J. San Martín, Quasi-stationary distributions and diffusion models in population dynamics, *Annals of Probability* 37 (2009), 1926–1969.
- R. Lord, R. Koekkoek, D. van Dijk, A comparison of biased simulation schemes for stochastic volatility models, *Quantitative Finance* 10 (2010), 177–194.
- M. Hutzenthaler, A. Jentzen, P. E. Kloeden, Strong and weak divergence in finite time of Euler's method for stochastic differential equations with non-globally Lipschitz continuous coefficients, *Proceedings of the Royal Society A* 467 (2011), 1563–1576.
- M. Hutzenthaler, A. Jentzen, P. E. Kloeden, Strong convergence of an explicit numerical method for SDEs with nonglobally Lipschitz continuous coefficients, *Annals of Applied Probability* 22 (2012), 1611–1641.
- D. Schnoerr, G. Sanguinetti, R. Grima, The complex chemical Langevin equation, *Journal of Chemical Physics* 141 (2014), 024103.（負値の問題）
- P. A. Jenkins, D. Spanò, Exact simulation of the Wright–Fisher diffusion, *Annals of Applied Probability* 27 (2017), 1478–1509.
- M. Zakai, J. Snyders, Stationary probability measures for linear differential equations driven by white noise, *Journal of Differential Equations* 8 (1970), 27–33.
- R. Z. Khasminskii, F. C. Klebaner, Long term behavior of solutions of the Lotka–Volterra system under small random perturbations, *Annals of Applied Probability* 11 (2001), 952–963.
