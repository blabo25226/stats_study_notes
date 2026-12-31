# 執筆スタイルガイド（数理生物学の逆問題、MB6）

正本は `parts/*.tex`。`数理生物学の逆問題.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。目安の時間と使う道具を書く。
- 解答は `chNN_ans.tex` に書き、その章の直後に読み込む。先頭で `\clearpage` する。演習のラベルは `enshu:02-A1` の形にする。
- ラベル：`sec:NN-x`、`def:`、`thm:`、`prop:`、`lem:`、`cor:`、`ex:`、`cex:`、`reidai:`、`enshu:`、`eq:`、`fig:`、`tab:`。参照は `\cref`。
- 人名は漢字・カタカナで書く。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
- 章を足すときは `build.py` の `CHAPTERS` に番号を加え、各章の先頭の `\setcounter{chapter}{NN-1}` で章番号を設計書に合わせる。

## この冊の記号

- 母数 $\theta\in\Theta\subset\mathbb R^k$。観測量（出力）$y(t;\theta)$。状態 $x$。入力 $u$。
- 線形な系 $\dot x=Ax+bu$、$y=h^\top x$、伝達関数 $G(s)=h^\top(sI-A)^{-1}b$。
- $\Phi_K(\theta)=(y(0;\theta),\dots,y^{(K-1)}(0;\theta))$。
- テレグラフモデルは MB2 第5章の $k_{\mathrm{on}},k_{\mathrm{off}},k,\delta$。無次元の比は $\kappa_{\mathrm{on}}=k_{\mathrm{on}}/\delta$、$\kappa_{\mathrm{off}}=k_{\mathrm{off}}/\delta$、$\rho=k/\delta$（MB2 の $\alpha,\beta$ が $\kappa_{\mathrm{on}},\kappa_{\mathrm{off}}$ に当たる）。
- 「識別可能」は、大域か局所か、どの観測量についてか、どの母数の集合の上かを添えて書く。
- 第1章の記号：データの誤差の上限 $\delta$、レポーターの分解の速さ $\delta_p$、正則化の強さ $\alpha$、特異値 $\sigma_j$、事前分布の標準偏差 $\varsigma$、食い違い原理の安全係数 $\eta$。
