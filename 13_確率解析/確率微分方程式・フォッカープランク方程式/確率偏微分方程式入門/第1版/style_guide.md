# 執筆スタイルガイド（確率偏微分方程式入門、PR8）

正本は `parts/*.tex`。`確率偏微分方程式入門.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。体裁は PR6（フォッカープランク方程式と拡散過程）を引き継ぐ。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 略語は初出で展開する（確率偏微分方程式（SPDE）、オルンシュタイン・ウーレンベック（OU）過程、ヒルベルト・シュミット（HS）作用素）。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。定理・命題・補題・系の一つ一つに付ける。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。
- 解答：各章の演習の解答は `chNN_ans.tex` に書き、その章の直後に読み込む。
- ラベル：章内のラベルは章番号を入れる（`ch:01`、`thm:01-monotone`、`enshu:01-A1` など）。参照は `\cref`。
- 章の並び：本文（冒頭の問い、到達目標、前提、位置、使う道具・事実の表、記号の表）、節、数値実験、章末まとめ、次の章への橋、演習。
- 人名は漢字・カタカナで書く（`.agents/terminology/names.yaml`）。文献一覧の著者名だけ原綴とする。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- 他の冊の結果は「M7 定理8.20」のように、冊の略号と番号で引用する。略号の表は `01_front.tex` にある。
- 基準の方程式：$dX = \Delta X\,\dd t + \dd W$、領域 $D=(0,\pi)$、ディリクレ条件、$e_k(x)=\sqrt{2/\pi}\sin kx$、$\lambda_k=k^2$。
- $H^s$ は常にディリクレ固有関数展開 $\norm{u}_{H^s}^2=\sum_k \lambda_k^s\ip{u}{e_k}^2$ で定めた空間を指す。通常のソボレフ空間は $H^s_{\mathrm{std}}(D)$ と書く。
- 一般係数：$\dd u = \theta\,\partial_x^2 u\,\dd t + \sigma\,\dd W$。小ノイズ：$\sqrt\varepsilon\,\dd W$。フーリエ変換：$\hat f(\xi)=\int f(x)e^{-i\xi\cdot x}\,\dd x$。
- 数値実験の図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。
