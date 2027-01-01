# 執筆スタイルガイド（特殊・発展的SDE II 方程式構造の拡張、PR7-II）

正本は `parts/*.tex`。`特殊・発展的SDE_II.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。体裁は PR6 を引き継ぐ。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox` 到達目標、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`summarybox` 章末まとめ。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。
- 解答：各章の演習の解答は `chNN_ans.tex` に書き、その章の直後に読み込む。
- ラベル：章内のラベルは章番号を入れる（`ch:04`、`thm:04-cov`、`enshu:04-A1` など）。参照は `\cref`。
- 章の並び：到達目標、前提、この章の記号、証明なしに使う事実、節、まとめの箱、演習。
- 人名は `.agents/terminology/names.yaml` に従う（「原綴のまま」の人名は原綴）。文献一覧の著者名は原綴。
- 仮定は (H1), (H2) と番号を付け、証明と反例の両方から参照する。
- ほかの冊の結果は「PR4 定理3.7」のように冊の略号と番号で引用する。未執筆の章は「（予定）」を付ける。
- 第1章は欠番。章番号は設計書に合わせ、第4章の前に `\setcounter{chapter}{3}` を置く。
- 記号：$a=\sigma\sigma^{\top}$、ドリフト $b$、生成作用素 $L$、前進方程式 $\partial_tp=L^*p$。積分観測では状態を $(X,Y)$、$Y_t=Y_0+\int_0^t h(X_s)\,\dd s$ と書く。
- 全変動距離は $\lVert\mu-\nu\rVert_{\mathrm{TV}}=\sup_A\lvert\mu(A)-\nu(A)\rvert$ とし、互いに特異な確率測度では $1$ になる規約を使う。
