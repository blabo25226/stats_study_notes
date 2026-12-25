# 執筆スタイルガイド（SDEの統計的推測と逆問題、PR9）

正本は `parts/*.tex`。`SDEの統計的推測と逆問題.tex` と PDF は `python build.py compile` で作る生成物なので、手で直さない。

- 共通の基準：`00_学習管理/総合強化計画/品質基準・執筆規約.md`。文体は「だ・である」調、句読点は「、。」。
- 環境：`teigi` 定義、`teiri` 定理、`meidai` 命題、`hodai` 補題、`kei` 系、`rei` 例、`hanrei` 反例（ここまで通し番号）、`reidai` 例題、`enshu` 演習、`proof` 証明、`kaitou{ラベル}` 解答。
- 箱：`goalbox`、`pointbox[題]`、`warnbox[題]`、`linkbox[題]`、`supbox[題]`、`summarybox`。
- 厳密さのラベル：`\Shoumei` `\Houshin` `\Keishiki` `\Inyou` `\Suuchi`。
- 演習の難易度：`\Nan{A}`〜`\Nan{D}`。解答は `chNN_ans.tex`（`\section{演習の解答}`）。C には10点満点の採点基準。
- ラベル：章番号を入れる（`ch:00`、`sec:00-rate`、`thm:00-finite`、`enshu:00-A1`）。参照は `\cref`。
- 章の並び：本文（到達目標、前提、記号の表、証明なしに使う事実）、節、数値実験、まとめの箱、演習。
- 序章は第0章（`ch00.tex` の冒頭で章番号と図表番号を調整する）。
- 漸近の枠組みは序章の表（`tab:00-frames`）の (F1)〜(F6) を引用して宣言する。定理ごとに枠組みと収束の種類（概収束、確率収束、分布収束、安定収束）を書く。
- 記号：ドリフトの母数 $\alpha$、拡散の母数 $\beta$、$a=\sigma\sigma^\top$、OU過程は $\dd X=-\theta X\,\dd t+\sigma\,\dd W$、小雑音は $\sqrt\varepsilon\,\sigma\,\dd W$（文献の $\epsilon_0$ とは $\varepsilon=\epsilon_0^2$）、観測雑音の標準偏差 $\omega$、回転の角速度 $\nu$。確率は`\Prob`、期待値は`\E`、分散は`\Var`。
- 人名は漢字・カタカナで書く。文献一覧の著者名と、辞書で原綴とする名は原綴。
- ほかの冊の結果は「PR4 定理7.7」のように略号と番号で引用する。番号は `build_out` の aux か PDF で確かめる。まだ書いていない章は「予定」と書く。
- 尤度は、確率モデル→密度→尤度→対数尤度とスコア→最大化の確認の順に書く。
- 図は `figs/` に PDF で置き、`第1版/figs/…` の形で読み込む。OU過程は厳密な遷移分布で生成する。
