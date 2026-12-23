# 外部ツールの選択式導入
自動導入しない。現時点のツール版、インストール方法、ライセンス、スクリプト・hooks・送信先を確認して許可を得る。source-lock.jsonに確認時コミットとリンクあり。

## QMD（優先）
tobi/qmd のローカル検索が承認済みの場合。Git除外や個人資料が混在するVault全体を索引にせず、公開/許可済みの分野フォルダを選び、実際の対象ファイルを確認。日本語・数式・最新性を検証。
導入後の例（repoルート、承認した13内に非公開ファイルが無いことを確認）:
    qmd collection add "13_確率解析" --name study-probability
    qmd search "伊藤の公式" -c study-probability -n 8
    qmd get "<候補のpathまたはdocid>"
必要に応じ embed/query を実行するが、モデルダウンロード・保存容量・端末メモリ・ネットワーク条件を事前に確認。索引が古い場合は更新。最終的な定理・引用・範囲は原文で照合。初期状態では独自ローカル検索/rgだけで利用可能。

## Context Mode（要比較）
mksglu/context-mode のローカルプラグインは長いログや大量の検索結果の退避用として検討。Gateway/外部サービスと区別し自動接続しない。hookの動作と実行権限、ログの保存先、原出力の取得可能性、非公開資料・認証情報の取扱いを確認する。証明や重要な条件は原資料をそのまま読む。/study-benchmark で実測後導入判断。

## Lean（任意）
leanprover/skills の lean-proof を参考。Lean/mathlib環境がある場合に独自定理の形式化を選択。未形式化の定理・自然言語証明を通った扱いにしない。大きなmathlib導入は別承認。

## RTK（実験用途のみ）
rtk-ai/rtk はCLI出力を削減するが、重要なエラーが省かれて再読や再実行が起き得る。デフォルトのhookとして入れない。独立評価では必ずしも使用量削減になっていない：
https://blog.jetbrains.com/ai/2026/07/rtk-claude-code-token-savings/
実際の作業で精度・全体使用量を比較し良ければ限定的に採用。
