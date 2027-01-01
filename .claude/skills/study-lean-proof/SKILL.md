---
name: study-lean-proof
description: "Lean形式化を依頼された時だけ、数学的定理を機械的に証明する。"
disable-model-invocation: true
---

# Lean形式検証（選択的）
- Lean/mathlib環境、版、既存定理を確認。追加導入・大規模ビルドは許可後。全教材をLean化しない。
- 自然言語の主張と形式命題が同値か（全仮定・定義・型）確認。diagnosticsと小さなステップでproof構築。
- 既存補題を検索し、未解決goalから進める。成功時はLean/mathlib版・コマンド・コンパイル結果。sorry/admit・未承認axiomは成功扱い不可。
- 検証したのは実際の形式命題のみ。自然言語解説・モデル化妥当性の代替ではない。
