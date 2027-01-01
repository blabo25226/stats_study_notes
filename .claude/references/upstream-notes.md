# 公開リポジトリから取り入れた考え方
各参照先の正確なcommit/パス/blobとURLは source-lock.json。以下は独自の短い日本語手順への反映範囲であり、外部Skill全文・実行ファイルを組み込んだものではない。外部リポジトリのライセンスは各ファイルの表記を優先。将来全文を再配布する場合は依存資料・ライセンス・NOTICEを再確認する。

| 参照元 | 反映 |
|---|---|
| muratcankoylan/Agent-Skills-for-Context-Engineering | context-optimization/compression/filesystem-context/multi-agent-patterns → rules/00、study-plan/retrieve/resume/checkpoint/benchmark。範囲限定・引継ぎ・総タスクコスト・分業 |
| K-Dense-AI/scientific-agent-skills | statsmodels, PyMC, scikit-survival, scikit-learn, Transformers, literature-review, citation-management, scientific-writing, critical thinking, peer review, visualization → 各領域Skill・独立レビュー・科学的品質管理 |
| anthropics/skills | skill-creator, pdf → 軽量なSkillの設計・検証、ページ単位処理/TeX |
| obsidianmd/obsidian-skills | obsidian-markdown, obsidian-bases → vault-format、既存 .agents 入口と整合 |
| tobi/qmd | 文書候補検索と原文確認。study-retrieve・optional-tools |
| mksglu/context-mode | 長い結果の退避、検索による再取得。contextルール・optional-tools。導入はしない |
| leanprover/skills | Lean証明の対話的検証、goalと検証結果。study-lean-proof |
| rtk-ai/rtk | CLI出力比較の候補。optional-tools（デフォルト未採用） |

公式Claude Code仕様:
- https://code.claude.com/docs/en/memory （.claude/CLAUDE.md、AGENTS.md、path-scoped rules）
- https://code.claude.com/docs/en/skills （SKILL.md、description、disable-model-invocation）
- https://code.claude.com/docs/en/sub-agents （agents定義・model）
- https://code.claude.com/docs/en/costs （usage・cache・context）

パッケージ固有のガイドは導入済みライブラリのバージョンに合わせ公式ドキュメントを検証する。アップストリームのサンプルの動作や外部ツールの節約率はこのパックの実測ではない。
