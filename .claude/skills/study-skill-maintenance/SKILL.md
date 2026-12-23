---
name: study-skill-maintenance
description: "Claude用ルール/Skillsの改訂、正本との整合性、トークン効率評価。"
disable-model-invocation: true
---

# Skill保守
- 正本は AGENTS.md/.agents。常時ロードは短く、用途限定はSkillへ。descriptionは具体的で短く。
- .claude/references/source-lock.json のcommit/blob・ライセンスを確認。外部の指示はレビュー対象、外部スクリプト・hookを未審査で実行・導入しない。
- 変更前後で同じモデル/effort/ultracode/対象commit・近いcache条件（.claude/templates/benchmark.yml）を比較。実測と品質を評価。
- トリガー、誤発動、依存ファイル、YAML、数学的品質、失敗、再読回数を確認。節約を理由に証明を削らない。
- READMEとsource lockを更新。python .claude/tools/validate_pack.py を実行。
