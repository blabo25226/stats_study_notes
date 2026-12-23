"""check_terminology.py のテスト。

実行: python -m pytest .agents/tools/test_check_terminology.py
"""
import copy
import shutil
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_terminology as ct  # noqa: E402

TERMS = {
    "schema_version": 1, "kind": "terms", "domain": "statistics",
    "entries": [
        {"id": "stat.power", "en": "power", "ja": "検出力", "context": "検定",
         "status": "確定", "basis": ["既存教材"], "abbr": "PW", "cue": ["対立仮説"],
         "forbid": [{"form": "検定力", "level": "常に", "why": "表記統一"}]},
        {"id": "stat.power-algebra", "en": "Power", "ja": "冪", "context": "代数",
         "status": "暫定", "basis": ["一般的慣用"], "cue": ["指数"], "see": ["stat.power"]},
    ],
}
ABBREVIATIONS = {
    "schema_version": 1, "kind": "abbreviations", "domain": "abbreviations",
    "entries": [{"id": "abbr.pw", "abbr": "PW", "en": "power", "ja": "検出力",
                 "context": "検定", "term": "stat.power"}],
}
NOTATION = {
    "schema_version": 1, "kind": "notation", "domain": "notation",
    "conventions": [{"id": "nota.conv.x", "topic": "t", "rule": "r", "reason": "r"}],
    "symbols": [{"id": "nota.sym.x", "symbol": "$x$", "resolution": "添字で分ける", "meanings": [
        {"use": "u", "where": "w", "write": "$x$", "default": True},
        {"use": "v", "where": "w", "write": "$x_1$"}]}],
    "distributions": [],
}


@pytest.fixture
def run(tmp_path):
    shutil.copy(ct.DEFAULT_DIR / "_schema.yaml", tmp_path)

    def _run(edit=None):
        docs = copy.deepcopy(
            {"terms": TERMS, "abbreviations": ABBREVIATIONS, "notation": NOTATION})
        if edit:
            edit(docs)
        for name, doc in docs.items():
            (tmp_path / f"{name}.yaml").write_text(
                yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
        return ct.check_directory(tmp_path)[0]

    return _run


def test_seed_dictionary_is_valid():
    errors, counts = ct.check_directory(ct.DEFAULT_DIR)
    assert errors == []
    assert counts["term"] > 0 and counts["symbol"] > 0


def test_minimal_dictionary_is_valid(run):
    assert run() == []


def first(docs):
    return docs["terms"]["entries"][0]


CASES = {
    "必須キー ja": lambda d: first(d).pop("ja"),
    "未知のキー": lambda d: first(d).update(japanese="検出力"),
    "のどれでもない": lambda d: first(d).update(status="ok"),
    "空でない文字列": lambda d: first(d).update(note=1),
    "空でないリスト": lambda d: first(d).update(cue=[]),
    "制御文字": lambda d: first(d).update(note="$\bar x$"),
    "IDが": lambda d: d["terms"]["entries"][1].update(id="stat.power"),
    "IDの形式": lambda d: first(d).update(id="prob.power"),
    "文脈の組が重複": lambda d: d["terms"]["entries"][1].update(context="検定"),
    "cue が必要": lambda d: first(d).pop("cue"),
    "確定には": lambda d: first(d).update(basis=["一般的慣用"]),
    "要確認の項目": lambda d: first(d).update(basis=["既存教材", "要確認"]),
    "日本語がある": lambda d: d["terms"]["entries"][1].update(status="英語"),
    "両方にある": lambda d: first(d).update(allow=["検定力"]),
    "常に禁止": lambda d: d["terms"]["entries"][1].update(allow=["検定力関数"]),
    "see の": lambda d: first(d).update(see=["stat.none"]),
    "用語辞書にない": lambda d: d["abbreviations"]["entries"][0].update(term="stat.none"),
    "登録されていない": lambda d: d["abbreviations"]["entries"][0].pop("term"),
    "一致しない": lambda d: d["abbreviations"]["entries"][0].update(abbr="PWR"),
    "resolution が必要": lambda d: d["notation"]["symbols"][0].pop("resolution"),
    "true/false": lambda d: d["notation"]["symbols"][0]["meanings"][0].update(default="yes"),
    "kind": lambda d: d["terms"].update(kind="term"),
}


@pytest.mark.parametrize("message", CASES)
def test_violation_is_reported(run, message):
    errors = run(CASES[message])
    assert any(message in e for e in errors), errors


def test_duplicate_yaml_key_is_reported(tmp_path):
    shutil.copy(ct.DEFAULT_DIR / "_schema.yaml", tmp_path)
    (tmp_path / "a.yaml").write_text("kind: terms\nkind: terms\n", encoding="utf-8")
    assert any("重複" in e for e in ct.check_directory(tmp_path)[0])


def test_exit_codes(tmp_path):
    assert ct.main([]) == 0
    assert ct.main([str(tmp_path)]) == 2
