"""用語・記号辞書（.agents/terminology/*.yaml）のスキーマ検証。

使い方:
    python .agents/tools/check_terminology.py            # 既定の辞書フォルダを検査
    python .agents/tools/check_terminology.py <フォルダ>  # 別のフォルダを検査

エラーがなければ終了コード0、あれば1、検査を始められなければ2を返す。
Markdown/TeX本文の用語チェックは check_text_terminology.py が行う（仕様は設計書R8 §10.2）。
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "terminology"
JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
# 人名表の3つの節は同じレコード型なので、節ごとに分けて集める。
NAME_SECTIONS = {"persons": "person", "compounds": "compound", "derived": "derived"}
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|\t")


class UniqueKeyLoader(yaml.SafeLoader):
    """同じキーの重複を黙って上書きせず、エラーにするローダー。"""


def _construct_mapping(loader, node, deep=False):
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in keys:
            raise yaml.constructor.ConstructorError(
                None, None, f"キー {key!r} が重複している", key_node.start_mark)
        keys.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


def _check_string(value, where, errors):
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{where}: 空でない文字列にする（現在 {value!r}）")
        return False
    if CONTROL.search(value):
        errors.append(f"{where}: 制御文字を含む。二重引用符の中のLaTeXを単引用符に直す")
    return True


def check_record(record, type_name, schema, where, errors):
    """1レコードの必須キー・未知のキー・型・値域を検査する。"""
    if not isinstance(record, dict):
        errors.append(f"{where}: マッピングではない")
        return
    fields = schema["records"][type_name]
    for key in record:
        if key not in fields:
            errors.append(f"{where}: 未知のキー {key}")
    for key, spec in fields.items():
        if key not in record:
            if spec.get("required"):
                errors.append(f"{where}: 必須キー {key} がない")
            continue
        value, place = record[key], f"{where}.{key}"
        kind = spec["type"]
        if kind == "bool":
            if not isinstance(value, bool):
                errors.append(f"{place}: true/false にする")
            continue
        if kind == "str":
            values = [value]
        elif not isinstance(value, list) or not value:
            errors.append(f"{place}: 空でないリストにする（値がなければキーを省く）")
            continue
        elif kind == "record_list":
            for i, item in enumerate(value):
                check_record(item, spec["record"], schema, f"{place}[{i}]", errors)
            continue
        else:
            values = value
        for item in values:
            if _check_string(item, place, errors) and "enum" in spec:
                allowed = schema["enums"][spec["enum"]]
                if item not in allowed:
                    errors.append(f"{place}: {item!r} は {allowed} のどれでもない")


def _strings(record, key):
    """壊れたレコードでも落ちないように、文字列だけを取り出す。"""
    value = record.get(key)
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def check_terms(terms, schema, errors):
    """用語どうしの整合性。terms は (場所, レコード) のリスト。"""
    by_en = defaultdict(list)
    accepted = {}
    for where, term in terms:
        if isinstance(term.get("en"), str):
            by_en[term["en"].casefold()].append((where, term))
        for form in [term.get("ja"), *_strings(term, "allow")]:
            if isinstance(form, str):
                accepted.setdefault(form, term.get("id"))

    for en, group in by_en.items():
        contexts = [t.get("context") for _, t in group]
        for where, term in group:
            if contexts.count(term.get("context")) > 1:
                errors.append(f"{where}: 英語 {en!r} と文脈の組が重複している")
            if len(group) > 1 and not term.get("cue"):
                errors.append(f"{where}: 英語 {en!r} が複数の項目にあるので cue が必要")

    strong = set(schema["strong_basis"])
    for where, term in terms:
        ja = term.get("ja")
        basis = _strings(term, "basis")
        if term.get("status") == "確定" and not strong & set(basis):
            errors.append(f"{where}: 確定には basis に {sorted(strong)} のどれかが必要")
        if term.get("status") == "確定" and "要確認" in basis:
            errors.append(f"{where}: 要確認の項目は確定にできない")
        if term.get("status") == "英語" and isinstance(ja, str) and JAPANESE.search(ja):
            errors.append(f"{where}: status が英語なのに ja に日本語がある")
        own = [ja, *_strings(term, "allow")]
        for item in term.get("forbid") or []:
            form = item.get("form") if isinstance(item, dict) else None
            if not isinstance(form, str):
                continue
            if form in own:
                errors.append(f"{where}: {form!r} が採用表記・許容別名と禁止別名の両方にある")
            if item.get("level") == "常に":
                for good, owner in accepted.items():
                    if form in good:
                        errors.append(
                            f"{where}: 常に禁止の {form!r} が {owner} の表記 {good!r} に含まれる")


def check_abbreviations(terms, abbreviations, errors):
    """略語表と用語の abbr を両方向に照合する。"""
    term_abbr = {t.get("id"): t.get("abbr") for _, t in terms}
    linked = {a.get("term"): a.get("abbr") for _, a in abbreviations if a.get("term")}
    seen = defaultdict(list)
    for where, item in abbreviations:
        term_id = item.get("term")
        if term_id and term_id not in term_abbr:
            errors.append(f"{where}: term の {term_id} が用語辞書にない")
        elif term_id and term_abbr[term_id] != item.get("abbr"):
            errors.append(f"{where}: {term_id} の abbr と一致しない")
        if item.get("context") in seen[item.get("abbr")]:
            errors.append(f"{where}: 略語 {item.get('abbr')} と文脈の組が重複している")
        seen[item.get("abbr")].append(item.get("context"))
    for where, term in terms:
        if term.get("abbr") and term.get("id") not in linked:
            errors.append(f"{where}: abbr {term['abbr']} が略語表に登録されていない")


def split_name(en):
    """連名を個人に分ける。1人の複合姓のハイフン（Lennard-Jones）では分けない。"""
    return en.split("–")


def check_names(persons, compounds, derived, schema, errors):
    """人名表。綴りの重複、状態と表記の対応、連名と個人の表記の一致。"""
    strong, owner = set(schema["strong_basis"]), {}
    for where, item in [*persons, *compounds, *derived]:
        en, ja, status = item.get("en"), item.get("ja"), item.get("status")
        for form in [en, *_strings(item, "aliases")]:
            if form in owner:
                errors.append(f"{where}: 綴り {form!r} が {owner[form]} と重複している")
            owner[form] = item.get("id")
        if not isinstance(en, str) or not isinstance(ja, str):
            continue
        if status == "原綴のまま":
            if ja != en:
                errors.append(f"{where}: 原綴のままの項目は ja を en と同じにする")
        elif re.search("[a-zà-ž]", ja) or not JAPANESE.search(ja):
            errors.append(f"{where}: ja を日本語だけで書く（読みが定着していなければ原綴のままにする）")
        basis = _strings(item, "basis")
        if status == "確定" and (not strong & set(basis) or "要確認" in basis):
            errors.append(f"{where}: 確定には basis に {sorted(strong)} のどれかが必要で、要確認は付けられない")
        if ja in _strings(item, "allow"):
            errors.append(f"{where}: allow に ja と同じ表記がある")

    readings = {form: item.get("ja") for _, item in [*persons, *derived]
                for form in [item.get("en"), *_strings(item, "aliases")]
                if item.get("status") != "原綴のまま"}
    for where, item in persons:
        if isinstance(item.get("en"), str) and "–" in item["en"]:
            errors.append(f"{where}: 連名は compounds に書く")
    for where, item in compounds:
        en = item.get("en")
        if not isinstance(en, str) or item.get("status") == "原綴のまま":
            continue
        parts = split_name(en)
        if len(parts) < 2:
            errors.append(f"{where}: 連名は en ダッシュ（–）でつなぐ")
        missing = [p for p in parts if p not in readings and re.search("[a-zà-ž]", p)]
        if missing and not item.get("note"):
            errors.append(f"{where}: 個人の項目がない、または原綴のまま: {', '.join(missing)}")
        elif not missing and item.get("ja") != "・".join(readings.get(p, p) for p in parts) and not item.get("note"):
            errors.append(f"{where}: 個人の表記を中黒でつないだ形と違う。理由を note に書く")
    return {form: item for _, item in [*persons, *compounds, *derived]
            for form in [item.get("en"), *_strings(item, "aliases")]}


LATIN_NAME = re.compile(r"(?:van der |van den |van |von |de |Le |Van |[dD]['’])?[A-ZÀ-Þ][A-Za-zÀ-ž'’]+"
                        r"(?:[–-](?:von |Van )?[A-ZÀ-Þ][A-Za-zÀ-ž'’]+)*")


def check_latin_names(records, names, errors):
    """用語・略語の日本語欄に、日本語表記のある人名が原綴で残っていないか。"""
    for where, item in records:
        for form in [item.get("ja"), *_strings(item, "allow")]:
            for m in LATIN_NAME.finditer(form if isinstance(form, str) else ""):
                name = names.get(m[0])
                if name and name.get("status") != "原綴のまま":
                    errors.append(f"{where}: 人名 {m[0]!r} が原綴。{name['ja']} と書く")


def check_symbols(symbols, errors):
    seen = set()
    for where, item in symbols:
        symbol = item.get("symbol")
        if symbol in seen:
            errors.append(f"{where}: 記号 {symbol} が重複している")
        seen.add(symbol)
        if isinstance(item.get("meanings"), list) and len(item["meanings"]) > 1 \
                and not item.get("resolution"):
            errors.append(f"{where}: 意味が複数あるので resolution が必要")


def check_directory(directory: Path):
    """(エラーの一覧, 種類ごとの件数) を返す。"""
    errors, records = [], defaultdict(list)
    schema = load_yaml(directory / "_schema.yaml")
    pattern = re.compile(schema["id_pattern"])
    ids, domains = {}, {}

    for path in sorted(directory.glob("*.yaml")):
        if path.name == "_schema.yaml":
            continue
        try:
            data = load_yaml(path)
        except yaml.YAMLError as exc:
            errors.append(f"{path.name}: YAMLとして読めない: {exc}")
            continue
        kind = data.get("kind") if isinstance(data, dict) else None
        if kind not in schema["kinds"]:
            errors.append(f"{path.name}: kind {kind!r} が不正")
            continue
        layout, domain = schema["kinds"][kind], data.get("domain")
        for key in [*layout["meta"], *layout["sections"]]:
            if key not in data:
                errors.append(f"{path.name}: トップレベルのキー {key} がない")
        for key in data:
            if key not in layout["meta"] and key not in layout["sections"]:
                errors.append(f"{path.name}: 未知のトップレベルのキー {key}")
        if data.get("schema_version") != schema["schema_version"]:
            errors.append(f"{path.name}: schema_version がスキーマと一致しない")
        prefix = schema["id_prefix"].get(domain)
        if prefix is None:
            errors.append(f"{path.name}: domain {domain!r} が不正")
        if domain in domains:
            errors.append(f"{path.name}: domain {domain} は {domains[domain]} と重複")
        domains[domain] = path.name

        for section, type_name in layout["sections"].items():
            items = data.get(section)
            if not isinstance(items, list):
                errors.append(f"{path.name}: {section} がリストではない")
                continue
            for i, item in enumerate(items):
                item_id = item.get("id") if isinstance(item, dict) else None
                where = f"{path.name}:{item_id or f'{section}[{i}]'}"
                check_record(item, type_name, schema, where, errors)
                if not isinstance(item, dict):
                    continue
                records[NAME_SECTIONS.get(section, type_name)].append((where, item))
                if isinstance(item_id, str):
                    if not pattern.match(item_id) or item_id.split(".")[0] != prefix:
                        errors.append(f"{where}: IDの形式または接頭辞が不正")
                    if item_id in ids:
                        errors.append(f"{where}: IDが {ids[item_id]} と重複している")
                    ids[item_id] = path.name

    for where, term in records["term"]:
        for target in _strings(term, "see"):
            if target not in ids:
                errors.append(f"{where}: see の {target} が存在しない")
            elif target == term.get("id"):
                errors.append(f"{where}: see が自分自身を指している")
    check_terms(records["term"], schema, errors)
    check_abbreviations(records["term"], records["abbreviation"], errors)
    check_symbols(records["symbol"], errors)
    names = check_names(records["person"], records["compound"], records["derived"], schema, errors)
    check_latin_names([*records["term"], *records["abbreviation"]], names, errors)
    return errors, {name: len(items) for name, items in records.items() if items}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:] if argv is None else argv
    directory = Path(args[0]) if args else DEFAULT_DIR
    if not (directory / "_schema.yaml").is_file():
        print(f"_schema.yaml が見つからない: {directory}")
        return 2
    errors, counts = check_directory(directory)
    for message in errors:
        print(f"ERROR {message}")
    print("件数: " + "、".join(f"{k} {v}" for k, v in counts.items()))
    print("エラーなし" if not errors else f"エラー {len(errors)} 件")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
