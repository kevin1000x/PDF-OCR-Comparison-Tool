"""Link structured reference choices to a voucher by source path and page, never row order."""

from collections import defaultdict
from math import isfinite
from pathlib import Path

from review_report import CANDIDATE_COLUMNS, HISTORY_COLUMNS, SELECTION_COLUMNS


def _records(sheet, required):
    rows = iter(sheet.values)
    headers = next(rows, ())
    if any(headers.count(name) != 1 for name in required):
        raise ValueError(f"{sheet.title}缺少候选核对字段或表头重复。")
    for values in rows:
        if any(value is not None for value in values):
            yield dict(zip(headers, values))


def _key(record, side):
    return record[side + "路径"], record[side + "页码"]


def selected_choice(row, choices):
    """Zero-based index. No stored selection means the machine recommendation."""
    if not any(row.get(column) is not None for column in SELECTION_COLUMNS):
        return 0
    path, page = _key(row, "复核参照")
    if len(choices) > 1 and type(page) is int:
        for i, item in enumerate(choices):
            if (path, page) == _key(item, "参照"):
                return i
    raise ValueError("已保存的复核参照与候选页不符，无法恢复该笔复核。")


def _check_selection(row, choices, history):
    """A misplaced or cleared Excel cell must not reassign an existing signature."""
    original = previous = _key(row, "参照")
    for change in history:
        selected = _key(change, "复核参照")
        if (_key(change, "原推荐") != original or _key(change, "改选前") != previous
                or selected == previous or not all(change[name] for name in ("改选理由", "改选人", "改选时间"))):
            raise ValueError("改选记录不连续，请核实原推荐及历次改选。")
        selected_choice(change, choices)
        previous = selected
    index = selected_choice(row, choices)
    if history:
        if any(row[name] != history[-1][name] for name in SELECTION_COLUMNS):
            raise ValueError("复核参照与最后一次改选记录不符，请检查底稿。")
    elif index or any(row.get(name) for name in ("改选理由", "改选人", "改选时间")):
        raise ValueError("缺少对应的改选记录，无法确认复核参照。")
    if row.get("复核参照路径"):
        target = choices[index]
        if (row["复核参照金额"], row["复核差额"]) != (target["参照金额"], target["差额"]):
            raise ValueError("已保存的复核金额与候选页不符，请检查底稿。")


def load_choices(book, columns, rows):
    """Keep old reports read-only with respect to page selection."""
    if "候选页" not in book and "改选记录" not in book and not set(columns).intersection(SELECTION_COLUMNS):
        return {}
    if ("候选页" not in book or "文件清单" not in book
            or not set(SELECTION_COLUMNS).issubset(columns)):
        raise ValueError("候选页或改选字段不完整，请使用原报告。")
    manifest = {}
    for item in _records(book["文件清单"], ("类型", "原件路径", "原件SHA256", "状态", "页数")):
        if item["状态"] == "成功" and item["原件SHA256"] and type(item["页数"]) is int:
            manifest[item["类型"], item["原件路径"]] = item["页数"]

    def check_page(record, side, kind):
        path, page = _key(record, side)
        if type(page) is not int or not 1 <= page <= manifest.get((kind, path), 0):
            raise ValueError(f"候选页的{side}路径或页码与文件清单不符。")
        return path, page

    grouped = defaultdict(list)
    for item in _records(book["候选页"], CANDIDATE_COLUMNS):
        source = check_page(item, "凭证", "凭证")
        path, _ = check_page(item, "参照", "参照资料")
        score = item["相似度"]
        if (type(item["候选顺位"]) is not int or type(score) not in (int, float)
                or not isfinite(score) or not 0 <= score <= 1):
            raise ValueError("候选顺位或相似度无效。")
        item["参照文件"] = Path(path).name
        grouped[source].append(item)

    changes = defaultdict(list)
    if "改选记录" in book:
        for item in _records(book["改选记录"], HISTORY_COLUMNS):
            changes[_key(item, "凭证")].append(item)

    result = {}
    seen = set()
    for n, row in rows.items():
        key = _key(row, "凭证")
        if key in seen:
            raise ValueError("同一凭证页有多条记录，无法关联候选页。")
        seen.add(key)
        choices = grouped.pop(key, [])
        if choices:
            choices.sort(key=lambda item: item["候选顺位"])
            first = choices[0]
            if (not 2 <= len(choices) <= 3
                    or [item["候选顺位"] for item in choices] != list(range(1, len(choices) + 1))
                    or len({_key(item, "参照") for item in choices}) != len(choices)
                    or _key(first, "参照") != _key(row, "参照")):
                raise ValueError("候选页重复、缺失或与原推荐不符。")
            if type(row["相似度"]) not in (int, float) or any(
                row[name] != first[name] for name in ("相似度", "参照金额", "差额", "核查状态")
            ):
                raise ValueError(f"对比结果第 {n} 行的相似度、金额或状态与首选候选页不符。")
            # Keep the original comparison (including group-level warnings) authoritative.
            choices[0] = row
            result[n] = choices
        _check_selection(row, choices, changes.pop(key, []))
    if grouped or changes:
        raise ValueError("候选页没有对应的凭证记录。")
    return result
