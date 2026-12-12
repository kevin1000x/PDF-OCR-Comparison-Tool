"""Conservative OCR comparisons for two individual Chinese accounting pages.

Only compare like-labelled amounts in yuan. Never infer a total by summing OCR
tokens, infer a currency conversion or treat a similarity score as evidence.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Dict, List, Optional

from rmb_upper import parse_upper_yuan


@dataclass(frozen=True)
class FieldComparison:
    status: str
    source_amount: str
    reference_amount: str
    difference: str
    details: str


# Keep character offsets identical so that reviewers see the source spelling.
_WIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
_WIDTH.update(str.maketrans("￥−　", "¥- "))

# “附件”“附”还需张数单位，避免把“附件清单”“附件1”等标题当成声明。
_ATTACHMENT_LABEL = re.compile(
    r"(?:^|(?<=[\s;,。号]))(?:"
    + "|".join(r"[ \t]*".join(label) for label in (
        "附单据张数", "附单据数", "附件张数", "附件数量",
    ))
    + r"|附[ \t]*(?:单[ \t]*据|件[ \t]*数)(?=$|[:\s0-9])"
    + r"|附(?:[ \t]*件)?(?=[\s:0-9])(?=[\s:]{0,6}[^张:;。]{1,12}张(?=$|[\s;,。0-9])))"
)
_ATTACHMENT_COUNT = re.compile(
    r"""[\s:]*([0-9]{1,4})(?:
        \s*张(?=$|[\s;,。])(?![ \t,]*[0-9])
        # 无“张”时只在字段结束处接受数字，避免把“0 至 2 张”截成零张。
        | (?=[ \t]*(?:
            $ | [;。] | [\u3400-\u9fff]{2,8}[ \t]*:
            | \r?\n(?!\s*(?:[0-9张.,+/~至到-]|[^:;。\n张]{1,12}张(?=$|[\s;,。0-9])))
        ))
    )""", re.VERBOSE,
)


@dataclass(frozen=True)
class AttachmentReview:
    declared_count: Optional[int]
    reason: str


def review_attachments(text: str, page_count: int) -> Optional[AttachmentReview]:
    """仅检查待核首页。张数与扫描页数可能不同，不能据此断定附件齐全或缺失。"""
    normalized = text.translate(_WIDTH)
    labels = list(_ATTACHMENT_LABEL.finditer(normalized))
    if not labels:
        if not page_count:
            return None
        description = "未识别到附件张数"
        declared = None
    else:
        count = _ATTACHMENT_COUNT.match(normalized, labels[0].end())
        if len(labels) != 1 or not count:
            description = "附件张数不明确"
            declared = None
        else:
            declared = int(count[1])
            if not declared and not page_count:
                return None
            description = f"首页注明附件 {declared} 张"
    if not page_count:
        reason = f"{description}，未归组到附件页，请核实原件及扫描范围"
    else:
        reason = f"{description}，已归组 {page_count} 页，请逐页核实附件归属和内容"
    return AttachmentReview(declared, reason)


_AMOUNT_LABELS = (
    "借方金额", "贷方金额", "价税合计", "合计金额", "金额合计",
    "付款金额", "收款金额", "交易金额", "支付金额", "发票金额", "总金额",
)
_ROLES = (
    "开票日期", "记账日期", "凭证日期", "交易日期", "付款日期",
    "销售方名称", "购买方名称", "收款人名称", "付款人名称",
    "核算单位", "发票号码", "发票编号", "发票号", "凭证字号", "凭证号码", "凭证号",
)
_ALIASES = {"发票编号": "发票号码", "发票号": "发票号码", "凭证字号": "凭证号", "凭证号码": "凭证号"}
_LABEL = re.compile(
    r"(?<![\u3400-\u9fff])(?:" + "|".join(r"[ \t]*".join(name) for name in _AMOUNT_LABELS)
    + r")|" + "|".join(r"[ \t]*".join(name) for name in _ROLES)
    + r"|(?<![\u3400-\u9fff])(?:金额|日期)"
)
# 仅放行带明确机构后缀的名称。“万人民币”“分币”和缺少后缀的简称仍需人工核实。
_ENTITY_NAME = re.compile(
    r"[角分千万亿][\u3400-\u9fffA-Za-z0-9()·]*"
    r"(?:公司|集团|企业|商行|银行|事务所|合作社|中心|医院|学校|大学|研究院|研究所|协会|工厂)"
    r"[ \t]*(?=$|[;\r\n。])"
)
_UNSUPPORTED = re.compile(
    r"美元|美金|日元|日圆|港币|港元|欧元|英镑|澳元|澳币|加元|外币|[€£$]|"
    r"韩元|韩币|瑞郎|法郎|新台币|台币|泰铢|卢布|新加坡元|坡元|新币|卢比|越南盾|林吉特|比索|澳门元|"
    r"USD|EUR|GBP|AUD|CAD|HKD|JPY|TWD|KRW|CHF|SGD|RUB|THB|INR|单\s*位[\s:]*[角分千万亿]|"
    r"(?<![壹贰叁肆伍陆柒捌玖拾佰仟])[万亿千]\s*元",
    re.I,
)
_CURRENCY = re.compile(r"(?:币种|货币单位)[\s:]*([^\s:;,。]+)")
_AMOUNT_MARKER = re.compile(r"\(\s*[大小]\s*写\s*\)")
_MONEY = re.compile(
    # 限定大写金额的用字，避免跨栏取到另一笔的小写数值。
    r"(?:(?:\(\s*大\s*写\s*\)(?:\s*:)?([人民币负零壹贰叁肆伍陆柒捌玖拾佰仟万亿圆元角分整正\s]{0,80}))?"
    r"\(\s*小\s*写\s*\)[\s:]*)?(?:(?:人民币|RMB|CNY)\s*)?"
    r"(?:([+-])\s*(?:¥\s*)?|¥\s*(?:([+-])\s*)?)?"
    r"([0-9]{1,3}(?:,[0-9]{3}){1,5}|[0-9]{1,18})(?:\.([0-9]{1,2}))?"
    r"(?:[ \t]*元整?)?(?=$|[\s;。])",
    re.I,
)
_DATE = re.compile(r"([0-9]{4})[-./年]([0-9]{1,2})[-./月]([0-9]{1,2})日?(?=$|[\s;。])")
_ID = re.compile(r"(?:[\u4e00-\u9fff]{1,4}字?第?)?[A-Za-z0-9-]{1,64}号?(?=$|[\s;。])")
_NAME = re.compile(r"[^;。:\r\n]{1,100}(?=$|[;\r\n。])")


@dataclass
class _Page:
    amount: Optional[Decimal] = None
    basis: str = ""
    fields: Dict[str, str] = field(default_factory=dict)
    upper_amounts: Dict[str, Optional[Decimal]] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    uncertain: bool = False
    unbalanced: bool = False

    def flag(self, reason: str):
        self.uncertain = True
        self.evidence.append(reason)

    def record_date(self, role, token):
        try:
            self.fields[role] = date(*(int(n) for n in token.groups())).isoformat()
        except ValueError:
            self.flag(f"{role}无效")


def _read_field(page, role, value, original):
    """Compare additional identifiers only within the same semantic role."""
    if role.endswith("日期"):
        pattern = _DATE
    elif role in ("凭证号", "发票号码"):
        pattern = _ID
    else:
        pattern = _NAME
    token = pattern.match(value)
    if not token or role in page.fields:
        page.flag(f"{role}缺失、重复或格式不明（{original[:48].strip()}）")
        return
    page.evidence.append(role + " " + original[:token.end()])
    if pattern is _DATE:
        page.record_date(role, token)
    elif pattern is _ID and (
        not re.search("[0-9]", token.group())
        or (role == "发票号码" and not token.group().isdigit())
        or re.match(r"\s+[A-Za-z0-9-]", value[token.end():])
    ):
        page.flag(f"{role}格式不明")
    else:
        page.fields[role] = token.group().strip()


def _read(text: str) -> _Page:
    page = _Page()
    normalized = text.translate(_WIDTH)
    labels = list(_LABEL.finditer(normalized))
    amounts = {}
    invalid_amount = False
    unit_parts = []
    unit_start = 0
    for i, match in enumerate(labels):
        label = re.sub(r"\s", "", match.group())
        end = labels[i + 1].start() if i + 1 < len(labels) else len(text)
        raw = normalized[match.end():end]
        value = raw.lstrip(" \t:\r\n")
        start = end - len(value)
        if label in _ROLES or label == "日期":
            role = _ALIASES.get(label, label)
            _read_field(page, role, value, text[start:end])
            # 只从计价单位检查中排除“核算单位”标签，保留原值和同行的其他单位声明。
            if role == "核算单位" and _ENTITY_NAME.match(value):
                unit_parts.append(normalized[unit_start:match.start()])
                unit_start = match.end()
            continue

        token = _MONEY.match(value)
        # A separated numeric fragment may be a split digit run or another column.
        if not token or re.match(
            r"[\s;。]+(?:[+\-¥.,0-9%千万亿角分元]|(?!CNY\b|RMB\b)[A-Z]{3}\b)",
            value[token.end():], re.I,
        ):
            subject = label + "大写金额或小写金额" if _AMOUNT_MARKER.match(value) else label
            page.flag(f"{subject}无法可靠读取（{text[start:end][:24].strip()}）")
            invalid_amount = True
            continue
        page.evidence.append(text[match.start():start + token.end()].strip())
        if _AMOUNT_MARKER.search(value, token.end()):
            page.flag(f"{label}大小写标记重复或顺序不明，请核对原件")
            invalid_amount = True
            continue
        if label in amounts:
            page.flag(f"{label}重复")
            invalid_amount = True
        upper, sign, yen_sign, integer, fraction = token.groups()
        if upper is not None:
            page.upper_amounts[label] = parse_upper_yuan(upper)
            if page.upper_amounts[label] is not None:
                # 排除已确认的大写数字，避免将“壹 万 元”误认成以万元计价。
                unit_parts.append(normalized[unit_start:start + token.start(1)])
                unit_start = start + token.end(1)
        amounts[label] = Decimal(
            (sign or yen_sign or "") + integer.replace(",", "") + "." + (fraction or "00")
        )

    # Some voucher headers put their date on a separate line with no label.
    if "凭证" in text and not any(role.endswith("日期") for role in page.fields):
        dates = [line.strip() for line in text.splitlines()
                 if _DATE.fullmatch(line.translate(_WIDTH).strip())]
        if len(dates) == 1:
            page.evidence.append("凭证页日期 " + dates[0])
            page.record_date("凭证页日期", _DATE.fullmatch(dates[0].translate(_WIDTH)))
        elif dates:
            page.flag("凭证页含多个日期")

    unit_parts.append(normalized[unit_start:])
    if _UNSUPPORTED.search(" ".join(unit_parts)) or any(
        unit.upper() not in {"人民币", "CNY", "RMB", "元", "¥"}
        for unit in _CURRENCY.findall(normalized)
    ):
        page.flag("币种或金额单位不明确")
        return page
    if invalid_amount:
        return page
    if not amounts:
        page.flag("未识别到带标签的金额")
    elif amounts.keys() == {"借方金额", "贷方金额"}:
        if amounts["借方金额"] == amounts["贷方金额"]:
            page.amount, page.basis = amounts["借方金额"], "借贷金额"
        else:
            page.unbalanced = True
            page.evidence.append("借贷金额不平")
    elif len(amounts) == 1:
        page.basis, page.amount = next(iter(amounts.items()))
    else:
        page.flag("存在多个金额口径，无法自动选择")
    return page


def _voucher_dates(fields):
    return {fields[k] for k in ("记账日期", "凭证日期", "凭证页日期", "日期") if k in fields}


def compare_fields(source_text: str, reference_text: str) -> FieldComparison:
    """Return a field-level hint, not a document match or a sign-off."""
    left = _read(source_text)
    right = _read(reference_text)
    # 在核查时校验大小写，避免金额告警影响按单位、日期和编号检索原件。
    details = []
    upper_conflict = False
    for side, page in (("待核", left), ("参照", right)):
        for label, upper in page.upper_amounts.items():
            if upper is None:
                details.append(f"{side}页{label}大写金额无法可靠读取，请核对原件")
                page.uncertain = True
            # 仅单一金额口径或已平衡的借贷金额可用，币种不明时不推算。
            elif page.amount is not None and upper != page.amount:
                details.append(f"{side}页{label}大小写金额不一致（大写 {upper:.2f}，小写 {page.amount:.2f}）")
                upper_conflict = True
    details.extend(["待核 " + "，".join(left.evidence), "参照 " + "，".join(right.evidence)])
    conflicts = [k for k in left.fields if k in right.fields and left.fields[k] != right.fields[k]]
    if conflicts:
        details.append("、".join(conflicts) + "不一致")
    conflict = upper_conflict or bool(conflicts) or left.unbalanced or right.unbalanced
    status = "字段冲突" if conflict else "待复核"
    if any((key in left.fields) != (key in right.fields) for key in ("凭证号", "发票号码")):
        details.append("仅一侧识别到单据编号")
        left.uncertain = True
    if left.fields.get("凭证号") and right.fields.get("凭证号"):
        left_dates, right_dates = _voucher_dates(left.fields), _voucher_dates(right.fields)
        # 凭证号可能按月重用。两边都没读到日期也无法确认期间。
        if len(left_dates) != 1 or left_dates != right_dates:
            if not left_dates and not right_dates:
                details.insert(0, "双方均未识别到凭证日期，请核实期间")
            else:
                details.append("凭证日期不一致、缺失或存在多个日期，请核实期间")
            left.uncertain = True
    difference = ""
    if left.amount is not None and right.amount is not None:
        if left.basis != right.basis:
            details.append("金额口径不同")
        else:
            delta = left.amount - right.amount
            difference = f"{delta:+.2f}" if delta else "0.00"
            details.append(f"差额（待核减参照）{difference}")
            if delta:
                status = "金额差异"
            elif not (conflict or left.uncertain or right.uncertain):
                status = "金额一致"
    return FieldComparison(
        status,
        f"{left.amount:.2f}" if left.amount is not None else "",
        f"{right.amount:.2f}" if right.amount is not None else "",
        difference,
        "；".join(details),
    )


def voucher_identity(text: str):
    """仅在单位、日期和凭证号均可解析时提升同号候选；月度重号不能单凭号码选中。"""
    page = _read(text)
    fields = page.fields
    dates = _voucher_dates(fields)
    if not page.uncertain and fields.get("核算单位") and fields.get("凭证号") and len(dates) == 1:
        return fields["核算单位"], dates.pop(), fields["凭证号"]
    return None


def amount_regions(tokens, width, height):
    """RapidOCR 返回四角坐标。只标出同一行带标签且可解析的金额，避免猜测位置。"""
    regions = []
    for token in tokens:
        if not any(ch.isdigit() for ch in token.text) or _read(token.text).amount is None:
            continue
        points = getattr(token, "bbox", None)
        if points is None or len(points) != 4:
            continue
        try:
            xs, ys = zip(*points)
            box = (min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height)
            if 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
                regions.append([round(float(v), 6) for v in box])
        except (ValueError, TypeError):
            continue
        if len(regions) == 100:
            break
    return regions
