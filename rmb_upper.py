"""读取明确的人民币大写金额，仅用于核对同一字段的小写数值。"""

import re
from decimal import Decimal
from typing import Optional


_DIGITS = "零壹贰叁肆伍陆柒捌玖"
_NONZERO = f"[{_DIGITS[1:]}]"
_GROUP = f"[{_DIGITS}仟佰拾]"
_YUAN = re.compile(rf"(?:({_GROUP}+)亿)?(?:({_GROUP}+)万)?({_GROUP}*)")
_PLACE = re.compile(rf"(零?)({_NONZERO})([仟佰拾]?)")
_UNITS = {"仟": 1000, "佰": 100, "拾": 10, "": 1}
_AMOUNT = re.compile(
    r"(?:人民币)?(负?)([^元圆]+)[元圆]"
    rf"(?:[整正]|({_NONZERO})角(?:({_NONZERO})分|[整正]?)|零?({_NONZERO})分)"
)


def _whole_yuan(text: str) -> Optional[int]:
    if text == "零":
        return 0
    groups = _YUAN.fullmatch(text)
    if not groups:
        return None
    total = 0
    previous = None
    for group, scale in zip(groups.groups(), (100_000_000, 10_000, 1)):
        if not group:
            continue
        pos = 0
        while pos < len(group):
            token = _PLACE.match(group, pos)
            if not token:
                return None
            zero, digit, unit = token.groups()
            place = _UNITS[unit] * scale
            # 只接受位值严格递减、跳位有“零”的写法。“壹佰壹”可能漏字，不能猜成 101。
            if previous is not None and place >= previous:
                return None
            if bool(zero) != (previous is not None and previous > 10 * place):
                return None
            total += _DIGITS.index(digit) * place
            previous = place
            pos = token.end()
    return total or None


def parse_upper_yuan(text: str) -> Optional[Decimal]:
    """不补单位或修正 OCR 错字。格式不明确时留给人工复核。"""
    match = _AMOUNT.fullmatch(re.sub(r"\s+", "", text).removeprefix(":"))
    if not match:
        return None
    negative, integer, jiao, fen, fen_only = match.groups()
    yuan = _whole_yuan(integer)
    if yuan is None:
        return None
    cents = _DIGITS.index(jiao or "零") * 10 + _DIGITS.index(fen or fen_only or "零")
    amount = Decimal(yuan * 100 + cents).scaleb(-2)
    return -amount if negative else amount
