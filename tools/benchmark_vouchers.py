"""用合成的纯图像 PDF 测试凭证检索和金额核对，不需要真实财务数据。

python tools/benchmark_vouchers.py --count 100 --output /tmp/bench
python tools/benchmark_vouchers.py --output /tmp/bench --reuse-inputs
python tools/benchmark_vouchers.py --output /tmp/bench --score-only /tmp/bench/results/对比报告.xlsx
"""

import argparse
import json
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from time import monotonic

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def generate(root, count, font):
    """每三组中第一组注入 90 元差额。每十组中前两组仅凭证号和原金额不同。"""
    refs = list(range(1, count + 1))
    random.Random(20261211).shuffle(refs)
    for folder in ("vouchers", "references"):
        (root / folder).mkdir()
    cases = []
    for i, ref in enumerate(refs):
        group = i - 1 if i % 10 == 1 else i
        day = date(2026, 1, 5) + timedelta(days=group // 3)
        purpose = ("办公用品采购款", "印刷耗材采购款", "会议用品采购款", "档案用品采购款")[group % 4]
        # 同一天、同一对手方和摘要。干扰项的金额可能恰与错填后的金额相同。
        expected = 12800 + group * 137 + (90 if i % 10 == 1 else 0)
        actual = expected + (90 if i % 3 == 0 else 0)
        case = dict(source=f"v{i + 1:04}.pdf", target=f"r{ref:04}.pdf",
                    voucher_id=i + 1, source_amount=actual, reference_amount=expected)
        cases.append(case)
        for folder, filename, value in (("vouchers", case["source"], actual),
                                        ("references", case["target"], expected)):
            lines = [
                "记账凭证", "核算单位：星海科技有限公司", day.strftime("%Y年%m月%d日"),
                f"凭证号：记字第{i + 1:04}号", "销售方名称：晨星文具有限公司",
                f"摘要：支付{purpose}", "会计科目：管理费用—办公费",
                f"借方金额：{value}.00", f"贷方金额：{value}.00",
                "制单：张三", "复核：李四",
            ]
            with Image.new("RGB", (760, 470), "white") as image:
                draw = ImageDraw.Draw(image)
                for j, line in enumerate(lines):
                    draw.text((35, 12 + j * 40), line, font=font, fill="black")
                image.save(root / folder / filename, "PDF", resolution=150)
    (root / "truth.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return cases


def run(root, count):
    from run_ocr import run_ocr_pipeline_with_callback

    done = 0

    def progress(kind, **data):
        nonlocal done
        if kind == "progress":
            done += 1
            if done % 10 == 0:
                print(f"处理文件 {done}/{2 * count}", flush=True)

    start = monotonic()
    result = run_ocr_pipeline_with_callback(
        str(root / "vouchers"), str(root / "references"), str(root / "results"),
        progress, engine="rapid", dpi=150,
    )
    print(f"处理耗时 {monotonic() - start:.1f} 秒", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["report_path"]:
        raise RuntimeError("未导出报告")
    return Path(result["report_path"])


def _text(path):
    import pymupdf as fitz

    if not path.is_file():
        return ""
    with fitz.open(str(path)) as doc:
        return doc[0].get_text()


def score(cases, report):
    """先评估工作簿的实际结果，再按已知正确配对独立评估可搜索 PDF 中的字段。"""
    from openpyxl import load_workbook
    from voucher_fields import compare_fields

    wb = load_workbook(report, read_only=True, data_only=True)
    try:
        data = wb["对比结果"].values
        headers = next(data)
        rows = {}
        for values in data:
            row = dict(zip(headers, values))
            source = row["凭证文件"]
            if source in rows:
                raise ValueError(f"单页样本返回多组结果：{source}")
            rows[source] = row
    finally:
        wb.close()

    totals = Counter({
        "样本组数": len(cases), "缺少结果": 0, "Top1": 0, "Top3": 0,
        "已知差异": 0, "正确定位并准确报告差额": 0,
        "差异漏报或差额错误": 0, "其中首选参照错误或缺失": 0, "其中误判金额一致": 0,
        "无差异误报金额差异": 0, "无差异误报字段冲突": 0,
        "按真值配对凭证金额正确": 0, "按真值配对参照金额正确": 0, "按真值配对差异检出": 0,
    })
    states = Counter()
    errors = []
    for case in cases:
        source, target = case["source"], case["target"]
        expected = case["source_amount"] - case["reference_amount"]
        row = rows.get(source, {})
        status = row.get("核查状态", "缺少结果")
        states[status] += 1
        top1 = row.get("参照文件") == target and row.get("参照页码") == 1
        candidates = re.findall(r"r[0-9]{4}\.pdf(?= P1\b)", row.get("候选详情") or "")
        totals["缺少结果"] += not row
        totals["Top1"] += top1
        totals["Top3"] += target in candidates[:3]
        if expected:
            totals["已知差异"] += 1
            correct = (top1 and status == "金额差异" and row["差额"] == expected
                       and row["凭证金额"] == case["source_amount"]
                       and row["参照金额"] == case["reference_amount"])
            totals["正确定位并准确报告差额"] += correct
            totals["差异漏报或差额错误"] += not correct
            totals["其中首选参照错误或缺失"] += not top1
            totals["其中误判金额一致"] += status == "金额一致"
        else:
            totals["无差异误报金额差异"] += status == "金额差异"
            totals["无差异误报字段冲突"] += status == "字段冲突"
            correct = top1 and status in ("待复核", "金额一致")
        # 独立核对真值指定的原件，不将错误候选混入字段评估。
        fields = compare_fields(
            _text(report.parent / "凭证_可搜索" / source),
            _text(report.parent / "参照资料_可搜索" / target),
        )
        left_ok = fields.source_amount == f"{case['source_amount']}.00"
        right_ok = fields.reference_amount == f"{case['reference_amount']}.00"
        totals["按真值配对凭证金额正确"] += left_ok
        totals["按真值配对参照金额正确"] += right_ok
        if expected and left_ok and right_ok and fields.status == "金额差异":
            totals["按真值配对差异检出"] += Decimal(fields.difference) == expected
        if not (correct and left_ok and right_ok):
            errors.append(dict(source=source, target=target, top1=row.get("参照文件"),
                               status=status, candidates=candidates, expected=expected,
                               reported=row.get("差额"), extraction=fields.details))
    return {"指标": totals, "报告状态": states, "异常样本": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, help="新建样本组数，默认 100")
    parser.add_argument("--output", type=Path, help="测试目录，默认创建临时目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-inputs", action="store_true", help="复用已有样本，重新执行 OCR")
    mode.add_argument("--score-only", type=Path, help="对指定的对比报告重新评分，无需重新执行 OCR")
    parser.add_argument("--font", type=Path, help="简体中文字体文件")
    parser.add_argument("--font-index", type=int, help="TTC 字体索引")
    args = parser.parse_args()
    reuse = args.reuse_inputs or args.score_only
    if reuse and (not args.output or args.count is not None):
        parser.error("复用时需指定 --output 样本目录，不再传入 --count")
    if args.count is not None and not 1 <= args.count <= 9999:
        parser.error("样本数应在 1 到 9999 之间")
    root = args.output or Path(tempfile.mkdtemp(prefix="voucher-benchmark-"))
    print("测试目录", root.resolve(), flush=True)
    if reuse:
        cases = json.loads((root / "truth.json").read_text(encoding="utf-8"))
        for key, prefix in [("source", "v"), ("target", "r")]:
            expected = {f"{prefix}{i + 1:04}.pdf" for i in range(len(cases))}
            if not cases or {case[key] for case in cases} != expected:
                parser.error("样本清单不匹配")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            parser.error("生成样本需要空目录，或用 --reuse-inputs 重新处理已生成的样本")
        noto = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        font = args.font or (noto if noto.exists() else Path("C:/Windows/Fonts/msyh.ttc"))
        if not font.is_file():
            parser.error("请用 --font 指定已安装的中文字体")
        index = args.font_index if args.font_index is not None else (2 if font == noto else 0)
        cases = generate(root, args.count or 100, ImageFont.truetype(str(font), 26, index=index))
    report = args.score_only or run(root, len(cases))
    print(json.dumps(score(cases, report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
