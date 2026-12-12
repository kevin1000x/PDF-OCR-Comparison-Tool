"""本地凭证核查。CLI 和桌面端使用同一个处理流程。"""

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from content_matcher import ContentMatcher, PageFeatures, VoucherGroupMatcher
from review_report import file_sha256, write_report
from searchable_pdf import create_searchable_pdf
from voucher_grouper import VoucherGrouper
from voucher_fields import amount_regions

logger = logging.getLogger(__name__)
MODES = {"rapid": "rapid_only", "hybrid": "smart", "deepseek": "deepseek_only"}


def find_pdfs(folder: str) -> List[Path]:
    """按稳定顺序遍历。不能忽略无读取权限的子目录。"""
    def on_error(error):
        raise error

    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"文件夹不存在：{root}")
    return sorted(
        Path(directory) / name
        for directory, _, names in os.walk(root, onerror=on_error)
        for name in names if name.lower().endswith(".pdf")
    )


def _make_engine(engine, threshold):
    from hybrid_ocr_engine import get_hybrid_engine

    if engine == "rapid":
        # 先报告依赖问题，避免每页都触发延迟加载失败。
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
    return get_hybrid_engine(mode=MODES[engine], confidence_threshold=threshold)


def _timestamp():
    return datetime.now().strftime("OCR_结果_%Y%m%d_%H%M%S_%f")


def _output_directory(target):
    # 复核人可能已在上次的 Excel 中签署。多次运行保留各自的输出。
    target.mkdir(parents=True, exist_ok=True)
    if any((target / name).exists() for name in ("对比报告.xlsx", "凭证_可搜索", "参照资料_可搜索")):
        target = target / _timestamp()
        target.mkdir()
    for name in ("凭证_可搜索", "参照资料_可搜索"):
        (target / name).mkdir()
    return target


def _recognize(path, ocr, dpi, notify):
    """每次仅渲染一页，避免长扫描件一次性解码耗尽内存。"""
    import pymupdf as fitz
    from PIL import Image

    pages = []
    with fitz.open(str(path)) as doc:
        if not doc.is_pdf or doc.needs_pass or not len(doc):
            raise ValueError("不是有效 PDF、文件加密或没有可读页")
        for n, page in enumerate(doc, 1):
            notify("status", text=f"{path.name}  第 {n}/{len(doc)} 页")
            try:
                if page.rect.get_area() * (dpi / 72) ** 2 > 60_000_000:
                    raise ValueError("页面过大，请降低 DPI")
                pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
                with Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as image:
                    width, height = image.size
                    del pix
                    result = ocr.recognize_pdf_page(image, n)
                text = result.get_full_text().strip()
                if not text:
                    raise ValueError("未识别到文字，请检查是否为空页")
                confidence = getattr(result, "avg_confidence", None)
                # 全页均值可能掩盖金额、日期或编号中单行的低置信度。
                tokens = getattr(result, "results", ())
                for token in tokens:
                    if any(ch.isdigit() for ch in token.text):
                        if confidence is None or not 0 <= token.confidence <= 1:
                            confidence = None
                            break
                        confidence = min(confidence, token.confidence)
                pages.append((text, confidence, amount_regions(tokens, width, height)))
            except InterruptedError:
                raise
            except Exception as exc:
                raise ValueError(f"第 {n} 页：{exc}") from exc
    return pages


def _process_file(path, dest, ocr, options, cache, notify):
    """所有页面和导出均成功后，整份文件才可进入索引。缓存只存在于本次重试会话。"""
    fingerprint = file_sha256(path)
    key = (str(path), options, fingerprint)
    pages = cache.get(key) if cache is not None else None
    reused = pages is not None
    if not reused:
        pages = _recognize(path, ocr, options[1], notify)
    notify("status", text=f"验证文本层：{path.name}")
    texts = {i: item[0] for i, item in enumerate(pages, 1)}
    if not create_searchable_pdf(path, dest, texts, expected_sha256=fingerprint):
        raise ValueError("不能写入或完整回读 PDF 文本层，请检查文件与输出权限")
    if cache is not None:
        cache[key] = pages
    features = [PageFeatures(str(path), n, text, "未分类", confidence=confidence, amount_regions=regions)
                for n, (text, confidence, regions) in enumerate(pages, 1)]
    return features, reused, fingerprint


def _page_fields(group, result):
    return {
        "凭证路径": str(group.file_path), "凭证页码": result.voucher_page,
        "参照路径": result.target_path, "参照页码": result.target_page or "",
        "相似度": result.similarity if result.target_path else "",
        "参照金额": result.reference_amount, "差额": result.difference,
        "核查状态": result.match_status, "核查说明": result.explanation,
        "参照金额区域": json.dumps(result.reference_regions),
    }


def _review(vouchers, references, incomplete, notify):
    index = ContentMatcher({})
    index.build_reference_index(references)
    matcher = VoucherGroupMatcher(index)
    groups = VoucherGrouper().group_pages(vouchers)
    results = []
    for i, group in enumerate(groups, 1):
        notify("status", text=f"核对凭证组 {i}/{len(groups)}")
        result = matcher.match_group(group)
        if incomplete:
            for candidate in (result, *result.alternatives):
                candidate.require_review("输入文件未全部处理，候选或重复引用可能不完整")
        results.append(result)
    matcher.flag_reused_pages(results)
    rows = []
    for group, result in zip(groups, results):
        attachment = result.attachment_review
        primary = _page_fields(group, result)
        candidates = []
        if result.alternatives:
            candidates.append({**primary, "候选顺位": 1})
            for rank, other in enumerate(result.alternatives, 2):
                candidates.append({**_page_fields(group, other), "候选顺位": rank})
        rows.append({
            **primary, "候选页": candidates, "候选详情": result.match_details,
            "凭证文件": result.source_file, "参照文件": result.target_file,
            "附件页码": result.attachment_pages,
            "声明张数": attachment.declared_count if attachment else None,
            "归组页数": result.attachment_count, "附件提示": attachment.reason if attachment else "",
            "凭证金额": result.source_amount,
            "凭证金额区域": json.dumps(group.voucher_page.amount_regions),
        })
    summary = matcher.generate_summary(results)
    return rows, {
        "total_groups": len(results), "matched": summary["matched"],
        "conflicts": summary["conflicts"], "pending": summary["pending"],
        "unmatched": summary["not_found"], "partial": summary["partial"],
    }


def run_ocr_pipeline_with_callback(
    voucher_folder: str, reference_folder: str, output_folder: str, callback=None,
    engine: str = "rapid", dpi: int = 150, confidence_threshold: float = 0.85,
    retry_cache=None,
) -> Dict:
    """回调可抛出 InterruptedError 取消。文件处理状态和业务核查结论分开统计。"""
    def notify(kind, **kwargs):
        if callback:
            callback(kind, **kwargs)

    stats = dict(status="failed", errors=[], report_path="", output_folder=str(output_folder),
                 voucher_files=0, reference_files=0, successful_files=0, failed_files=0,
                 voucher_pages=0, reference_pages=0, total_groups=0, matched=0,
                 conflicts=0, pending=0, partial=0, unmatched=0, rapid_calls=0,
                 deepseek_calls=0, fallback_count=0)

    def fail(reason, status="failed"):
        stats["status"] = status
        stats["errors"].append(reason)
        notify("log", text=reason)
        return stats

    try:
        voucher, reference, output = [
            Path(path).expanduser().resolve()
            for path in (voucher_folder, reference_folder, output_folder)
        ]
        if voucher.is_relative_to(reference) or reference.is_relative_to(voucher):
            return fail("凭证和参照资料须使用两个互不包含的文件夹，以免与自身比对")
        if output.is_relative_to(voucher) or output.is_relative_to(reference):
            return fail("请将输出文件夹放在两个输入文件夹之外，避免重复读取结果")
        if engine not in MODES or not 72 <= dpi <= 600 or not 0 <= confidence_threshold <= 1:
            return fail("请检查 OCR 引擎、DPI 和识别置信度设置")
        vouchers, refs = find_pdfs(voucher), find_pdfs(reference)
        stats.update(voucher_files=len(vouchers), reference_files=len(refs))
        notify("inventory", voucher_files=len(vouchers), reference_files=len(refs))
        if not vouchers or not refs:
            missing = "、".join(label for label, items in (("凭证", vouchers), ("参照资料", refs)) if not items)
            return fail(f"{missing}文件夹没有 PDF，未开始核查", "no_files")
        notify("status", text="检查识别引擎")
        ocr = _make_engine(engine, confidence_threshold)
        output = _output_directory(output)
        stats["output_folder"] = str(output)
    except InterruptedError:
        raise
    except Exception as exc:
        return fail(f"初始化失败：{exc}")

    manifest = []
    total = len(vouchers) + len(refs)
    ref_pages, voucher_pages = [], []
    options = (engine, dpi, confidence_threshold)
    for label, root, inputs, accepted in (
        ("参照资料", reference, refs, ref_pages), ("凭证", voucher, vouchers, voucher_pages)
    ):
        for path in inputs:
            relative = path.relative_to(root)
            notify("file", text=str(relative))
            record = {"类型": label, "相对路径": str(relative), "原件路径": str(path)}
            try:
                if not path.is_file() or not path.resolve().is_relative_to(root) or path.is_symlink():
                    raise ValueError("请使用输入目录中的普通 PDF 文件")
                dest = output / f"{label}_可搜索" / relative
                pages, reused, fingerprint = _process_file(path, dest, ocr, options, retry_cache, notify)
            except InterruptedError:
                raise
            except Exception as exc:
                stats["failed_files"] += 1
                stats["errors"].append(f"{label}/{relative}：{exc}")
                record.update(状态="失败", 页数=0, 说明=str(exc))
                notify("log", text=f"失败：{stats['errors'][-1]}")
            else:
                accepted.extend(pages)
                stats["successful_files"] += 1
                action = "复用识别结果" if reused else "已识别"
                record.update(状态="成功", 页数=len(pages), 说明=action, 原件SHA256=fingerprint)
                notify("log", text=f"{action}：{label}/{relative}（{len(pages)} 页）")
            manifest.append(record)
            notify("progress", value=90 * len(manifest) / total)

    stats.update(reference_pages=len(ref_pages), voucher_pages=len(voucher_pages))
    try:
        if hasattr(ocr, "get_stats"):
            counts = ocr.get_stats()
            for name in ("rapid_calls", "deepseek_calls", "fallback_count"):
                stats[name] = counts.get(name, 0)
        rows = []
        if ref_pages and voucher_pages:
            rows, summary = _review(voucher_pages, ref_pages, bool(stats["failed_files"]), notify)
            stats.update(summary)
            stats["status"] = "partial" if stats["failed_files"] else "success"
        else:
            stats["errors"].append("至少一侧没有完整可用的文件，未执行核查")
        notify("status", text="保存核查底稿")
        report = output / "对比报告.xlsx"
        write_report(report, rows, manifest, stats)
        stats["report_path"] = str(report)
    except InterruptedError:
        raise
    except Exception as exc:
        return fail(f"核查或报告生成失败：{exc}")
    notify("log", text=f"核查底稿：{report}")
    return stats


def run_ocr_pipeline(voucher_folder, reference_folder, output_folder, **options):
    return run_ocr_pipeline_with_callback(voucher_folder, reference_folder, output_folder, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description="凭证核查：搜索参照页、提示金额差异、生成可复核底稿")
    parser.add_argument("voucher_folder", help="凭证文件夹")
    parser.add_argument("reference_folder", help="参照资料文件夹")
    parser.add_argument("output_folder", nargs="?", default=_timestamp(), help="输出文件夹")
    parser.add_argument("--engine", choices=tuple(MODES), default="rapid")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    try:
        stats = run_ocr_pipeline(**vars(args))
    except (KeyboardInterrupt, InterruptedError):
        return 130
    for error in stats["errors"]:
        logger.error("%s", error)
    print(f"文件成功 {stats['successful_files']}，失败 {stats['failed_files']}。"
          f"共 {stats['total_groups']} 组，金额一致 {stats['matched']}，差异或冲突 {stats['conflicts']}，"
          f"待复核 {stats['pending']}，未找到 {stats['unmatched']}。")
    if stats["report_path"]:
        print("核查底稿：", stats["report_path"])
    return {"success": 0, "partial": 2}.get(stats["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
