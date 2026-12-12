"""将按页 OCR 结果作为不可见文本写入扫描件，并验证导出文件。"""

import logging
import re
import tempfile
from pathlib import Path
from typing import Dict, Optional, Union

from review_report import file_sha256

logger = logging.getLogger(__name__)
_PAGE_HEADER = re.compile(r"^===[ \t]*第[ \t]*(\d+)[ \t]*页[ \t]*===[ \t]*\r?$", re.M)


def _parse_legacy(text: str) -> Dict[int, str]:
    """兼容旧调用方首行直接以 === 第1页 === 开头的字符串。"""
    parts = _PAGE_HEADER.split(text)
    if len(parts) == 1:
        return {1: text}
    if parts[0].strip():
        raise ValueError("首个页码标记前存在未归属文本")
    pages = {}
    for number, content in zip(parts[1::2], parts[2::2]):
        page_num = int(number)
        if page_num in pages:
            raise ValueError(f"第 {page_num} 页重复")
        pages[page_num] = content
    return pages


def _insert_layer(page, text: str) -> None:
    # PyMuPDF 写入坐标基于未旋转的可见区域。china-s 采用全角字宽。
    # 输入只有逐页全文，不含文字坐标，因此保留原行和词组，按最长行缩放。
    lines = [line.strip().replace("\t", " ") for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"第 {page.number + 1} 页无有效 OCR 文本")
    rect = page.rect * page.derotation_matrix
    line_height = 1.4
    size = min(10, rect.width / (max(map(len, lines)) + 2),
               rect.height / (line_height * len(lines) + 2))
    page.insert_text(
        (size, size * 1.5), lines, fontname="china-s", fontsize=size,
        lineheight=line_height, render_mode=3,
    )


def create_searchable_pdf(
    input_pdf: Path, output_pdf: Path, ocr_text: Union[str, Dict[int, str]],
    *, expected_sha256: Optional[str] = None,
) -> bool:
    """要求页码从 1 开始且完整。逐页回读成功后才替换目标文件。"""
    try:
        import pymupdf as fitz

        source, target = Path(input_pdf), Path(output_pdf)
        if target.exists() and target.samefile(source):
            raise ValueError("不能覆盖原始 PDF")
        pages = _parse_legacy(ocr_text) if isinstance(ocr_text, str) else ocr_text
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(target.parent)) as folder:
            pending = Path(folder) / "searchable.pdf"
            with fitz.open(str(source)) as doc:
                if not len(doc) or set(pages) != set(range(1, len(doc) + 1)):
                    raise ValueError(f"OCR 页码与原 PDF 的 {len(doc)} 页不一致")
                for index, page in enumerate(doc, 1):
                    _insert_layer(page, pages[index])
                doc.save(str(pending), deflate=True)

            # 保存成功不代表可检索。截断、丢字、字库不支持等均视为导出失败。
            with fitz.open(str(pending)) as check:
                if len(check) != len(pages):
                    raise ValueError("导出 PDF 页数不一致")
                for index, page in enumerate(check, 1):
                    expected = "".join(pages[index].split())
                    if expected not in "".join(page.get_text().split()):
                        raise ValueError(f"第 {index} 页无法完整回读 OCR 文本")
            if expected_sha256 and file_sha256(source) != expected_sha256:
                raise ValueError("处理期间原件已更改，请重新核查")
            pending.replace(target)
        return True
    except Exception as exc:
        logger.error("创建可搜索 PDF 失败 (%s): %s", input_pdf, exc)
        return False
