"""Exercise the saved PDF itself, including the previously lost first page."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

from searchable_pdf import create_searchable_pdf


class SearchablePDFTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "凭证.pdf"
        self.output = Path(folder.name) / "核查" / "可搜索.pdf"

    def make_scan(self, count=1, cropped=False):
        with fitz.open() as doc:
            image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
            image.clear_with(127)
            for index in range(count):
                page = doc.new_page(width=260, height=340)
                page.insert_image(page.rect, pixmap=image)
                if cropped:
                    page.set_cropbox(fitz.Rect(30, 20, 180, 300))
                    page.set_rotation(index * 90)
            doc.save(str(self.source))

    def test_single_page_first_header_without_leading_newline(self):
        self.make_scan()
        self.assertTrue(create_searchable_pdf(
            self.source, self.output, "=== 第1页 ===\n记账凭证\n借方金额：￥12,890.00"
        ))
        with fitz.open(str(self.source)) as src, fitz.open(str(self.output)) as dst:
            self.assertTrue(dst[0].search_for("记账凭证"))
            self.assertTrue(dst[0].search_for("12,890.00"))
            self.assertNotIn("第1页", dst[0].get_text())
            self.assertEqual(src[0].get_pixmap().samples, dst[0].get_pixmap().samples)
            self.assertFalse(src[0].get_text())

    def test_plain_text_for_a_single_scan(self):
        self.make_scan()
        self.assertTrue(create_searchable_pdf(self.source, self.output, "发票号码 000245"))
        with fitz.open(str(self.output)) as dst:
            self.assertTrue(dst[0].search_for("000245"))

    def test_missing_dependency_is_not_a_successful_file_copy(self):
        self.make_scan()
        with patch.dict("sys.modules", {"pymupdf": None}), self.assertLogs(
            "searchable_pdf", "ERROR"
        ):
            self.assertFalse(create_searchable_pdf(self.source, self.output, {1: "凭证"}))
            self.assertFalse(self.output.exists())

    def test_page_numbers_from_legacy_text(self):
        self.make_scan(2)
        text = "=== 第1页 ===\r\n凭证首页\r\n\r\n=== 第2页 ===\r\n附件末页"
        self.assertTrue(create_searchable_pdf(self.source, self.output, text))
        with fitz.open(str(self.output)) as dst:
            self.assertEqual(dst[0].get_text().strip(), "凭证首页")
            self.assertEqual(dst[1].get_text().strip(), "附件末页")

    def test_rotated_cropped_scans_do_not_clip_dense_ocr_or_change_pixels(self):
        self.make_scan(4, cropped=True)
        pages = {
            1: "发票" * 900 + "长行末尾",
            2: "转账\n" * 400 + "末行凭证",
            3: "凭证号 0003532\n=== 第5页 ===\n借方：1,123.00",
            4: "资料\n第四张回单",
        }
        self.assertTrue(create_searchable_pdf(self.source, self.output, pages))
        with fitz.open(str(self.source)) as src, fitz.open(str(self.output)) as dst:
            self.assertEqual(len(dst), len(pages))
            for idx, text in pages.items():
                before, after = src[idx - 1], dst[idx - 1]
                self.assertEqual(before.get_pixmap().samples, after.get_pixmap().samples)
                self.assertEqual("".join(after.get_text().split()), "".join(text.split()))

    def test_invalid_or_missing_page_does_not_publish_partial_result(self):
        self.make_scan(2)
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous result")
        for data in (
            {1: "首页"},
            {1: "首页", 2: "  "},
            {1: "首页", 2: "附件", 3: "多余页"},
            "=== 第1页 ===\n首页\n=== 第1页 ===\n重复页\n=== 第2页 ===\n附件",
        ):
            with self.subTest(data=data), self.assertLogs("searchable_pdf", "ERROR"):
                self.assertFalse(create_searchable_pdf(self.source, self.output, data))
                self.assertEqual(self.output.read_bytes(), b"previous result")

    def test_silent_text_loss_is_detected_after_save(self):
        self.make_scan()
        with patch.object(fitz.Page, "insert_text", return_value=1), self.assertLogs(
            "searchable_pdf", "ERROR"
        ):
            self.assertFalse(create_searchable_pdf(self.source, self.output, {1: "发票"}))
            self.assertFalse(self.output.exists())

    def test_never_replace_input(self):
        self.make_scan()
        original = self.source.read_bytes()
        with self.assertLogs("searchable_pdf", "ERROR"):
            self.assertFalse(create_searchable_pdf(self.source, self.source, {1: "凭证"}))
        self.assertEqual(self.source.read_bytes(), original)
