import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from openpyxl import load_workbook

from review_report import SHEET, write_report
from review_window import ReviewBook, ReviewWindow, _amount_regions, render_page


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pdf = Path(directory.name) / "测试凭证.pdf"
        with fitz.open() as doc:
            for label in ("one", "two"):
                page = doc.new_page(width=400, height=200)
                page.insert_text((100, 100), label)
            doc.save(str(self.pdf))
        source = {"凭证文件": self.pdf.name, "凭证页码": 1, "凭证路径": str(self.pdf)}
        rows = [
            {**source, "核查状态": "未找到"},
            {**source, "参照路径": str(self.pdf), "参照文件": self.pdf.name,
             "参照页码": 2, "核查状态": "金额差异", "凭证金额": "12890.00",
             "参照金额": "12800.00", "差额": "+90.00"},
        ]
        self.path = self.pdf.with_suffix(".xlsx")
        write_report(self.path, rows, [], {"status": "success"})
        self.book = ReviewBook(self.path)

    def test_order_save_literal_manual_fields_without_changing_machine_results(self):
        self.assertEqual(self.book.queue(), [3, 2])
        self.book.save(3, "标记异常", "=A1", "=1+2")
        self.book.save(2, "暂时跳过", "赵", "#N/A")
        self.assertEqual(ReviewBook(self.path).queue(), [2, 3])
        book = load_workbook(self.path)
        self.addCleanup(book.close)
        sheet = book[SHEET]
        self.assertEqual(sheet["D3"].value, "金额差异")
        self.assertEqual(sheet["G3"].value, 90)
        self.assertEqual(sheet["O3"].value, "标记异常")
        for cell, value in (("P3", "=A1"), ("Q3", "=1+2"), ("Q2", "#N/A")):
            self.assertEqual((sheet[cell].value, sheet[cell].data_type), (value, "s"))
        self.assertTrue(sheet["R3"].value)
        self.assertIn("文件清单", book.sheetnames)

    def test_rejects_incomplete_or_stale_decision(self):
        for decision, reviewer in (("", "赵"), ("确认一致", "  ")):
            with self.assertRaises(ValueError):
                self.book.save(2, decision, reviewer, "")
        concurrent = ReviewBook(self.path)
        concurrent.save(3, "标记异常", "陈", "保留")
        with self.assertRaisesRegex(ValueError, "更新"):
            self.book.save(3, "确认一致", "李", "过期")
        self.assertEqual(ReviewBook(self.path).rows[3]["复核意见"], "保留")

    def test_failed_replace_keeps_previous_report_and_discards_staged_edits(self):
        before = self.path.read_bytes()
        with patch("review_window.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.book.save(2, "标记异常", "李", "不应写入")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(set(self.path.parent.iterdir()), {self.pdf, self.path})
        self.book.save(3, "标记异常", "林", "")
        self.assertFalse(ReviewBook(self.path).rows[2]["复核意见"])

    def test_concurrent_publication_respects_existing_lock(self):
        lock = self.path.with_name(f".{self.path.name}.review.lock")
        lock.touch()
        with self.assertRaisesRegex(ValueError, "正在保存"):
            self.book.save(2, "暂时跳过", "李", "待确认")
        self.assertTrue(lock.exists())
        self.assertEqual(self.path.read_bytes(), self.book.snapshot)

    def report_with_hashes(self):
        pdf = self.pdf
        reference = pdf.with_name("参照.pdf")
        reference.write_bytes(pdf.read_bytes())
        rows = [dict(self.book.rows[3], 参照文件=reference.name, 参照路径=str(reference),
                     参照金额区域="[[0.1,0.2,0.5,0.4],[0.1,0.4,0.5,0.6]]", 凭证金额区域="malformed"),
                self.book.rows[2]]
        files = [{"原件路径": str(path), "原件SHA256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in (pdf, reference)]
        path = pdf.with_name("含校验值.xlsx")
        write_report(path, rows, files, {"status": "success"})
        return ReviewBook(path), reference

    def test_changed_reference_blocks_confirmation_but_not_anomaly(self):
        book, reference = self.report_with_hashes()
        self.assertEqual(book.verify(reference), reference)
        reference.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "已更改"):
            book.verify(reference)
        with self.assertRaisesRegex(ValueError, "已更改"):
            book.save(2, "确认一致", "赵", "")
        book.save(2, "标记异常", "赵", "参照已更改")
        self.assertEqual(ReviewBook(book.path).rows[2]["复核结论"], "标记异常")

    def test_verified_report_requires_both_files_and_fresh_digests_before_confirmation(self):
        book, reference = self.report_with_hashes()
        book.verify(self.pdf)
        book.verify(reference)
        with patch("review_window.file_sha256", return_value="invalid"):
            with self.assertRaisesRegex(ValueError, "已更改"):
                book.save(2, "确认一致", "李", "")
        book.save(2, "确认一致", "李", "")
        with self.assertRaisesRegex(ValueError, "缺少"):
            book.save(3, "确认一致", "李", "")
        self.pdf.unlink()
        with self.assertRaises(FileNotFoundError):
            book.save(2, "确认一致", "李", "")
        book.save(3, "暂时跳过", "李", "未找到资料")

    def test_legacy_report_without_regions_or_hashes_requires_both_exact_pages(self):
        workbook = load_workbook(self.path)
        workbook[SHEET].delete_cols(19, 2)
        workbook[SHEET]["I3"] = 3  # only two pages in this original
        workbook.save(self.path)
        workbook.close()
        legacy = ReviewBook(self.path)
        with self.assertRaisesRegex(ValueError, "缺少"):
            legacy.save(2, "确认一致", "李", "")
        with self.assertRaisesRegex(ValueError, "页码"):
            legacy.save(3, "确认一致", "李", "")
        self.assertFalse(ReviewBook(self.path).rows[3]["复核结论"])

    def test_unreadable_evidence_prevents_confirmation_even_if_hashes_match(self):
        book, _ = self.report_with_hashes()
        with patch("review_window.render_page", side_effect=ValueError("原件无法渲染")):
            with self.assertRaisesRegex(ValueError, "无法渲染"):
                book.save(2, "确认一致", "陈", "")
        self.assertFalse(ReviewBook(book.path).rows[2]["复核结论"])

    def test_bad_amount_regions_are_ignored_individually(self):
        for value in (None, "", "oops", "{}", "[null]", "NaN", "[0,0,1,1]"):
            self.assertEqual(_amount_regions(value), [])
        mixed = ('[[0,0.2,0.7,1], [0,0,NaN,1], ["0",0,1,1], [false,0,1,1],'
                 ' [0.5,0,0.5,1], [0,0,1,1.5], [0.1,0,0.5,0.8]]')
        self.assertEqual(_amount_regions(mixed), [[0, .2, .7, 1], [.1, 0, .5, .8]])

    def test_local_render_requires_valid_pdf_and_exact_page(self):
        image, count = render_page(self.pdf, 2, 500)
        self.assertEqual((image.size, count), ((500, 250), 2))
        for path, page in ((None, 1), (self.path, 1), (self.pdf, 3), (self.pdf, 0),
                           (self.pdf, True), (self.pdf, 1.5), (self.pdf, None),
                           ("//server/share/file.pdf", 1), ("https://example.org/x.pdf", 1)):
            with self.assertRaises(ValueError):
                render_page(path, page, 500)
        with self.assertRaises(FileNotFoundError):
            render_page(self.path.parent / "missing.pdf", 1, 500)

    def test_empty_report(self):
        empty = self.path.parent / "empty.xlsx"
        write_report(empty, [], [], {"status": "failed"})
        with self.assertRaisesRegex(ValueError, "没有可复核"):
            ReviewBook(empty)

    @unittest.skipUnless(os.name == "nt" or os.environ.get("DISPLAY"), "需要图形显示")
    def test_navigation_and_unsaved_guard(self):
        import tkinter as tk

        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        book, reference = self.report_with_hashes()
        window = ReviewWindow(root, book)
        root.update()
        self.assertEqual(window.reference.number, 2)
        window.reference.reset()
        canvas = window.reference.canvas
        self.assertEqual(len(canvas.find_withtag("amount-region")), 2)
        self.assertIn("OCR 金额区域", window.reference.label.cget("text"))
        self.assertFalse(window.source.canvas.find_withtag("amount-region"))
        window.reference.zoom_by(1.25)
        x0, _, x1, _ = canvas.coords(canvas.find_withtag("amount-region")[0])
        self.assertAlmostEqual(x1 - x0, window.reference.photo.width() * .4 + 6)
        window.reference.previous.invoke()
        self.assertEqual(window.reference.number, 1)
        self.assertFalse(canvas.find_withtag("amount-region"))
        self.assertIsNotNone(window.reference.photo)
        window.reference.reset()
        self.assertEqual(window.reference.number, 2)
        reference.write_bytes(b"changed")
        window.reference.reset()
        self.assertIsNone(window.reference.photo)
        self.assertIn("校验失败", canvas.itemcget(canvas.find_all()[0], "text"))
        window.decision.set("标记异常")
        window.reviewer.insert(0, "陈")
        with patch("review_window.messagebox.askyesnocancel", return_value=None):
            window.go(1)
        self.assertEqual(window.index, 0)
        self.assertTrue(window.save())
        window.go(1)
        self.assertEqual(window.index, 1)
        self.assertIsNone(window.reference.photo)
        self.assertEqual(ReviewBook(book.path).rows[2]["复核结论"], "标记异常")


if __name__ == "__main__":
    unittest.main()
