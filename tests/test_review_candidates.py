"""Structured choices must bind the signed decision to the page actually reviewed."""

import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from openpyxl import load_workbook

from review_report import file_sha256, write_report
from review_window import ReviewBook, ReviewWindow


def records(sheet):
    rows = iter(sheet.values)
    columns = next(rows)
    return [dict(zip(columns, values)) for values in rows]


class CandidateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "底稿.xlsx"
        self.source, self.ref, self.other = [
            root / name / "原件.pdf" for name in ("凭证", "一册", "二册")
        ]
        manifest = []
        for path in (self.source, self.ref, self.other):
            path.parent.mkdir()
            with fitz.open() as doc:
                for n in (1, 2):
                    doc.new_page(width=400, height=200).insert_text((30, 40), str(n))
                doc.save(path)
            manifest.append({"原件路径": str(path), "原件SHA256": file_sha256(path), "页数": 2,
                             "状态": "成功", "类型": "凭证" if path == self.source else "参照资料"})
        candidates = [
            {"凭证路径": str(self.source), "凭证页码": 1, "候选顺位": rank,
             "参照路径": str(path), "参照页码": n, "相似度": 1 - rank / 100,
             "参照金额": amount, "差额": 12890 - amount,
             "核查状态": "待复核" if rank == 1 else "金额差异", "核查说明": f"候选证据{rank}",
             "参照金额区域": "[[0.1,0.1,0.3,0.2]]" if rank == 2 else "[]"}
            for rank, (path, n, amount) in enumerate(
                [(self.ref, 1, 12890), (self.ref, 2, 12800), (self.other, 1, 12980)], 1)
        ]
        row = {**candidates[0], "凭证文件": self.source.name, "凭证金额": 12890,
               "参照文件": self.ref.name, "候选页": candidates, "候选详情": "仅供展示"}
        self.row, self.manifest = row, manifest
        write_report(self.path, [row], manifest, {"status": "success"})
        self.book = ReviewBook(self.path)

    def read(self):
        wb = load_workbook(self.path)
        self.addCleanup(wb.close)
        return wb

    def test_change_reopen_update_note_then_restore_original(self):
        self.book.save(2, "标记异常", "陈", "多出90", choice=1, reason="=B2")
        book = ReviewBook(self.path)
        self.assertEqual(book.selected(2), 1)
        row = book.rows[2]
        self.assertEqual((row["参照页码"], row["差额"], row["核查状态"]), (1, 0, "待复核"))
        self.assertEqual((row["复核参照页码"], row["复核参照金额"], row["复核差额"]), (2, 12800, 90))
        book.save(2, "暂时跳过", "赵", "补查")
        self.assertEqual(book.rows[2]["改选人"], "陈")
        book.save(2, "标记异常", "赵", "查二册", choice=2, reason="目录不同")
        self.assertEqual(ReviewBook(self.path).rows[2]["复核参照路径"], str(self.other))
        book.save(2, "确认一致", "李", "已核实", choice=0, reason="恢复原推荐")
        self.assertEqual(ReviewBook(self.path).selected(2), 0)
        wb = self.read()
        first, second, third = records(wb["改选记录"])
        self.assertEqual(first["改选理由"], "=B2")
        self.assertEqual((first["复核结论"], first["复核意见"]), ("标记异常", "多出90"))
        self.assertEqual(second["改选前页码"], 2)
        self.assertEqual(third["改选前路径"], str(self.other))
        self.assertEqual(third["原推荐路径"], str(self.ref))
        self.assertEqual(third["复核参照页码"], 1)
        self.assertTrue(third["改选时间"])
        self.assertFalse(any(c.data_type == "f" for s in wb for r in s for c in r))

    def test_invalid_or_failed_switch_is_atomic(self):
        before = self.path.read_bytes()
        for choice, reason in ((1, "  "), (3, "不存在"), (-1, "倒序"), (True, "错误类型")):
            with self.assertRaises(ValueError):
                self.book.save(2, "标记异常", "陈", "", choice=choice, reason=reason)
        with patch("review_window.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.book.save(2, "标记异常", "陈", "", choice=1, reason="测试")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.book.selected(2), 0)
        self.book.save(2, "暂时跳过", "陈", "未改选")
        self.assertNotIn("改选记录", self.read().sheetnames)

    def test_validate_selected_file_instead_of_original_at_signoff(self):
        self.book.save(2, "标记异常", "陈", "", choice=2, reason="按目录")
        self.other.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "校验"):
            ReviewBook(self.path).save(2, "确认一致", "李", "")
        self.assertEqual(ReviewBook(self.path).rows[2]["复核结论"], "标记异常")

    def test_cannot_switch_to_unverified_file_or_commit_stale_workbook(self):
        before = self.path.read_bytes()
        self.other.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "校验"):
            self.book.save(2, "标记异常", "陈", "", choice=2, reason="改选")
        self.assertEqual(self.path.read_bytes(), before)
        ReviewBook(self.path).save(2, "暂时跳过", "赵", "已有意见")
        with self.assertRaisesRegex(ValueError, "更新"):
            self.book.save(2, "标记异常", "陈", "", choice=1, reason="改选")
        self.assertNotIn("改选记录", self.read().sheetnames)

    def test_damaged_mapping_does_not_silently_revert_a_decision(self):
        self.book.save(2, "标记异常", "陈", "", choice=2, reason="同名不同册")
        wb = self.read()
        wb["候选页"].delete_rows(4)
        wb.save(self.path)
        with self.assertRaisesRegex(ValueError, "候选"):
            ReviewBook(self.path)

    def test_saved_decision_requires_consistent_history_and_page_values(self):
        self.book.save(2, "标记异常", "陈", "金额异常", choice=1, reason="按页码")
        before = self.path.read_bytes()
        for sheet, cell, value in (
            ("对比结果", "V2", 1), ("候选页", "H3", 0), ("候选页", "G3", 12890),
            ("改选记录", "L2", "赵"), ("改选记录", "F2", 2),
            ("改选记录", None, None), ("对比结果", None, None),
        ):
            with self.subTest(sheet=sheet, cell=cell):
                wb = load_workbook(BytesIO(before))
                if cell:
                    wb[sheet][cell] = value
                elif sheet == "对比结果":
                    for field in wb[sheet]["U2:AA2"][0]:
                        field.value = None
                else:
                    del wb[sheet]
                wb.save(self.path)
                wb.close()
                with self.assertRaisesRegex(ValueError, "改选|候选"):
                    ReviewBook(self.path)

    def test_candidate_row_order_is_not_its_identity(self):
        self.book.save(2, "标记异常", "陈", "", choice=1, reason="核对附件")
        wb = self.read()
        sheet = wb["候选页"]
        for a, b in zip(sheet[3], sheet[4]):
            a.value, b.value = b.value, a.value
        wb.save(self.path)
        book = ReviewBook(self.path)
        self.assertEqual(book.options(2)[book.selected(2)]["参照页码"], 2)

    def test_reuse_warning_tracks_active_selection_by_path_and_page(self):
        path = self.path.with_name("多笔.xlsx")
        second = {**self.row, "凭证页码": 2,
                  "候选页": [{**item, "凭证页码": 2} for item in self.row["候选页"]]}
        write_report(path, [self.row, second], self.manifest, {"status": "success"})
        book = ReviewBook(path)
        self.assertFalse(book.other_references(3, 1))
        book.save(2, "标记异常", "陈", "", choice=1, reason="第二页")
        self.assertEqual(book.other_references(3, 1), [2])
        self.assertFalse(book.other_references(3, 0))
        self.assertFalse(book.other_references(3, 2))

    def test_cannot_substitute_voucher_as_candidate(self):
        wb = self.read()
        wb["候选页"]["D3"] = str(self.source)
        wb.save(self.path)
        with self.assertRaisesRegex(ValueError, "候选"):
            ReviewBook(self.path)

    def test_invalid_primary_score_cannot_break_navigation_after_open(self):
        wb = self.read()
        for value in (None, "无评分", .25):
            with self.subTest(value=value):
                wb["对比结果"]["J2"] = value
                wb.save(self.path)
                with self.assertRaisesRegex(ValueError, "候选"):
                    ReviewBook(self.path)

    @unittest.skipUnless(os.name == "nt" or os.environ.get("DISPLAY"), "需要图形显示")
    def test_interrupted_switch_cannot_sign_with_the_previous_draft(self):
        import tkinter as tk

        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        self.book.save(2, "暂时跳过", "赵", "原意见")
        window = ReviewWindow(root, self.book)
        root.update()
        before = self.path.read_bytes()
        with patch.object(window.reference, "load", side_effect=RuntimeError("模拟显示异常")):
            with self.assertRaises(RuntimeError):
                window.show_choice(1)
        with patch("review_window.messagebox.showerror") as error:
            self.assertFalse(window.save())
            self.assertIn("未完整加载", error.call_args.args[1])
        self.assertEqual(self.path.read_bytes(), before)

    @unittest.skipUnless(os.name == "nt" or os.environ.get("DISPLAY"), "需要图形显示")
    def test_preview_switch_save_reopen_and_guard_unsaved_changes(self):
        import tkinter as tk

        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        self.book.save(2, "暂时跳过", "赵", "原意见")
        window = ReviewWindow(root, self.book)
        root.update()
        self.assertEqual(window.choice.current(), 0)
        window.choice.current(1)
        window.choice.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual(window.reference.original, 2)
        self.assertIn("90.00", window.summary.cget("text"))
        self.assertIn("候选证据2", window.details.get("1.0", "end"))
        self.assertEqual(len(window.reference.canvas.find_withtag("amount-region")), 1)
        self.assertFalse(window.decision.get() or window.note.get() or window.reviewer.get())
        with patch("review_window.messagebox.askyesnocancel", return_value=None):
            self.assertFalse(window.can_leave())
        window.decision.set("标记异常")
        window.reviewer.insert(0, "陈")
        window.reason.insert(0, "核实页码")
        with patch("review_window.messagebox.askyesno", return_value=False):
            window.choice.current(2)
            window.choice.event_generate("<<ComboboxSelected>>")
            root.update()
        self.assertEqual(window.choice.current(), 1)
        self.assertEqual(window.reason.get(), "核实页码")
        window.reference.turn(-1)
        with patch("review_window.messagebox.showerror") as error:
            self.assertFalse(window.save())
            error.assert_called_once()
        window.reference.reset()
        self.assertTrue(window.save())
        window.close()
        reopened = ReviewWindow(root, ReviewBook(self.path))
        root.update()
        self.assertEqual(reopened.choice.current(), 1)
        self.assertEqual(reopened.reference.original, 2)
        self.assertEqual(reopened.reason.get(), "核实页码")
        self.assertEqual(reopened.decision.get(), "标记异常")
