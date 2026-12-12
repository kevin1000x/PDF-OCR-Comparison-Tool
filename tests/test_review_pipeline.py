import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import pymupdf as fitz
from openpyxl import load_workbook
import run_ocr


def pdf(path, n=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        for i in range(n):
            doc.new_page(width=270, height=200)
        doc.save(str(path))


def ocr(amount=12800, confidence=.99):
    text = ("记账凭证\n核算单位：星海科技有限公司\n2026年04月12日\n凭证号：记字第0038号\n"
            "摘要：支付三月份办公用品采购款\n会计科目：管理费用—办公费\n"
            f"借方金额：{amount}.00\n贷方金额：{amount}.00\n制单：张三\n复核：李四")
    return SimpleNamespace(get_full_text=lambda: text, avg_confidence=confidence)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.v, self.r, self.out = [Path(tmp.name)/p for p in ("凭证", "参照", "核查")]
        self.v.mkdir()
        self.r.mkdir()
        patcher = patch("run_ocr._make_engine")
        self.engine = patcher.start().return_value
        self.addCleanup(patcher.stop)
        self.engine.get_stats.return_value = {}
        self.recognize = self.engine.recognize_pdf_page
        self.recognize.return_value = ocr()
        self.events = []

    def process(self, **kwargs):
        return run_ocr.run_ocr_pipeline_with_callback(
            self.v, self.r, self.out, lambda t, **k: self.events.append((t, k)), **kwargs)

    def inputs(self):
        pdf(self.r/"原件.pdf")
        pdf(self.v/"样本.PDF")

    def test_works_with_scans_and_no_overwrite_on_second_run(self):
        self.inputs()
        self.recognize.side_effect = [ocr(), ocr(12890)]
        stats = self.process()
        self.assertEqual(stats["status"], "success")
        self.assertEqual((stats["successful_files"], stats["failed_files"]), (2, 0))
        self.assertEqual((stats["conflicts"], stats["matched"]), (1, 0))
        path = Path(stats["report_path"])
        original = path.read_bytes()
        wb = load_workbook(path)
        sheet = wb["对比结果"]
        self.assertEqual(sheet["D2"].value, "金额差异")
        self.assertEqual(sheet["G2"].value, 90)
        self.assertEqual(sheet["M2"].value, str(self.v/"样本.PDF"))
        with fitz.open(str(self.out/"凭证_可搜索"/"样本.PDF")) as doc:
            self.assertTrue(doc[0].search_for("12890"))
        self.recognize.side_effect = None
        self.assertNotEqual(self.process()["report_path"], str(path))
        self.assertEqual(path.read_bytes(), original)

    def test_undated_same_number_vouchers_are_pending_in_report_and_summary(self):
        self.inputs()
        text = ocr().get_full_text().replace("2026年04月12日\n", "")
        self.recognize.return_value = SimpleNamespace(get_full_text=lambda: text, avg_confidence=.99)
        stats = self.process()
        self.assertEqual((stats["pending"], stats["matched"]), (1, 0))
        wb = load_workbook(stats["report_path"])
        self.addCleanup(wb.close)
        sheet = wb["对比结果"]
        self.assertEqual((sheet["D2"].value, sheet["G2"].value), ("待复核", 0))
        self.assertIn("双方均未识别到凭证日期", sheet["K2"].value)
        summary = {name: value for name, value, _ in wb["统计汇总"].values}
        self.assertEqual((summary["待复核"], summary["金额一致"]), (1, 0))

    def test_uppercase_conflict_reaches_excel_and_is_checked_per_candidate(self):
        pdf(self.r/"原件.pdf", 2)
        pdf(self.v/"样本.PDF")

        def scan(upper):
            text = ("记账凭证\n核算单位：甲公司\n凭证日期：2026-05-01\n凭证号：0001\n"
                    f"价税合计（大写）{upper}\n（小写）￥100.00")
            return SimpleNamespace(get_full_text=lambda: text, avg_confidence=.99)

        # The most similar reference repeats the source error. The alternative does not.
        self.recognize.side_effect = [scan("壹仟元整"), scan("壹佰元整"), scan("壹仟元整")]
        stats = self.process()
        self.assertEqual((stats["conflicts"], stats["matched"]), (1, 0))
        wb = load_workbook(stats["report_path"])
        self.addCleanup(wb.close)
        sheet = wb["对比结果"]
        self.assertEqual((sheet["D2"].value, sheet["G2"].value), ("字段冲突", 0))
        self.assertIn("待核页价税合计大小写金额不一致", sheet["K2"].value)
        self.assertIn("参照页价税合计大小写金额不一致", sheet["K2"].value)
        choices = iter(wb["候选页"].values)
        headers = next(choices)
        first, other = [dict(zip(headers, row)) for row in choices]
        self.assertEqual(first["参照页码"], 1)
        self.assertEqual((other["参照页码"], other["核查状态"]), (2, "字段冲突"))
        self.assertIn("待核页价税合计大小写金额不一致", other["核查说明"])
        self.assertNotIn("参照页价税合计大小写金额不一致", other["核查说明"])
        summary = {k: v for k, v, _ in wb["统计汇总"].values}
        self.assertEqual((summary["金额差异或字段冲突"], summary["金额一致"]), (1, 0))

    def test_attachment_checklist_keeps_counts_pages_and_original_after_review(self):
        from review_window import ReviewBook

        pdf(self.r/"原件.pdf", 2)
        pdf(self.v/"一册.pdf", 4)
        original = ocr().get_full_text()
        second = original.replace("0038", "0039")

        def scan(text):
            return SimpleNamespace(get_full_text=lambda: text, avg_confidence=.99)

        self.recognize.side_effect = [
            scan(original), scan(second),
            scan(original + "\n附单据数：1张"),
            scan(second.replace("12800", "12890") + "\n附件张数：１"),
            scan("采购合同\n附单据数：9张"), scan("报销审批单"),
        ]
        stats = self.process()
        self.assertEqual((stats["pending"], stats["conflicts"], stats["matched"]), (1, 1, 0))
        path = stats["report_path"]
        book = ReviewBook(path)
        self.assertEqual(book.rows[2]["核查状态"], "待复核")
        self.assertIn("未归组到附件页", book.rows[2]["核查说明"])
        self.assertEqual((book.rows[3]["核查状态"], book.rows[3]["差额"]), ("金额差异", 90))
        book.save(2, "暂时跳过", "复核员", "查找附件")
        wb = load_workbook(path)
        self.addCleanup(wb.close)
        rows = iter(wb["附件清单"].values)
        columns = next(rows)
        missing, scanned = [dict(zip(columns, values)) for values in rows]
        self.assertEqual((missing["凭证页码"], missing["声明张数"], missing["归组页数"]), (1, 1, 0))
        self.assertEqual((scanned["凭证页码"], scanned["声明张数"], scanned["归组页数"]), (2, 1, 2))
        self.assertEqual(scanned["附件页码"], "P3-P4")
        self.assertEqual(scanned["核查状态"], "金额差异")
        self.assertEqual(scanned["凭证路径"], str(self.v/"一册.pdf"))
        self.assertIn("未归组到附件页", missing["附件提示"])
        summary = {name: value for name, value, _ in wb["统计汇总"].values}
        self.assertEqual(summary["需核实附件的凭证组数"], 2)

    def test_empty_and_overlapping_folders(self):
        self.assertEqual(self.process()["status"], "no_files")
        pdf(self.v/"a.pdf")
        self.assertEqual(self.process()["status"], "no_files")
        self.r = self.v
        self.assertEqual(self.process()["status"], "failed")
        self.recognize.assert_not_called()

    def test_failed_page_excludes_entire_file_and_retry_reuses_only_successes(self):
        self.inputs()
        pdf(self.v/"子目录"/"样本.PDF", 2)
        cache = {}
        def fail_second_page(image, n):
            if n == 2:
                raise RuntimeError("模拟失败")
            return ocr()
        self.recognize.side_effect = fail_second_page
        stats = self.process(retry_cache=cache)
        self.assertEqual(stats["status"], "partial")
        self.assertEqual((stats["failed_files"], stats["voucher_pages"]), (1, 1))
        self.assertEqual(stats["total_groups"], 1)
        manifest = list(load_workbook(stats["report_path"])["文件清单"].values)
        self.assertEqual(len(manifest), 4)
        self.assertTrue(any(r[2] == "失败" and "模拟失败" in r[4] for r in manifest))
        self.recognize.reset_mock()
        self.recognize.side_effect = None
        retry = self.process(retry_cache=cache)
        self.assertEqual(self.recognize.call_count, 2)
        self.assertEqual(retry["successful_files"], 3)
        self.assertEqual(len(list(Path(retry["output_folder"]).rglob("*.PDF"))), 2)
        self.assertEqual(retry["matched"], 0)

    def test_failed_reference_never_records_automatic_agreement(self):
        self.inputs()
        (self.r/"bad.pdf").write_bytes(b"not a pdf")
        result = self.process()
        self.assertEqual(result["status"], "partial")
        self.assertEqual((result["pending"], result["matched"]), (1, 0))

    def test_export_failure_does_not_count_as_success(self):
        self.inputs()
        with patch("run_ocr.create_searchable_pdf", return_value=False):
            result = self.process()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failed_files"], 2)
        self.assertEqual(result["total_groups"], 0)
        self.assertTrue(Path(result["report_path"]).is_file())

    def test_low_confidence(self):
        self.inputs()
        self.recognize.return_value = ocr(confidence=.5)
        self.assertEqual(self.process()["pending"], 1)

    def test_cancel_during_page_never_swallowed(self):
        self.inputs()
        self.recognize.side_effect = InterruptedError("stop")
        with self.assertRaises(InterruptedError):
            self.process()
        self.assertFalse(list(self.out.rglob("*.xlsx")))

    def test_report_failure(self):
        self.inputs()
        with patch("run_ocr.write_report", side_effect=PermissionError("locked")):
            result = self.process()
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["report_path"])
        self.assertIn("locked", " ".join(result["errors"]))

    def test_source_changes_and_numeric_confidence(self):
        import json
        self.inputs()
        page = ocr()
        page.results = [SimpleNamespace(text="借方金额：12800.00", confidence=.4,
                                        bbox=[[10,10],[50,10],[50,20],[10,20]])]
        self.recognize.return_value = page
        result = self.process()
        self.assertEqual(result["pending"], 1)
        sheet = load_workbook(result['report_path'])['对比结果']
        self.assertTrue(sheet.column_dimensions['S'].hidden)
        self.assertEqual(len(json.loads(sheet["S2"].value)), 1)
        with patch("searchable_pdf.file_sha256", return_value="changed"):
            result = self.process()
        self.assertEqual(result["failed_files"], 2)
        self.assertFalse(list(Path(result["output_folder"]).rglob("*.pdf")))

    def test_retry_cache_checks_file_content_and_ocr_options(self):
        self.inputs()
        cache = {}
        self.assertEqual(self.process(retry_cache=cache)["matched"], 1)
        self.assertEqual(self.recognize.call_count, 2)
        self.recognize.reset_mock()
        self.process(retry_cache=cache)
        self.recognize.assert_not_called()
        pdf(self.r/"原件.pdf", 2)
        self.process(retry_cache=cache)
        self.assertEqual(self.recognize.call_count, 2)
        self.recognize.reset_mock()
        self.process(retry_cache=cache, dpi=200)
        self.assertEqual(self.recognize.call_count, 3)

    def test_blank_result_fails_the_file(self):
        self.inputs()
        self.recognize.return_value = SimpleNamespace(get_full_text=lambda: "  ")
        result = self.process()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["successful_files"], 0)
        self.assertIn("第 1 页", result["errors"][0])

    def test_cli_shares_statuses_and_nonzero_failure_codes(self):
        import io
        from contextlib import redirect_stdout
        args = list(map(str, (self.v, self.r, self.out)))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_ocr.main(args), 1)
            self.inputs()
            self.assertEqual(run_ocr.main(args), 0)
            (self.r/"损坏.pdf").write_bytes(b"bad")
            self.assertEqual(run_ocr.main(args), 2)
