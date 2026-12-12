"""Integration checks for the review workbook (no PDF or OCR dependencies)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook, load_workbook

import review_report
from review_report import DECISIONS, REGION_COLUMNS, REVIEW_COLUMNS, set_literal, write_report


class ReviewReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / '对比报告.xlsx'
        self.row = {
            '凭证文件': '财务/凭证.pdf', '凭证页码': 1, '核查状态': '金额差异',
            '凭证金额': '12890.00', '参照金额': '12800.00', '差额': '+90.00',
            '参照文件': '原凭证.pdf', '参照页码': 5, '相似度': 0.975,
            '核查说明': '请核实两侧金额', '凭证路径': '/账册/凭证.pdf',
            '参照路径': '/参照/原凭证.pdf',
        }
        self.stats = {
            'status': 'partial', 'voucher_files': 1, 'reference_files': 2,
            'successful_files': 2, 'failed_files': 1, 'total_groups': 1,
            'matched': 0, 'conflicts': 1, 'pending': 0, 'unmatched': 0,
        }

    def read(self):
        wb = load_workbook(self.path)
        self.addCleanup(wb.close)
        return wb

    def test_excel_types_and_manual_columns(self):
        manifest = [{'类型': '参照', '相对路径': '无法打开.pdf', '状态': '失败',
                     '页数': 0, '说明': '文件已损坏', '原件路径': '/参照/无法打开.pdf'}]
        write_report(self.path, [self.row], manifest, self.stats)
        wb = self.read()
        self.assertEqual(wb.sheetnames, ['对比结果', '文件清单', '统计汇总'])
        sheet = wb['对比结果']
        self.assertEqual(tuple(c.value for c in sheet[1]), REVIEW_COLUMNS + REGION_COLUMNS)
        self.assertEqual([cell.value for cell in sheet[2]][4:7], [12890, 12800, 90])
        self.assertEqual(sheet['J2'].value, 0.975)
        self.assertEqual(sheet['J2'].number_format, '0.00%')
        self.assertEqual([c.value for c in sheet[2][14:18]], [None] * 4)
        self.assertEqual(sheet.auto_filter.ref, 'A1:T2')
        self.assertEqual(sheet.freeze_panes, 'C2')
        validation, = sheet.data_validations.dataValidation
        self.assertIn('O2', validation)
        self.assertTrue(validation.allow_blank)
        self.assertEqual(validation.formula1, '"' + ','.join(DECISIONS) + '"')
        self.assertEqual(wb['文件清单']['E2'].value, '文件已损坏')
        summary = {a: b for a, b, _ in wb['统计汇总'].values}
        self.assertEqual(summary['处理状态'], '部分失败')
        self.assertEqual(summary['成功文件数'], 2)
        self.assertEqual(summary['失败文件数'], 1)
        self.assertEqual(summary['凭证组数'], 1)

    def test_candidate_sheet_preserves_ranking_and_original_recommendation(self):
        first = dict(self.row, 候选顺位=1)
        second = dict(self.row, 候选顺位=2, 参照路径='/另一册/原凭证.pdf', 参照页码=8,
                      相似度=.75, 参照金额='123456789012345.67', 差额='-0.01',
                      核查说明='=1+2', 参照金额区域='[[0,0,1,1]]')
        write_report(self.path, [dict(self.row, 候选页=[first, second]),
                                 dict(self.row, 凭证页码=2, 候选页=[])], [], self.stats)
        wb = self.read()
        sheet = wb['对比结果']
        self.assertEqual(tuple(c.value for c in sheet[1]),
                         REVIEW_COLUMNS + REGION_COLUMNS + review_report.SELECTION_COLUMNS)
        self.assertEqual(sheet['N2'].value, first['参照路径'])
        self.assertEqual(sheet['I2'].value, 5)
        self.assertTrue(sheet.column_dimensions['T'].hidden)
        self.assertFalse(sheet.column_dimensions['U'].hidden)
        self.assertEqual([cell.value for cell in sheet[2][20:]], [None] * 7)
        self.assertEqual(sheet.auto_filter.ref, 'A1:AA3')
        self.assertNotIn('改选记录', wb.sheetnames)
        candidates = wb['候选页']
        self.assertEqual(tuple(c.value for c in candidates[1]), review_report.CANDIDATE_COLUMNS)
        self.assertEqual(candidates.max_row, 3)
        self.assertEqual([c.value for c in candidates[2]][2:8],
                         [1, first['参照路径'], 5, .975, 12800, 90])
        self.assertEqual([c.value for c in candidates[3]][2:8],
                         [2, second['参照路径'], 8, .75, '123456789012345.67', -.01])
        self.assertEqual(candidates['J3'].data_type, 's')
        self.assertTrue(candidates.column_dimensions['K'].hidden)
        self.assertEqual(candidates['K3'].value, second['参照金额区域'])

    def test_selection_history_survives_reopen_and_rejects_a_damaged_header(self):
        write_report(self.path, [self.row], [], self.stats)
        book = self.read()
        record = {
            '凭证路径': self.row['凭证路径'], '凭证页码': 1,
            '原推荐路径': self.row['参照路径'], '原推荐页码': 5,
            '改选前路径': self.row['参照路径'], '改选前页码': 5,
            '复核参照路径': '/另一册/原凭证.pdf', '复核参照页码': 2,
            '复核参照金额': '123456789012345.67', '复核差额': '-0.01',
            '改选理由': '=1+2', '改选人': '#N/A', '改选时间': '2026-01-02 12:00:00',
            '复核结论': '标记异常', '复核意见': '=A2',
        }
        review_report.append_selection(book, record)
        book.save(self.path)
        reopened = self.read()
        history = reopened['改选记录']
        original = list(history.values)
        self.assertEqual(original[0], review_report.HISTORY_COLUMNS)
        self.assertEqual(original[1][8:12], ('123456789012345.67', -.01, '=1+2', '#N/A'))
        self.assertTrue(all(history[cell].data_type == 's' for cell in ('K2', 'L2', 'O2')))
        review_report.append_selection(reopened, dict(
            record, 改选前路径=record['复核参照路径'], 改选前页码=2,
            复核参照路径=record['原推荐路径'], 复核参照页码=5,
            复核参照金额='12800.00', 复核差额='+90.00', 改选理由='查证后恢复'))
        self.assertEqual(list(history.values)[:2], original)
        self.assertEqual(history['J3'].value, 90)
        self.assertEqual(history.auto_filter.ref, 'A1:O3')
        history['A1'] = '未知字段'
        with self.assertRaises(ValueError):
            review_report.append_selection(reopened, record)
        self.assertEqual(history.max_row, 3)

    def test_untrusted_text_remains_literal_after_reopen(self):
        formula = '=HYPERLINK("https://example.invalid/","点击")'
        row = {**self.row, '凭证文件': formula, '核查说明': 'OCR\x00空字符',
               '候选详情': '#N/A', '参照文件': '@abc.pdf', '凭证金额': '123456789012345.67',
               '参照金额': '', '差额': '', '相似度': ''}
        write_report(self.path, [row], [{'说明': formula}], self.stats)
        wb = self.read()
        sheet = wb['对比结果']
        self.assertEqual(sheet['A2'].value, formula)
        self.assertEqual(sheet['E2'].value, '123456789012345.67')
        self.assertIsNone(sheet['F2'].value)
        self.assertIsNone(sheet['J2'].value)
        self.assertIn('空字符', sheet['K2'].value)
        self.assertEqual(sheet['L2'].value, '#N/A')
        self.assertEqual(sheet['L2'].data_type, 's')
        self.assertEqual(wb['文件清单']['E2'].value, formula)
        for tab in wb:
            for all_cells in tab:
                for cell in all_cells:
                    self.assertNotEqual(cell.data_type, 'f')
                    self.assertIsNone(cell.hyperlink)
        set_literal(sheet['Q2'], '=1+1')
        self.assertEqual(sheet['Q2'].data_type, 's')

    def test_failure_without_rows_preserves_file_errors(self):
        write_report(self.path, [], [{'相对路径': 'a.pdf', '状态': '失败'}],
                     {'status': 'failed', 'failed_files': 1, 'errors': ['=ERROR']})
        wb = self.read()
        self.assertEqual(wb['对比结果'].max_row, 1)
        self.assertEqual(wb['文件清单']['C2'].value, '失败')
        self.assertEqual(wb['统计汇总']['B2'].value, '失败')
        self.assertIn('=ERROR', [c.value for c in wb['统计汇总']['C']])

    def test_failed_write_does_not_publish_partial_file(self):
        with patch.object(Workbook, 'save', side_effect=OSError('磁盘已满')):
            with self.assertRaises(OSError):
                write_report(self.path, [], [], self.stats)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_existing_notes_are_never_overwritten_even_in_a_race(self):
        save = Workbook.save

        def concurrent_save(book, temp):
            save(book, temp)
            self.path.write_bytes(b'other review')

        with patch.object(Workbook, 'save', concurrent_save):
            with self.assertRaises(FileExistsError):
                write_report(self.path, [self.row], [], self.stats)
        with self.assertRaises(FileExistsError):
            write_report(self.path, [], [], self.stats)
        self.assertEqual(self.path.read_bytes(), b'other review')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
