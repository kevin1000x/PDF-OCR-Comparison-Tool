"""凭证核查工作底稿。相似度仅供检索，机器核查与人工结论分栏记录。"""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

SHEET = '对比结果'
REVIEW_COLUMNS = (
    '凭证文件', '凭证页码', '附件页码', '核查状态', '凭证金额', '参照金额', '差额',
    '参照文件', '参照页码', '相似度', '核查说明', '候选详情', '凭证路径', '参照路径',
    '复核结论', '复核人', '复核意见', '复核时间',
)
REGION_COLUMNS = ('凭证金额区域', '参照金额区域')
SELECTION_COLUMNS = ('复核参照路径', '复核参照页码', '复核参照金额', '复核差额',
                     '改选理由', '改选人', '改选时间')
CANDIDATE_COLUMNS = ('凭证路径', '凭证页码', '候选顺位', '参照路径', '参照页码', '相似度',
                     '参照金额', '差额', '核查状态', '核查说明', '参照金额区域')
HISTORY_COLUMNS = ('凭证路径', '凭证页码', '原推荐路径', '原推荐页码',
                   '改选前路径', '改选前页码') + SELECTION_COLUMNS + ('复核结论', '复核意见')
_SELECTION_WIDTHS = (48, 16, 20, 20, 42, 16, 24)
FILE_COLUMNS = ('类型', '相对路径', '状态', '页数', '说明', '原件路径', '原件SHA256')
ATTACHMENT_COLUMNS = ('凭证文件', '凭证页码', '声明张数', '归组页数', '附件页码',
                      '附件提示', '核查状态', '凭证路径')
DECISIONS = ('确认一致', '标记异常', '暂时跳过')
_STATUS = {
    'success': '处理成功', 'partial': '部分失败', 'failed': '失败',
    'no_files': '未找到文件', 'cancelled': '已取消',
}
_INVALID_XML = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')
_HEADER = Font(name='微软雅黑', bold=True, color='FFFFFF')
_TEXT = Font(name='微软雅黑', size=10, color='19374A')
_WRAP = Alignment(vertical='center', wrap_text=True)
_NUMBER = Alignment(vertical='center', horizontal='right')


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_literal(cell, value):
    """强制字符串按字面值存储，避免 OCR 内容、路径或复核意见被解释为公式。"""
    if isinstance(value, str):
        if len(value) > 32767:
            raise ValueError(f'{cell.coordinate} 文本超过 Excel 单元格上限 32767 字符')
        cell.value = _INVALID_XML.sub('�', value)
        cell.data_type = 's'
    else:
        cell.value = value


def _fill(rgb):
    return PatternFill('solid', fgColor=rgb)


def _table(ws, columns, widths, rows, freeze='B2'):
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_title_rows = '1:1'
    ws.row_dimensions[1].height = 30
    for col, (title, width) in enumerate(zip(columns, widths), 1):
        ws.column_dimensions[get_column_letter(col)].width = width
        head = ws.cell(1, col, title)
        head.fill = _fill('006B61' if title in REVIEW_COLUMNS[-4:] + SELECTION_COLUMNS else '173A52')
        head.font, head.alignment = _HEADER, _WRAP
    _write_rows(ws, columns, rows, 2)


def _write_rows(ws, columns, rows, start):
    for i, row in enumerate(rows, start):
        ws.row_dimensions[i].height = 46
        shade = _fill('EFF5F8' if i % 2 else 'FFFFFF')
        for j, key in enumerate(columns, 1):
            cell = ws.cell(i, j)
            value = row.get(key)
            if key in ('凭证金额', '参照金额', '差额', '复核参照金额', '复核差额'):
                # Excel 仅保留 15 位有效数字，更长的金额保留原始字符串。
                if isinstance(value, str) and re.fullmatch(r'[+-]?[0-9]{1,13}\.[0-9]{2}', value):
                    value = float(value)
                cell.number_format = ('+#,##0.00;-#,##0.00;0.00' if key.endswith('差额')
                                      else '#,##0.00')
            elif key == '相似度':
                cell.number_format = '0.00%'
            set_literal(cell, value)
            cell.font, cell.fill = _TEXT, shade
            cell.alignment = _NUMBER if isinstance(value, (float, int)) else _WRAP
    ws.auto_filter.ref = ws.dimensions


def append_selection(book: Workbook, record: dict) -> None:
    """在待保存的工作簿中追加一次改选，保留原推荐和历次人工选择。"""
    if '改选记录' not in book:
        history = book.create_sheet('改选记录')
        widths = (48, 14, 48, 16, 48, 16) + _SELECTION_WIDTHS + (17, 42)
        _table(history, HISTORY_COLUMNS, widths, [record], 'C2')
        return
    history = book['改选记录']
    if tuple(cell.value for cell in history[1]) != HISTORY_COLUMNS:
        raise ValueError('改选记录表头已变更，无法追加改选记录。')
    _write_rows(history, HISTORY_COLUMNS, [record], history.max_row + 1)


def _colors(ws, column, labels):
    if ws.max_row < 2:
        return
    for label, rgb in labels.items():
        formula = f'"{label}"' if isinstance(label, str) else str(label)
        rule = CellIsRule(operator='equal', formula=[formula], fill=_fill(rgb))
        ws.conditional_formatting.add(f'{column}2:{column}{ws.max_row}', rule)


def _summary(stats, attachment_groups):
    state = _STATUS.get(stats.get('status'), '状态未知')
    metrics = [
        ('处理状态', state, '处理状态仅说明文件处理情况。请先到文件清单检查失败或遗漏的文件。'),
        ('凭证文件数', stats.get('voucher_files', 0), '输入的凭证文件'),
        ('参照文件数', stats.get('reference_files', 0), '输入的参照资料'),
        ('成功文件数', stats.get('successful_files', 0), '包含凭证和参照文件'),
        ('失败文件数', stats.get('failed_files', 0), '查看文件清单中的失败原因，排除问题后重新处理。'),
        ('凭证页数', stats.get('voucher_pages', 0), '成功处理的凭证页'),
        ('参照页数', stats.get('reference_pages', 0), '成功处理的参照页'),
        ('凭证组数', stats.get('total_groups', 0), '对比结果中每行代表一个凭证组。'),
        ('金额一致', stats.get('matched', 0), '仅表示可比较的金额一致，仍需确认原件和交易。'),
        ('金额差异或字段冲突', stats.get('conflicts', 0), '优先查看有差异的凭证。差额为凭证金额减参照金额。'),
        ('待复核', stats.get('pending', 0), '对照双方原件核实有歧义的内容。'),
        ('未找到', stats.get('unmatched', 0), '未检索到候选页，请检查参照资料范围。'),
        ('需核实附件的凭证组数', attachment_groups, '与核查状态重叠。附件张数和扫描页数不能直接换算。'),
        ('RapidOCR 调用次数', stats.get('rapid_calls', 0), '引擎调用次数与处理文件数分开统计。'),
        ('DeepSeek 调用次数', stats.get('deepseek_calls', 0), '相似度仅供定位候选页，不能证明单据一致。'),
        ('人工复核', '操作提示', '在对比结果中按核查状态筛选，核实双方页码。填写复核结论、复核人、意见和时间。统计值为导出时的机器结果。'),
    ]
    metrics.extend(('异常', n, error) for n, error in enumerate(stats.get('errors', []), 1))
    return [dict(zip(('指标', '数值', '说明'), item)) for item in metrics]


def write_report(path: Path, rows: list[dict], files: list[dict], stats: dict) -> None:
    """发布完整工作簿。已有同名文件时抛出 FileExistsError，保留原复核记录。"""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'已存在核查报告，请选择新文件名：{path}')
    wb = Workbook()
    review = wb.active
    review.title = SHEET
    candidates = []
    for row in rows:
        pages = row.get('候选页') or ()
        if len(pages) > 1:
            candidates.extend(pages)
    columns = REVIEW_COLUMNS + REGION_COLUMNS
    widths = (28, 14, 16, 16, 20, 20, 20, 28, 14, 14, 55, 46, 45, 45, 17, 17, 42, 24, 24, 24)
    if candidates:
        columns += SELECTION_COLUMNS
        widths += _SELECTION_WIDTHS
    _table(review, columns, widths, rows, 'C2')
    # 可选的 OCR 坐标仅供桌面端绘制，随整行排序，不参与人工填写。
    for column in ('S', 'T'):
        review.column_dimensions[column].hidden = True
    if rows:
        choices = DataValidation(type='list', formula1='"' + ','.join(DECISIONS) + '"',
                                 allow_blank=True, showErrorMessage=True)
        choices.error = '请从下拉列表中选择复核结论。'
        review.add_data_validation(choices)
        choices.add(f'O2:O{review.max_row}')
    danger, caution, good = 'FFDCD5', 'FFF1CA', 'D8F2E6'
    _colors(review, 'D', {'金额差异': danger, '字段冲突': danger, '未找到': caution,
                          '待复核': caution, '金额一致': good})
    _colors(review, 'O', dict(zip(DECISIONS, (good, danger, caution))))

    if candidates:
        choices_sheet = wb.create_sheet('候选页')
        _table(choices_sheet, CANDIDATE_COLUMNS, (48, 14, 14, 48, 14, 14, 20, 20, 16, 55, 24),
               candidates, 'C2')
        choices_sheet.column_dimensions['K'].hidden = True
        _colors(choices_sheet, 'I', {'金额差异': danger, '字段冲突': danger, '待复核': caution})
    manifest = wb.create_sheet('文件清单')
    _table(manifest, FILE_COLUMNS, (14, 38, 16, 12, 60, 54, 70), files, 'C2')
    _colors(manifest, 'C', {'成功': good, '失败': danger, '跳过': caution})
    attachments = [row for row in rows if row.get('附件提示')]
    if attachments:
        checklist = wb.create_sheet('附件清单')
        _table(checklist, ATTACHMENT_COLUMNS, (30, 14, 14, 14, 18, 55, 16, 52),
               attachments, 'C2')
        _colors(checklist, 'D', {0: caution})
        _colors(checklist, 'G', {'金额差异': danger, '字段冲突': danger})
    summary = wb.create_sheet('统计汇总')
    _table(summary, ('指标', '数值', '说明'), (27, 19, 76), _summary(stats, len(attachments)))
    _colors(summary, 'B', {'处理成功': good, '失败': danger, '部分失败': caution})

    # 临时文件与目标同目录。发布时使用不覆盖现有文件的原子操作以避免并发写入。
    with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        wb.save(temporary)
        if os.name == 'nt':
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        wb.close()
        temporary.unlink(missing_ok=True)
