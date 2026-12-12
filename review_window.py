"""在本地并排查看原始凭证和参照资料，将人工意见保存到对比报告。"""

import json
import os
import tempfile
import tkinter as tk
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tkinter import messagebox, ttk

import pymupdf as fitz
from openpyxl import load_workbook
from PIL import Image, ImageTk

from review_candidates import load_choices, selected_choice
from review_report import DECISIONS, REVIEW_COLUMNS, SHEET, append_selection, file_sha256, set_literal


def _amount_regions(value):
    """Normalized OCR rectangles are optional hints, never a reason to hide a PDF."""
    if not isinstance(value, str) or not value:
        return []
    try:
        regions = json.loads(value)
    except (ValueError, RecursionError):
        return []
    if not isinstance(regions, list):
        return []
    return [
        box for box in regions
        if isinstance(box, list) and len(box) == 4
        and all(type(v) in (int, float) for v in box)
        and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
    ]


def _manifest(book):
    """Earlier reports lack checksums. Never silently ignore a partial manifest."""
    if "文件清单" not in book:
        return {}
    records = book["文件清单"].values
    headings = next(records, ())
    if "原件SHA256" not in headings:
        return {}
    hashes = {}
    for values in records:
        item = dict(zip(headings, values))
        if item.get("原件SHA256"):
            path = Path(item["原件路径"])
            digest = str(item["原件SHA256"]).lower()
            if path in hashes and hashes[path] != digest:
                raise ValueError("文件清单对同一原件记录了不同的校验值。")
            hashes[path] = digest
    return hashes


class ReviewBook:
    """Keep the exact file version the reviewer saw. Never merge edits by row number."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        if self.path.suffix.lower() != ".xlsx":
            raise ValueError("请打开对比报告（.xlsx）。")
        self.snapshot = self.path.read_bytes()
        book = load_workbook(BytesIO(self.snapshot))
        try:
            if SHEET not in book:
                raise ValueError(f"报告缺少“{SHEET}”工作表。")
            sheet = book[SHEET]
            self.columns = {cell.value: cell.column for cell in sheet[1]}
            if not set(REVIEW_COLUMNS).issubset(self.columns):
                raise ValueError("报告缺少复核字段，请打开新版对比报告。")
            self.rows = {
                n: {name: cells[col - 1].value for name, col in self.columns.items()}
                for n, cells in enumerate(sheet.iter_rows(min_row=2), start=2)
                if cells[self.columns["凭证文件"] - 1].value
            }
            self.hashes = _manifest(book)
            self.candidates = load_choices(book, self.columns, self.rows)
            self.verified = {}
        finally:
            book.close()
        if not self.rows:
            raise ValueError("报告没有可复核的凭证，请先查看文件处理结果。")

    def queue(self):
        def order(n):
            row = self.rows[n]
            finished = row["复核结论"] in ("确认一致", "标记异常")
            priorities = {"金额差异": 0, "字段冲突": 0, "金额一致": 2}
            return finished, priorities.get(row["核查状态"], 1), n

        return sorted(self.rows, key=order)

    def _check_version(self):
        if self.path.read_bytes() != self.snapshot:
            raise ValueError("报告已被其他窗口或程序更新，请保留意见并重新打开报告。")

    def verify(self, path, refresh=False):
        pdf = _local_pdf(path)
        if not self.hashes:
            return pdf
        if pdf not in self.hashes:
            raise ValueError("清单中缺少原件校验值，请重新核查。")
        stat = pdf.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if refresh or self.verified.get(pdf) != key:
            if file_sha256(pdf) != self.hashes[pdf]:
                self.verified.pop(pdf, None)
                raise ValueError("原件已更改，SHA-256 校验失败。请重新核查。")
            self.verified[pdf] = key
        return pdf

    def _publish(self, tmp):
        # Serialize the final version check and atomic replace across app instances.
        lock = self.path.with_name(f".{self.path.name}.review.lock")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            raise ValueError(f"报告正在保存，请稍后重试。锁文件：{lock.name}") from None
        try:
            self._check_version()
            os.replace(tmp, self.path)
        finally:
            lock.unlink(missing_ok=True)

    def options(self, row):
        return self.candidates.get(row, [self.rows[row]])

    def selected(self, row):
        return selected_choice(self.rows[row], self.options(row))

    def other_references(self, row, choice):
        target = self.options(row)[choice]
        if not target["参照路径"]:
            return []
        others = []
        for n in self.rows:
            if n != row:
                item = self.options(n)[self.selected(n)]
                if (item["参照路径"], item["参照页码"]) == (target["参照路径"], target["参照页码"]):
                    others.append(n)
        return others

    def save(self, row, decision, reviewer, note, choice=None, reason=""):
        if row not in self.rows or decision not in DECISIONS or not reviewer.strip():
            raise ValueError("请选择复核结论并填写复核人。")
        self._check_version()
        options = self.options(row)
        previous = self.selected(row)
        if choice is None:
            choice = previous
        if type(choice) is not int or not 0 <= choice < len(options):
            raise ValueError("请选择该笔凭证列出的候选页。")
        changed = choice != previous
        if changed and not reason.strip():
            raise ValueError("改选参照页时请填写理由。")
        source, target = self.rows[row], options[choice]
        values = {
            "复核结论": decision,
            "复核人": reviewer.strip(),
            "复核意见": note,
            "复核时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if len(options) > 1:
            values.update(复核参照路径=target["参照路径"], 复核参照页码=target["参照页码"],
                          复核参照金额=target["参照金额"], 复核差额=target["差额"])
        if changed:
            values.update(改选理由=reason.strip(), 改选人=values["复核人"], 改选时间=values["复核时间"])
        # Stage a fresh copy so a failed write cannot leak into a later save.
        book = load_workbook(BytesIO(self.snapshot))
        tmp = None
        try:
            if changed:
                append_selection(book, {
                    "凭证路径": source["凭证路径"], "凭证页码": source["凭证页码"],
                    "原推荐路径": source["参照路径"], "原推荐页码": source["参照页码"],
                    "改选前路径": options[previous]["参照路径"], "改选前页码": options[previous]["参照页码"],
                    **values,
                })
            for name, value in values.items():
                set_literal(book[SHEET].cell(row, self.columns[name]), value)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                book.save(stream)
            updated = tmp.read_bytes()
            if changed or decision == "确认一致":
                for record, side in ((source, "凭证"), (target, "参照")):
                    pdf = self.verify(record[side + "路径"], refresh=True)
                    render_page(pdf, record[side + "页码"], 128)
            self._publish(tmp)
            self.snapshot = updated
            self.rows[row].update(values)
        finally:
            book.close()
            if tmp:
                tmp.unlink(missing_ok=True)


def _local_pdf(path):
    if not path:
        raise ValueError("缺少对应原件，无法确认一致。")
    pdf = Path(path)
    if (not pdf.is_absolute() or str(path).startswith(("//", "\\\\"))
            or pdf.suffix.lower() != ".pdf"):
        raise ValueError("仅支持本地 PDF 原件")
    if not pdf.is_file():
        raise FileNotFoundError("原件已移动或不存在")
    return pdf


def render_page(path, number, width):
    """Render one 1-based page and limit bitmap size even for odd page shapes."""
    pdf = _local_pdf(path)
    with fitz.open(str(pdf)) as doc:
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError("原件格式无效或需要密码")
        if type(number) is not int or not 1 <= number <= doc.page_count:
            raise ValueError("页码超出原件范围")
        page = doc[number - 1]
        scale = min(width / page.rect.width, 3200 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples), doc.page_count


INK = "#18354a"
MUTED = "#495f71"
TEAL = "#00695e"
RUST = "#a0371c"
BG = "#f1f5f8"


class EvidencePane(tk.Frame):
    """A read-only PDF pane. Browsing nearby pages never changes the matched pair."""

    def __init__(self, parent, name):
        super().__init__(parent, bg="white", padx=10, pady=8)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.name = name
        self.label = tk.Label(self, width=1, bg="white", fg=INK, anchor="w")
        self.label.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.canvas = c = tk.Canvas(self, bg="#dee7ed", width=1, height=1, highlightthickness=0)
        c.grid(row=1, column=0, sticky="nsew")
        vbar = ttk.Scrollbar(self, orient="vertical", command=c.yview)
        hbar = ttk.Scrollbar(self, orient="horizontal", command=c.xview)
        vbar.grid(row=1, column=1, sticky="ns")
        hbar.grid(row=2, column=0, sticky="ew")
        c.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        c.bind("<Button-1>", lambda e: c.scan_mark(e.x, e.y))
        c.bind("<B1-Motion>", lambda e: c.scan_dragto(e.x, e.y, gain=1))
        c.bind("<MouseWheel>", lambda e: c.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        c.bind("<Button-4>", lambda e: c.yview_scroll(-1, "units"))
        c.bind("<Button-5>", lambda e: c.yview_scroll(1, "units"))
        bar = tk.Frame(self, bg="white")
        bar.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        self.previous = ttk.Button(bar, text="上页", width=5, command=lambda: self.turn(-1))
        self.previous.pack(side="left")
        self.counter = tk.Label(bar, fg=INK, bg="white")
        self.counter.pack(side="left", padx=4)
        self.next = ttk.Button(bar, text="下页", width=5, command=lambda: self.turn(1))
        self.next.pack(side="left")
        ttk.Button(bar, text="定位原页", command=self.reset).pack(side="right")
        for title, multiplier in (("放大", 1.25), ("缩小", .8)):
            ttk.Button(bar, text=title, width=5,
                       command=lambda m=multiplier: self.zoom_by(m)).pack(side="right", padx=3)
        self.pending = None
        c.bind("<Configure>", self.resize)

    def resize(self, event):
        if self.pending:
            self.after_cancel(self.pending)
        self.pending = self.after(140, self.draw)

    def load(self, path, filename, number, regions=None):
        self.path = path
        self.original = number
        self.regions = _amount_regions(regions)
        self.title = f"{self.name}    {filename}    P{number}" if path else self.name
        self.reset()

    def reset(self):
        self.zoom = 1
        self.number = self.original
        self.draw()

    def turn(self, delta):
        self.number += delta
        self.draw()

    def zoom_by(self, multiplier):
        self.zoom = min(4, max(.5, self.zoom * multiplier))
        self.draw()

    def draw(self):
        if self.pending:
            self.after_cancel(self.pending)
            self.pending = None
        c = self.canvas
        width = c.winfo_width()
        if width < 10 or not hasattr(self, "path"):
            return
        c.delete("all")
        self.photo = None
        browsing = f"    正在浏览 P{self.number}，未更改定位页" if self.number != self.original else ""
        self.label.configure(text=self.title + browsing)
        count = 0
        try:
            path = self.master.report.verify(self.path)
            image, count = render_page(path, self.number, (width - 8) * self.zoom)
            self.photo = ImageTk.PhotoImage(image, master=c)
            left, top = max(0, (width - image.width) // 2), 3
            c.create_image(left, top, anchor="nw", image=self.photo)
            if self.regions and self.number == self.original:
                self.label.configure(text=f"{self.title}    橙框为 OCR 金额区域")
                for x0, y0, x1, y1 in self.regions:
                    c.create_rectangle(
                        left + x0 * image.width - 3, top + y0 * image.height - 3,
                        left + x1 * image.width + 3, top + y1 * image.height + 3,
                        outline="#cf5100", width=2, tags="amount-region",
                    )
            self.counter.configure(text=f"{self.number} / {count}")
        except Exception as error:
            c.create_text(width // 2, 48, text=str(error), width=width - 16, fill=RUST)
            self.counter.configure(text="—")
        c.configure(scrollregion=c.bbox("all"))
        c.xview_moveto(0)
        c.yview_moveto(0)
        self.previous.configure(state="normal" if count and self.number > 1 else "disabled")
        self.next.configure(state="normal" if count and self.number < count else "disabled")


def _money(value):
    if value is None or value == "":
        return "—"
    return f"{value:,.2f}" if isinstance(value, (float, int)) else str(value)


class ReviewWindow(tk.Toplevel):
    def __init__(self, parent, report):
        super().__init__(parent)
        self.report = report
        self.keys = report.queue()
        self.index = 0
        warning = "" if report.hashes else "  ·  报告无校验值，原件未验证"
        self.title(f"凭证复核  ·  {report.path.name}{warning}")
        self.geometry("1160x780")
        self.minsize(880, 580)
        self.configure(bg=BG, padx=16, pady=12)
        self.columnconfigure((0, 1), weight=1, uniform="sides")
        self.rowconfigure(4, weight=1)

        nav = tk.Frame(self, bg=BG)
        nav.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(nav, text="凭证复核", font=("", 14, "bold"), fg=INK, bg=BG).pack(side="left")
        self.queue = ttk.Combobox(nav, state="readonly")
        self.queue.pack(side="left", expand=True, fill="x", padx=14)
        self.queue.bind("<<ComboboxSelected>>", lambda _: self.go(self.queue.current()))
        self.back = ttk.Button(nav, text="上一笔", command=lambda: self.go(self.index - 1))
        self.back.pack(side="left")
        self.forward = ttk.Button(nav, text="下一笔", command=lambda: self.go(self.index + 1))
        self.forward.pack(side="left", padx=(6, 0))

        self.summary = tk.Label(self, anchor="w", font=("", 12, "bold"), bg=BG, width=1)
        self.summary.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        self.chooser = tk.Frame(self, bg=BG)
        self.chooser.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 6))
        tk.Label(self.chooser, text="复核参照", fg=INK, bg=BG).pack(side="left")
        self.choice = ttk.Combobox(self.chooser, state="readonly", width=40)
        self.choice.pack(side="left", expand=True, fill="x", padx=(6, 16))
        self.choice.bind("<<ComboboxSelected>>", self.change_choice)
        tk.Label(self.chooser, text="改选理由", fg=INK, bg=BG).pack(side="left")
        self.reason = ttk.Entry(self.chooser)
        self.reason.pack(side="left", expand=True, fill="x", padx=(6, 0))
        details = tk.Frame(self, bg=BG)
        details.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.details = tk.Text(details, width=1, height=3, wrap="char", bg=BG, fg=MUTED,
                               relief="flat", font="TkDefaultFont", highlightthickness=0)
        self.details.pack(side="left", fill="x", expand=True)
        scroll = ttk.Scrollbar(details, command=self.details.yview)
        scroll.pack(side="right", fill="y")
        self.details.configure(yscrollcommand=scroll.set)
        self.source = EvidencePane(self, "凭证原件")
        self.source.grid(row=4, column=0, sticky="nsew", padx=(0, 6))
        self.reference = EvidencePane(self, "参照原件")
        self.reference.grid(row=4, column=1, sticky="nsew", padx=(6, 0))

        bar = tk.Frame(self, bg=BG)
        bar.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(12, 8))
        self.decision = ttk.Combobox(bar, state="readonly", values=DECISIONS, width=10)
        self.reviewer = ttk.Entry(bar, width=14)
        self.note = ttk.Entry(bar)
        for label, widget in (("复核结论", self.decision), ("复核人", self.reviewer), ("意见", self.note)):
            tk.Label(bar, text=label, fg=INK, bg=BG).pack(side="left")
            widget.pack(side="left", fill="x", expand=widget is self.note, padx=(4, 10))
        tk.Button(bar, text="保存复核", command=self.save, fg="white", bg=TEAL, padx=14,
                  activebackground=INK, activeforeground="white", relief="flat").pack(side="right")
        self.feedback = tk.Label(self, anchor="w", fg=MUTED, bg=BG, width=1)
        self.feedback.grid(row=6, column=0, columnspan=2, sticky="ew")
        self.bind("<Control-s>", lambda _: self.save())
        self.bind("<Alt-Left>", lambda _: self.go(self.index - 1))
        self.bind("<Alt-Right>", lambda _: self.go(self.index + 1))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_queue()
        self.show_row()

    def refresh_queue(self):
        choices = []
        for n in self.keys:
            row = self.report.rows[n]
            decision = row["复核结论"] or "未复核"
            selected = self.report.selected(n)
            changed = f" · 采用候选 {selected+1}" if selected else ""
            choices.append(f"第 {n} 行　机器提示 {row['核查状态']}　{decision}{changed}　{row['凭证文件']}  P{row['凭证页码']}")
        self.queue.configure(values=choices)
        self.queue.current(self.index)

    def show_row(self):
        self.loaded_pair = None
        key = self.keys[self.index]
        row = self.report.rows[key]
        self.queue.current(self.index)
        self.back.configure(state="normal" if self.index else "disabled")
        self.forward.configure(state="normal" if self.index + 1 < len(self.keys) else "disabled")
        options = self.report.options(key)
        if len(options) > 1:
            labels = []
            for i, item in enumerate(options):
                rank = "原推荐" if i == 0 else f"候选 {i+1}"
                path = Path(item["参照路径"])
                labels.append(f"{rank}   P{item['参照页码']}   {item['相似度']:.1%}   {path.parent.name}/{path.name}")
            self.choice.configure(values=labels)
            self.chooser.grid()
        else:
            self.choice.configure(values=["原推荐"])
            self.chooser.grid_remove()
        self.source.load(row["凭证路径"], row["凭证文件"], row["凭证页码"], row.get("凭证金额区域"))
        self.show_choice(self.report.selected(key))
        self.saved = self.draft()

    def change_choice(self, event):
        index = self.choice.current()
        if index == self.displayed:
            return
        if self.draft() != self.preview_start and not messagebox.askyesno(
            "切换参照", "切换会放弃当前候选上未保存的填写内容。继续切换？", parent=self
        ):
            self.choice.current(self.displayed)
            return
        self.show_choice(index)

    def show_choice(self, index):
        self.loaded_pair = None
        key = self.keys[self.index]
        row = self.report.rows[key]
        target = self.report.options(key)[index]
        changed = index != self.report.selected(key)
        self.displayed = index
        self.choice.current(index)
        status = target["核查状态"]
        marker = "改选预览 · " if changed else ("已改选 · " if index else "")
        self.summary.configure(
            text=f"{marker}{status}     凭证 {_money(row['凭证金额'])}     参照 {_money(target['参照金额'])}"
                 f"     差额（凭证 − 参照） {_money(target['差额'])}",
            fg=RUST if status in ("金额差异", "字段冲突") else INK)
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        others = self.report.other_references(key, index)
        if others:
            lines = "、".join(map(str, others[:5])) + (" 等" if len(others) > 5 else "")
            self.details.insert("end", f"请核实重复引用。对比结果第 {lines} 行也指向此页。\n")
        self.details.insert(
            "end", f"{target['核查说明'] or ''}\n参照路径  {target['参照路径'] or '无'}  P{target['参照页码'] or '—'}"
                   f"\n附件页  {row['附件页码'] or '无'}"
                   f"     候选  {row['候选详情'] or '无'}\n凭证路径  {row['凭证路径'] or '无'}"
        )
        self.details.yview_moveto(0)
        self.details.configure(state="disabled")
        self.reference.load(target["参照路径"], target["参照文件"], target["参照页码"], target.get("参照金额区域"))
        # A previous signature is never a draft for a different reference.
        self.decision.set("" if changed else row["复核结论"] or "")
        self.reason.configure(state="normal")
        for field, column in ((self.reviewer, "复核人"), (self.note, "复核意见"), (self.reason, "改选理由")):
            field.delete(0, "end")
            if not changed:
                field.insert(0, row.get(column) or "")
        if not changed:
            self.reason.configure(state="disabled")
        self.preview_start = self.draft()
        hint = ("请填写改选理由、复核人和结论。保存后保留原推荐并追加改选记录。" if changed else
                f"翻页仅供查阅。Alt + ← / → 切换凭证，Ctrl + S 保存。    {row['复核时间'] or ''}")
        self.feedback.configure(text=f"{self.index+1} / {len(self.keys)}     {hint}")
        self.loaded_pair = (key, index)

    def draft(self):
        return self.decision.get(), self.reviewer.get(), self.note.get(), self.displayed, self.reason.get()

    def save(self):
        key = self.keys[self.index]
        try:
            if self.loaded_pair != (key, self.choice.current()):
                raise ValueError("当前凭证或候选页未完整加载，请重新打开底稿。")
            if self.decision.get() == "确认一致" or self.displayed != self.report.selected(key):
                if any(pane.number != pane.original for pane in (self.source, self.reference)):
                    raise ValueError("当前浏览页不是定位页。请先点“定位原页”，如需改选请使用“复核参照”。")
            self.report.save(key, *self.draft())
        except Exception as error:
            self.source.draw()
            self.reference.draw()
            messagebox.showerror("复核意见未保存", str(error), parent=self)
            return False
        self.refresh_queue()
        self.show_row()
        self.feedback.configure(text=f"复核意见已保存到 {self.report.path.name} 的第 {key} 行。")
        return True

    def can_leave(self):
        if self.draft() == self.saved:
            return True
        choice = messagebox.askyesnocancel("未保存的意见", "是否先保存本笔复核意见？", parent=self)
        return self.save() if choice else choice is False

    def go(self, index):
        self.queue.current(self.index)
        if index != self.index and 0 <= index < len(self.keys) and self.can_leave():
            self.index = index
            self.show_row()

    def close(self):
        if self.can_leave():
            self.destroy()


def open_review(parent, report_path):
    """Open an existing local report without changing any original PDF."""
    try:
        report = ReviewBook(report_path)
    except Exception as error:
        messagebox.showerror("无法打开复核报告", str(error), parent=parent)
        return None
    return ReviewWindow(parent, report)
