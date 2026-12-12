"""PDF OCR Pro 桌面端：导入凭证、跟踪文件处理情况并复核原件。"""

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None

logger = logging.getLogger(__name__)

STATS_TAB = "📊 统计数据"
LOG_TAB = "📜 运行日志"


class Theme:
    BG = "#F3F6F8"
    WHITE = "#FFFFFF"
    TEXT = "#132F3A"
    MUTED = "#506270"
    BORDER = "#C6D3DB"
    PRIMARY = "#006B61"
    HOVER = "#00534B"
    PALE = "#E0F3EF"
    ALERT = "#AC3622"
    CAUTION = "#925300"


class FolderInputCard(ctk.CTkFrame):
    def __init__(self, parent, title, placeholder):
        super().__init__(parent, fg_color=Theme.WHITE, corner_radius=10)
        self.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            self, text=title, font=ctk.CTkFont(size=14, weight="bold"), text_color=Theme.TEXT
        ).grid(row=0, column=0, sticky="w", padx=15, pady=(8, 3))
        self.count = ctk.CTkLabel(self, text="", text_color=Theme.MUTED)
        self.count.grid(row=0, column=1, padx=(8, 15), pady=(8, 3))
        self.entry = ctk.CTkEntry(
            self, height=36, border_width=1, border_color=Theme.BORDER, fg_color=Theme.BG,
            placeholder_text=placeholder, placeholder_text_color=Theme.MUTED
        )
        self.entry.grid(row=1, column=0, sticky="ew", padx=(15, 0), pady=(0, 14))
        self.browse_btn = ctk.CTkButton(
            self, text="浏览", width=70, height=36, fg_color=Theme.PALE,
            text_color=Theme.HOVER, hover_color="#CBE7E1", command=self._browse
        )
        self.browse_btn.grid(row=1, column=1, padx=(8, 15), pady=(0, 14))
        if TkinterDnD:
            self.entry.drop_target_register(DND_FILES)
            self.entry.dnd_bind("<<Drop>>", self._on_drop)
        self.entry.bind("<KeyRelease>", lambda _: self.count.configure(text=""))

    def _browse(self):
        folder = filedialog.askdirectory(parent=self)
        if folder:
            self.set_path(folder)

    def _on_drop(self, event):
        paths = self.tk.splitlist(event.data)
        if (self.entry.cget("state") == "normal" and len(paths) == 1
                and os.path.isdir(paths[0])):
            self.set_path(paths[0])

    def set_path(self, path):
        self.count.configure(text="")
        self.entry.delete(0, "end")
        self.entry.insert(0, str(path))

    def get_path(self):
        return self.entry.get().strip()


def batch_status(stats):
    """文件处理成功与金额一致是不同的结论。未知或矛盾的返回值不得标记为成功。"""
    status = stats.get("status", "failed")
    if status in ("no_files", "failed", "cancelled", "partial"):
        return status
    total = stats.get("voucher_files", 0) + stats.get("reference_files", 0)
    if (status != "success" or not total or not stats.get("total_groups")
            or not stats.get("report_path") or stats.get("errors")):
        return "failed"
    if stats.get("failed_files") or stats.get("successful_files") != total:
        return "partial" if stats.get("successful_files") else "failed"
    return "success"


class ModernOCRApp:
    def __init__(self):
        ctk.set_appearance_mode("light")
        self.root = TkinterDnD.Tk() if TkinterDnD else ctk.CTk()
        self.root.title("PDF OCR Pro · 凭证核查")
        self.root.geometry("1150x760")
        self.root.minsize(950, 650)
        if TkinterDnD:
            self.root.configure(bg=Theme.BG)
        else:
            self.root.configure(fg_color=Theme.BG)
        self.is_running = False
        self.cancel_event = threading.Event()
        self.closing = False
        self.msg_queue = queue.Queue()
        self.last_stats = {}
        self._retry_cache = {}
        self.review_window = None
        self.settings = {"engine": "rapid", "confidence_threshold": 0.85}
        self._create_modern_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(100, self._check_queue)

    def _create_modern_ui(self):
        self.root.grid_columnconfigure(0, weight=4, uniform="panel")
        self.root.grid_columnconfigure(1, weight=6, uniform="panel")
        self.root.grid_rowconfigure(1, weight=1)
        self._create_header()
        left = ctk.CTkFrame(self.root, fg_color=Theme.BG)
        left.grid(row=1, column=0, sticky="nsew", padx=(24, 16), pady=20)
        self._create_left_panel(left)
        right = ctk.CTkFrame(self.root, fg_color=Theme.BG)
        right.grid(row=1, column=1, sticky="nsew", padx=(0, 24), pady=20)
        self._create_right_panel(right)

    def _create_header(self):
        header = ctk.CTkFrame(self.root, fg_color=Theme.WHITE, corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="凭证核查", font=ctk.CTkFont(size=23, weight="bold"),
            text_color=Theme.TEXT
        ).grid(row=0, column=0, padx=24, pady=(12, 0), sticky="w")
        ctk.CTkLabel(
            header, text="PDF OCR Pro   /   查找原件与核对金额", text_color=Theme.MUTED
        ).grid(row=1, column=0, sticky="w", padx=24, pady=(0, 10))
        self.engine_var = ctk.StringVar(value=self.settings["engine"])
        self.dpi_var = ctk.StringVar(value="150")
        for col, title, variable, values, command in [
            (1, "识别引擎", self.engine_var, ["rapid", "hybrid", "deepseek"], self._on_engine_change),
            (2, "分辨率 DPI", self.dpi_var, ["100", "150", "200"], None)
        ]:
            ctk.CTkLabel(header, text=title, text_color=Theme.MUTED).grid(
                row=0, column=col, sticky="sw", padx=(0, 24)
            )
            menu = ctk.CTkOptionMenu(
                header, variable=variable, values=values, command=command, width=110, height=32,
                fg_color=Theme.BG, button_color=Theme.PALE, button_hover_color="#CBE7E1",
                text_color=Theme.TEXT
            )
            menu.grid(row=1, column=col, padx=(0, 24), pady=(0, 10))
            if col == 1:
                self.engine_menu = menu
            else:
                self.dpi_menu = menu
        self.threshold_box = ctk.CTkFrame(header, fg_color=Theme.WHITE)
        self.threshold_box.grid(row=0, column=3, rowspan=2, padx=(0, 24))
        self.conf_value_label = ctk.CTkLabel(self.threshold_box, text_color=Theme.MUTED)
        self.conf_value_label.pack(anchor="w")
        self.conf_slider = ctk.CTkSlider(
            self.threshold_box, from_=0.5, to=1.0, number_of_steps=10, width=150,
            progress_color=Theme.PRIMARY, button_color=Theme.PRIMARY,
            button_hover_color=Theme.HOVER, command=self._on_conf_change
        )
        self.conf_slider.pack(pady=(5, 8))
        self.conf_slider.set(self.settings["confidence_threshold"])
        self._on_conf_change(self.settings["confidence_threshold"])
        self.threshold_box.grid_remove()

    def _on_engine_change(self, value):
        self.settings["engine"] = value
        if value == "hybrid":
            self.threshold_box.grid()
        else:
            self.threshold_box.grid_remove()

    def _on_conf_change(self, value):
        self.settings["confidence_threshold"] = value
        self.conf_value_label.configure(text=f"OCR 复核阈值   {value:.2f}")

    def _create_left_panel(self, left):
        self.voucher_card = FolderInputCard(left, "待核凭证", "选择存放凭证 PDF 的文件夹")
        self.reference_card = FolderInputCard(left, "参照资料", "选择原凭证、发票等资料的文件夹")
        self.output_card = FolderInputCard(left, "输出位置", "留空时在桌面新建结果目录")
        self.cards = (self.voucher_card, self.reference_card, self.output_card)
        for card in self.cards:
            card.pack(fill="x", pady=(0, 12))

        actions = ctk.CTkFrame(left, fg_color="transparent")
        actions.pack(side="bottom", fill="x")
        actions.columnconfigure((0, 1), weight=1)
        self.start_btn = ctk.CTkButton(
            actions, text="开始核查", font=ctk.CTkFont(size=16, weight="bold"),
            height=46, fg_color=Theme.PRIMARY, hover_color=Theme.HOVER,
            text_color=Theme.WHITE, command=self._start_processing
        )
        self.start_btn.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.fresh_btn = ctk.CTkButton(
            actions, text="重新核查全部", height=46, fg_color=Theme.PALE,
            text_color=Theme.HOVER, hover_color="#CBE7E1",
            command=lambda: self._start_processing(restart=True)
        )
        self.stop_btn = ctk.CTkButton(
            actions, text="停止", height=36, fg_color="#FCEBE6",
            text_color=Theme.ALERT, hover_color="#FBD7CD",
            state="disabled", command=self._stop_processing
        )
        self.stop_btn.grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self.open_btn = ctk.CTkButton(
            actions, text="打开输出目录", height=36, fg_color=Theme.WHITE, border_width=1,
            border_color=Theme.BORDER, text_color=Theme.TEXT, hover_color=Theme.PALE,
            state="disabled", command=self._open_output_folder
        )
        self.open_btn.grid(row=1, column=1, sticky="ew", padx=(6, 0))

        progress = ctk.CTkFrame(left, fg_color=Theme.WHITE, corner_radius=10)
        progress.pack(fill="x")
        progress.columnconfigure(0, weight=1)
        self.current_file_label = ctk.CTkLabel(
            progress, text="等待选择资料", anchor="w", text_color=Theme.TEXT, width=1
        )
        self.current_file_label.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 5))
        self.progress_text = ctk.CTkLabel(
            progress, text="0%", font=ctk.CTkFont(size=14, weight="bold"), text_color=Theme.PRIMARY
        )
        self.progress_text.grid(row=0, column=1, padx=(0, 16), pady=(10, 5))
        self.progress_bar = ctk.CTkProgressBar(
            progress, height=9, progress_color=Theme.PRIMARY, fg_color="#E3EAEE"
        )
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 16))
        self.progress_bar.set(0)

    def _create_right_panel(self, right):
        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.pack(side="bottom", fill="x", pady=(14, 0))
        self.review_btn = ctk.CTkButton(
            actions, text="复核原件", state="disabled", fg_color=Theme.BORDER,
            text_color_disabled=Theme.MUTED,
            hover_color=Theme.HOVER, text_color=Theme.WHITE, height=44,
            font=ctk.CTkFont(size=16, weight="bold"), command=self._review_current
        )
        self.review_btn.pack(side="left", fill="x", expand=True, padx=(0, 12))
        self.history_btn = ctk.CTkButton(
            actions, text="打开已有报告", height=44, fg_color=Theme.WHITE,
            border_width=1, border_color=Theme.BORDER, text_color=Theme.TEXT,
            hover_color=Theme.PALE, command=self._review_existing
        )
        self.history_btn.pack(side="right")
        self.tab_view = ctk.CTkTabview(
            right, corner_radius=10, fg_color=Theme.WHITE, segmented_button_fg_color=Theme.BG,
            segmented_button_selected_color="#BDE7DF", segmented_button_selected_hover_color=Theme.PALE,
            segmented_button_unselected_color=Theme.WHITE, segmented_button_unselected_hover_color=Theme.BG,
            text_color=Theme.TEXT
        )
        self.tab_view.pack(fill="both", expand=True)
        self.tab_view.add(STATS_TAB)
        self.tab_view.add(LOG_TAB)
        stats = self.tab_view.tab(STATS_TAB)
        self.summary = ctk.CTkLabel(
            stats, text="准备核查", font=ctk.CTkFont(size=20, weight="bold"),
            text_color=Theme.TEXT, anchor="w"
        )
        self.summary.pack(fill="x", padx=18, pady=(15, 4))
        self.hint = ctk.CTkLabel(
            stats, text="先选择两类资料。系统将为每组凭证查找候选原件并核对金额。",
            wraplength=450, anchor="w", justify="left", text_color=Theme.MUTED
        )
        self.hint.pack(fill="x", padx=18, pady=(0, 8))
        self.stat_cards = {}
        self._metric_row(stats, [
            ("total_files", "发现文件", Theme.TEXT),
            ("successful_files", "成功文件", Theme.PRIMARY),
            ("failed_files", "失败文件", Theme.ALERT)
        ])
        self.groups_label = ctk.CTkLabel(
            stats, text="凭证组", font=ctk.CTkFont(size=15, weight="bold"), text_color=Theme.TEXT
        )
        self.groups_label.pack(anchor="w", padx=18, pady=(16, 5))
        self._metric_row(stats, [
            ("conflicts", "差异或冲突", Theme.ALERT),
            ("pending", "待复核", Theme.CAUTION),
            ("unmatched", "未找到", Theme.MUTED),
            ("matched", "金额一致", Theme.PRIMARY)
        ])
        ctk.CTkLabel(
            stats, text="金额一致仅表示提取到的金额相符，仍须人工确认原件与交易关系。",
            text_color=Theme.MUTED, wraplength=450, justify="left"
        ).pack(anchor="w", padx=18, pady=(12, 0))
        self.detail = ctk.CTkLabel(
            stats, text="", text_color=Theme.MUTED, anchor="w", wraplength=450, justify="left"
        )
        self.detail.pack(fill="x", padx=18, pady=(5, 0))
        self.log_textbox = ctk.CTkTextbox(
            self.tab_view.tab(LOG_TAB), fg_color=Theme.BG, wrap="word", state="disabled",
            text_color=Theme.TEXT, font=ctk.CTkFont(size=13)
        )
        self.log_textbox.pack(fill="both", expand=True, padx=10, pady=12)

    def _metric_row(self, parent, metrics):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12)
        for i, (key, title, color) in enumerate(metrics):
            row.columnconfigure(i, weight=1, uniform="stat")
            card = ctk.CTkFrame(row, fg_color=Theme.BG, corner_radius=8)
            card.grid(row=0, column=i, padx=5, sticky="ew")
            ctk.CTkLabel(card, text=title, text_color=Theme.MUTED).pack(pady=(9, 0))
            label = ctk.CTkLabel(
                card, text="—", text_color=color, font=ctk.CTkFont(size=24, weight="bold")
            )
            label.pack(pady=(0, 12))
            self.stat_cards[key] = label

    def _log(self, message):
        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", f"[{datetime.now():%H:%M:%S}] {message}\n")
        self.log_textbox.see("end")
        self.log_textbox.configure(state="disabled")

    def _set_busy(self, busy):
        self.is_running = busy
        state = "disabled" if busy else "normal"
        for widget in (self.start_btn, self.engine_menu, self.dpi_menu, self.conf_slider,
                       self.history_btn):
            widget.configure(state=state)
        for card in self.cards:
            card.entry.configure(state=state)
            card.browse_btn.configure(state=state)
        self.stop_btn.configure(state="normal" if busy else "disabled")

    def _start_processing(self, restart=False):
        if self.is_running or not self._close_review():
            return
        voucher, reference, output = [card.get_path() for card in self.cards]
        for path, name in ((voucher, "待核凭证"), (reference, "参照资料")):
            if not os.path.isdir(path):
                messagebox.showerror("无法开始核查", f"请选择有效的{name}文件夹。", parent=self.root)
                return
        if not output:
            output = str(Path.home() / "Desktop" / f"OCR_结果_{datetime.now():%Y%m%d_%H%M%S}")
            self.output_card.set_path(output)

        self.last_stats = {}
        if restart:
            self._retry_cache = {}
        self.fresh_btn.grid_forget()
        self.start_btn.grid_configure(columnspan=2, padx=0)
        self.start_btn.configure(text="正在核查")
        self.cancel_event.clear()
        self.start_time = time.monotonic()
        self._set_busy(True)
        self.review_btn.configure(state="disabled", fg_color=Theme.BORDER)
        self.open_btn.configure(state="disabled")
        self.progress_bar.configure(progress_color=Theme.PRIMARY)
        self._set_progress(0)
        self.current_file_label.configure(text="清点文件…")
        self.summary.configure(text="正在核查", text_color=Theme.TEXT)
        self.hint.configure(text="文件处理结束后可查看凭证组统计。详细进度见运行日志。")
        self.tab_view.set(STATS_TAB)
        self._update_stats_tab({})
        # Tk 变量只在主线程访问；子线程通过消息队列传回数据。
        options = dict(self.settings, dpi=int(self.dpi_var.get()), retry_cache=self._retry_cache)
        self._log(f"开始核查   引擎 {options['engine']}   DPI {options['dpi']}")
        threading.Thread(
            target=self._run_processing, args=(voucher, reference, output, options), daemon=True
        ).start()

    def _run_processing(self, voucher, reference, output, options):
        def callback(msg_type, **data):
            if self.cancel_event.is_set():
                raise InterruptedError("用户取消")
            self.msg_queue.put({"type": msg_type, **data})

        try:
            from run_ocr import run_ocr_pipeline_with_callback

            stats = run_ocr_pipeline_with_callback(voucher, reference, output, callback, **options)
        except InterruptedError:
            stats = {"status": "cancelled"}
        except Exception as exc:
            logger.exception("凭证核查失败")
            stats = {"status": "failed", "errors": [str(exc)]}
        self.msg_queue.put({"type": "done", "stats": stats})

    def _stop_processing(self):
        if self.is_running:
            self.cancel_event.set()
            self.stop_btn.configure(state="disabled")
            self.current_file_label.configure(text="等待当前操作结束…")
            self._log("已请求停止，等待当前操作结束。")

    def _close(self):
        if not self._close_review():
            return
        if self.is_running and not self.cancel_event.is_set() and not messagebox.askyesno(
            "停止并退出", "正在处理文件。是否停止任务并在当前操作结束后退出？", parent=self.root
        ):
            return
        if self.is_running:
            self.closing = True
            self._stop_processing()
        else:
            self.root.destroy()

    def _check_queue(self):
        # 限制每轮处理量，以免大量日志挤占停止按钮的响应时间。
        for _ in range(100):
            try:
                msg = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            if msg["type"] == "done" and self.closing:
                self.root.destroy()
                return
            self._handle_message(msg)
        self.root.after(100, self._check_queue)

    def _handle_message(self, msg):
        kind = msg["type"]
        if kind == "done":
            stats = msg["stats"] or {}
            if self.cancel_event.is_set():
                stats = {"status": "cancelled"}
            self._processing_done(stats)
        elif kind == "log":
            self._log(msg["text"])
        elif not self.cancel_event.is_set():
            if kind == "inventory":
                self._update_stats_tab(msg)
            elif kind == "progress":
                self._set_progress(min(99, msg["value"]))
            elif kind in ("file", "status"):
                self.current_file_label.configure(text=msg["text"])

    def _set_progress(self, percent):
        self.progress_bar.set(percent / 100)
        self.progress_text.configure(text=f"{int(percent)}%")

    def _update_stats_tab(self, stats):
        for key, card in (("voucher_files", self.voucher_card), ("reference_files", self.reference_card)):
            card.count.configure(text=f"{stats[key]} 份" if key in stats else "")
        numbers = dict(stats)
        if "voucher_files" in stats and "reference_files" in stats:
            numbers["total_files"] = stats["voucher_files"] + stats["reference_files"]
        for key, label in self.stat_cards.items():
            label.configure(text=str(numbers.get(key, "—")))
        self.groups_label.configure(text=f"凭证组   /   {stats.get('total_groups', '—')} 组")
        self.detail.configure(text="")

    def _processing_done(self, stats):
        self._set_busy(False)
        self.last_stats = stats
        status = batch_status(stats)
        if status == "partial":
            self.start_btn.configure(text="重试失败文件")
            self.start_btn.grid_configure(columnspan=1, padx=(0, 6))
            self.fresh_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=(0, 10))
            self._log("重试将复用未变化文件的成功识别结果，重新比对并生成新报告。人工意见仅保留在原报告中。")
        else:
            self._retry_cache = {}
            self.start_btn.configure(text="开始核查")
        self._update_stats_tab(stats)
        self.tab_view.set(STATS_TAB)
        elapsed = time.monotonic() - self.start_time
        total = stats.get("voucher_files", 0) + stats.get("reference_files", 0)
        successful = stats.get("successful_files", 0)
        can_review = bool(stats.get("report_path") and stats.get("total_groups"))
        can_review = can_review and status in ("success", "partial")
        if can_review:
            self.review_btn.configure(state="normal", fg_color=Theme.PRIMARY)
        if stats.get("output_folder") and (stats.get("report_path") or successful):
            self.open_btn.configure(state="normal")

        if status == "success":
            title, color = "文件处理完成", Theme.PRIMARY
            hint = "请打开原件，优先核查差异、冲突与未找到参照资料的凭证组。"
            self._set_progress(100)
        else:
            title, hint = {
                "partial": ("部分文件处理失败", "本批资料不完整。修复后可重试，人工意见仅保留在原报告中。"),
                "no_files": ("未找到可用的 PDF", "请检查待核凭证与参照资料文件夹。"),
                "cancelled": ("任务已停止", "本批核查未完成，请勿使用未完成的输出。"),
                "failed": ("核查失败", "请查看运行日志并修复错误后重试。")
            }[status]
            color = Theme.CAUTION if status in ("partial", "cancelled") else Theme.ALERT
            self.progress_bar.configure(progress_color=color)
            self._set_progress(100 * successful / total if 0 < successful < total else 0)
        self.summary.configure(text=title, text_color=color)
        self.current_file_label.configure(text=title)
        self.hint.configure(text=hint)
        detail = f"耗时 {elapsed:.1f} 秒"
        if stats.get("report_path"):
            path = Path(stats["report_path"])
            detail += f"    ·    {stats.get('voucher_pages', 0)} 页凭证    ·    {stats.get('reference_pages', 0)} 页参照资料"
            detail += f"\n本批报告   {path.parent.name} / {path.name}"
        self.detail.configure(text=detail)
        self._log(f"{title}   耗时 {elapsed:.1f} 秒")
        if status not in ("success", "cancelled"):
            errors = stats.get("errors") or []
            for error in errors:
                self._log(error)
            counts = f"成功 {successful} 份，失败 {stats.get('failed_files', 0)} 份。\n" if total else ""
            reason = f"\n\n{errors[0][:250]}" if errors else ""
            alert = messagebox.showwarning if status in ("partial", "no_files") else messagebox.showerror
            alert(title, counts + hint + reason, parent=self.root)

    def _review_current(self):
        self._open_review(self.last_stats["report_path"])

    def _close_review(self):
        # 父窗口销毁时 Tk 不会主动询问子窗口是否保存草稿。
        if self.review_window is not None and self.review_window.winfo_exists():
            self.review_window.close()
            if self.review_window.winfo_exists():
                return False
        self.review_window = None
        return True

    def _review_existing(self):
        path = filedialog.askopenfilename(
            title="选择核查报告", filetypes=[("Excel 报告", "*.xlsx")], parent=self.root
        )
        if path:
            self._open_review(path)

    def _open_review(self, path):
        if not self._close_review():
            return
        try:
            from review_window import open_review

            self.review_window = open_review(self.root, path)
        except Exception as exc:
            messagebox.showerror("无法打开报告", str(exc), parent=self.root)

    def _open_output_folder(self):
        folder = self.last_stats["output_folder"]
        try:
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"输出目录不存在：{folder}")
            if os.name == "nt":
                os.startfile(folder)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])
        except OSError as exc:
            messagebox.showerror("无法打开输出目录", str(exc), parent=self.root)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    ModernOCRApp().run()
