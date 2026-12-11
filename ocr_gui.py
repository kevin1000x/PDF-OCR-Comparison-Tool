"""
PDF OCR处理工具 - 桌面GUI版
============================

功能：
1. 图形界面选择文件夹
2. 实时显示处理进度
3. 生成可搜索PDF和对比报告
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from datetime import datetime
import queue
import logging

# 添加当前目录到路径
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCRApplication:
    """PDF OCR处理工具 GUI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PDF OCR处理工具")
        self.root.geometry("700x550")
        self.root.resizable(True, True)
        
        # 设置图标（如果有）
        try:
            self.root.iconbitmap("icon.ico")
        except:
            pass
        
        # 状态变量
        self.voucher_folder = tk.StringVar()
        self.reference_folder = tk.StringVar()
        self.output_folder = tk.StringVar()
        self.status_text = tk.StringVar(value="就绪")
        self.progress_value = tk.DoubleVar(value=0)
        self.current_file = tk.StringVar(value="")
        
        # 消息队列（用于线程间通信）
        self.msg_queue = queue.Queue()
        
        # 处理线程
        self.processing_thread = None
        self.is_running = False
        
        # 创建界面
        self._create_widgets()
        
        # 定时检查消息队列
        self.root.after(100, self._check_queue)
    
    def _create_widgets(self):
        """创建界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 标题
        title_label = ttk.Label(
            main_frame, 
            text="PDF OCR处理工具", 
            font=("Microsoft YaHei", 16, "bold")
        )
        title_label.pack(pady=(0, 15))
        
        # 文件夹选择框架
        folder_frame = ttk.LabelFrame(main_frame, text="文件夹设置", padding="10")
        folder_frame.pack(fill=tk.X, pady=5)
        
        # 凭证文件夹
        self._create_folder_row(
            folder_frame, 
            "凭证文件夹:", 
            self.voucher_folder, 
            0
        )
        
        # 参照资料文件夹
        self._create_folder_row(
            folder_frame, 
            "参照资料文件夹:", 
            self.reference_folder, 
            1
        )
        
        # 输出文件夹
        self._create_folder_row(
            folder_frame, 
            "输出文件夹:", 
            self.output_folder, 
            2
        )
        
        # 进度框架
        progress_frame = ttk.LabelFrame(main_frame, text="处理进度", padding="10")
        progress_frame.pack(fill=tk.X, pady=10)
        
        # 当前文件
        file_label = ttk.Label(progress_frame, textvariable=self.current_file)
        file_label.pack(fill=tk.X)
        
        # 进度条
        self.progress_bar = ttk.Progressbar(
            progress_frame, 
            variable=self.progress_value,
            maximum=100,
            mode='determinate'
        )
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # 状态文本
        status_label = ttk.Label(
            progress_frame, 
            textvariable=self.status_text,
            font=("Microsoft YaHei", 10)
        )
        status_label.pack(fill=tk.X)
        
        # 日志框架
        log_frame = ttk.LabelFrame(main_frame, text="处理日志", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # 日志文本框
        self.log_text = tk.Text(log_frame, height=10, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.pack(fill=tk.Y, side=tk.RIGHT)
        self.log_text.config(yscrollcommand=scrollbar.set)
        
        # 按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        # 开始按钮
        self.start_button = ttk.Button(
            button_frame, 
            text="▶ 开始处理", 
            command=self._start_processing,
            width=20
        )
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        # 停止按钮
        self.stop_button = ttk.Button(
            button_frame, 
            text="■ 停止", 
            command=self._stop_processing,
            width=15,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        # 打开输出文件夹按钮
        self.open_button = ttk.Button(
            button_frame, 
            text="📁 打开输出文件夹", 
            command=self._open_output_folder,
            width=18
        )
        self.open_button.pack(side=tk.RIGHT, padx=5)
    
    def _create_folder_row(self, parent, label_text, variable, row):
        """创建文件夹选择行"""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=3)
        
        label = ttk.Label(frame, text=label_text, width=15)
        label.pack(side=tk.LEFT)
        
        entry = ttk.Entry(frame, textvariable=variable)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        button = ttk.Button(
            frame, 
            text="浏览...", 
            command=lambda: self._browse_folder(variable),
            width=8
        )
        button.pack(side=tk.RIGHT)
    
    def _browse_folder(self, variable):
        """浏览文件夹"""
        folder = filedialog.askdirectory()
        if folder:
            variable.set(folder)
    
    def _log(self, message):
        """添加日志"""
        self.log_text.config(state=tk.NORMAL)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
    
    def _check_queue(self):
        """检查消息队列"""
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                msg_type = msg.get('type')
                
                if msg_type == 'log':
                    self._log(msg['text'])
                elif msg_type == 'progress':
                    self.progress_value.set(msg['value'])
                elif msg_type == 'status':
                    self.status_text.set(msg['text'])
                elif msg_type == 'file':
                    self.current_file.set(f"当前文件: {msg['text']}")
                elif msg_type == 'done':
                    self._processing_done(msg['stats'])
                    
        except queue.Empty:
            pass
        
        self.root.after(100, self._check_queue)
    
    def _start_processing(self):
        """开始处理"""
        # 验证输入
        if not self.voucher_folder.get():
            messagebox.showerror("错误", "请选择凭证文件夹")
            return
        
        if not self.reference_folder.get():
            messagebox.showerror("错误", "请选择参照资料文件夹")
            return
        
        if not os.path.isdir(self.voucher_folder.get()):
            messagebox.showerror("错误", "凭证文件夹不存在")
            return
        
        if not os.path.isdir(self.reference_folder.get()):
            messagebox.showerror("错误", "参照资料文件夹不存在")
            return
        
        # 设置默认输出文件夹
        if not self.output_folder.get():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_output = str(Path.home() / "Desktop" / f"OCR_结果_{timestamp}")
            self.output_folder.set(default_output)
        
        # 更新UI
        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.progress_value.set(0)
        self.status_text.set("正在初始化...")
        
        # 清空日志
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)
        
        # 启动处理线程
        self.processing_thread = threading.Thread(
            target=self._run_processing,
            args=(self.voucher_folder.get(), self.reference_folder.get(), self.output_folder.get()),
            daemon=True
        )
        self.processing_thread.start()
        
        self._log("处理开始...")
    
    def _run_processing(self, voucher, reference, output):
        """在后台线程中运行处理"""
        try:
            from run_ocr import run_ocr_pipeline_with_callback
            
            def progress_callback(msg_type, **kwargs):
                if not self.is_running:
                    raise InterruptedError("用户取消")
                self.msg_queue.put({'type': msg_type, **kwargs})
            
            stats = run_ocr_pipeline_with_callback(voucher, reference, output, progress_callback)
        except InterruptedError:
            stats = {'status': 'cancelled'}
        except Exception as e:
            stats = {'status': 'failed', 'errors': [str(e)]}
        self.msg_queue.put({'type': 'done', 'stats': stats})

    def _stop_processing(self):
        """停止处理"""
        self.is_running = False
        self.status_text.set("正在停止...")
        self._log("正在停止处理...")
    
    def _processing_done(self, stats):
        """区分文件处理状态和凭证核查结果。"""
        self.is_running = False
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.current_file.set("")
        status = stats.get('status')
        title = {
            'success': '处理完成', 'partial': '部分文件处理失败',
            'no_files': '凭证和参照资料各需至少一个 PDF 文件', 'cancelled': '处理已取消',
        }.get(status, '处理失败')
        self.status_text.set(title)
        self._log(title)
        if status == 'cancelled':
            return

        lines = [
            f"文件成功 {stats.get('successful_files', 0)} 个，失败 {stats.get('failed_files', 0)} 个",
            f"金额一致 {stats.get('matched', 0)} 组，金额差异或字段冲突 {stats.get('conflicts', 0)} 组",
            f"待复核 {stats.get('pending', 0)} 组，未找到 {stats.get('unmatched', 0)} 组",
        ]
        if stats.get('report_path'):
            lines.append(f"核查报告：{stats['report_path']}")
        elif stats.get('output_folder'):
            lines.append(f"输出目录：{stats['output_folder']}")
        errors = stats.get('errors', [])
        for line in lines + errors:
            self._log(line)
        if errors:
            lines.append(errors[0])
            if len(errors) > 1:
                lines.append("更多异常请查看处理日志。")
        if status == 'success':
            self.progress_value.set(100)
            messagebox.showinfo(title, "\n".join(lines))
        elif status == 'partial':
            messagebox.showwarning(title, "\n".join(lines))
        else:
            messagebox.showerror(title, "\n".join(lines))

    def _open_output_folder(self):
        """打开输出文件夹"""
        folder = self.output_folder.get()
        if folder and os.path.isdir(folder):
            os.startfile(folder)
        else:
            messagebox.showwarning("提示", "输出文件夹不存在")


def main():
    root = tk.Tk()
    app = OCRApplication(root)
    root.mainloop()


if __name__ == "__main__":
    main()
