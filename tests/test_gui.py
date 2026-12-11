import os
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ocr_gui_modern import ModernOCRApp, batch_status


def result(**changes):
    stats = dict(
        status="success", voucher_files=1, reference_files=2, successful_files=3, failed_files=0,
        total_groups=1, matched=0, conflicts=1, pending=0, unmatched=0, errors=[],
        report_path="对比报告.xlsx"
    )
    return {**stats, **changes}


class StatusTests(unittest.TestCase):
    def test_no_false_success_or_conflation_of_groups_and_files(self):
        self.assertEqual(batch_status(result()), "success")  # 3 份成功处理，1 组有差异。
        for stats in (
            {}, {"status": "no_files"}, {"status": "failed"}, result(status="partial"),
            result(status="cancelled"), result(status="unknown"), result(report_path=""),
            result(total_groups=0), result(errors=["写出失败"]), result(successful_files=0),
            result(successful_files=1, failed_files=2),
        ):
            with self.subTest(stats=stats):
                self.assertNotEqual(batch_status(stats), "success")

    def test_cancel_interrupts_pipeline_before_dispatch(self):
        app = ModernOCRApp.__new__(ModernOCRApp)
        app.cancel_event = threading.Event()
        app.cancel_event.set()
        app.msg_queue = queue.Queue()

        def fake(source, reference, output, callback):
            callback("progress", value=100)
            return result()

        module = SimpleNamespace(run_ocr_pipeline_with_callback=fake)
        with patch.dict(sys.modules, run_ocr=module):
            app._run_processing("a", "b", "c", {})
        self.assertEqual(app.msg_queue.get_nowait(), {"type": "done", "stats": {"status": "cancelled"}})
        self.assertTrue(app.msg_queue.empty())


@unittest.skipUnless(os.name == "nt" or os.environ.get("DISPLAY"), "需要图形显示")
class WindowTests(unittest.TestCase):
    def test_partial_retry_stop_and_review(self):
        app = ModernOCRApp()
        self.addCleanup(app.root.destroy)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for n, card in enumerate(app.cards):
            subfolder = Path(folder.name) / str(n)
            subfolder.mkdir()
            card.set_path(subfolder)
        app.root.update()
        self.assertEqual(app.engine_var.get(), "rapid")
        self.assertFalse(app.threshold_box.winfo_viewable())
        app._on_engine_change("hybrid")
        app.root.update()
        self.assertTrue(app.threshold_box.winfo_viewable())

        with patch("ocr_gui_modern.threading.Thread") as worker, patch("ocr_gui_modern.messagebox") as alert:
            app.start_btn.invoke()
            app._handle_message({"type": "progress", "value": 100})
            self.assertNotEqual(app.progress_text.cget("text"), "100%")
            cache = app._retry_cache
            cache["ok"] = "成功结果"
            partial = result(status="partial", successful_files=2, failed_files=1, errors=["文件失败"])
            app._handle_message({"type": "done", "stats": partial})
            alert.showwarning.assert_called_once()
            self.assertEqual(app.start_btn.cget("text"), "重试失败文件")
            self.assertEqual(app.stat_cards["successful_files"].cget("text"), "2")
            self.assertEqual(app.stat_cards["conflicts"].cget("text"), "1")
            self.assertEqual(app.review_btn.cget("state"), "normal")
            app.start_btn.invoke()
            self.assertIs(worker.call_args.kwargs["args"][-1]["retry_cache"], cache)
            app._handle_message({"type": "done", "stats": partial})
            app.fresh_btn.invoke()
            self.assertFalse(app._retry_cache)
            app.stop_btn.invoke()
            app.start_btn.invoke()
            self.assertEqual(worker.call_count, 3)
            self.assertTrue(app.is_running)
            app._handle_message({"type": "done", "stats": result()})
            self.assertFalse(app.is_running)
            self.assertEqual(app.review_btn.cget("state"), "disabled")
            self.assertEqual(app.summary.cget("text"), "任务已停止")

            app.start_btn.invoke()
            app._handle_message({"type": "done", "stats": result()})
            self.assertEqual(app.progress_text.cget("text"), "100%")
            open_review = Mock()
            with patch.dict(sys.modules, review_window=SimpleNamespace(open_review=open_review)):
                app.review_btn.invoke()
            open_review.assert_called_once_with(app.root, "对比报告.xlsx")
            app._close()
            open_review.return_value.close.assert_called_once()
            self.assertTrue(app.root.winfo_exists())  # 复核窗口尚未关闭，保留未保存的意见。
