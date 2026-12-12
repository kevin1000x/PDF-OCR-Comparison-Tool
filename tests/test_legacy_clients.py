"""Client checks without a display, OCR engine or network."""
import io
import os
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec('tkinter'), 'Tk not installed')
class LegacyGuiTest(unittest.TestCase):
    def test_only_success_is_announced_as_complete(self):
        import ocr_gui
        for status, dialog in [('success', 'showinfo'), ('partial', 'showwarning'),
                               ('failed', 'showerror'), ('no_files', 'showerror'),
                               ('cancelled', None)]:
            with self.subTest(status=status), patch.object(ocr_gui, 'messagebox') as box:
                app = Mock()
                ocr_gui.OCRApplication._processing_done(app, {'status': status, 'conflicts': 2})
                if dialog:
                    getattr(box, dialog).assert_called_once()
                    self.assertIn('字段冲突 2', getattr(box, dialog).call_args.args[1])
                if status != 'success':
                    box.showinfo.assert_not_called()
                    app.progress_value.set.assert_not_called()


@unittest.skipUnless(all(find_spec(module) for module in ('fastapi', 'uvicorn', 'multipart')),
                     'Optional API dependencies not installed')
class ApiTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with patch.dict(os.environ, OCR_DATA_DIR=folder.name):
            import api_server
        self.api = api_server
        log = patch.object(api_server, 'logger')
        log.start()
        self.addCleanup(log.stop)

        # Run the stub pipeline inline so tests need no executor or background I/O.
        async def inline(func, *args, **kwargs):
            return func(*args, **kwargs)

        worker = patch.object(api_server.asyncio, "to_thread", inline)
        worker.start()
        self.addCleanup(worker.stop)
        self.manager = api_server.TaskManager(folder.name)
        manager = patch.object(api_server, 'task_manager', self.manager)
        manager.start()
        self.addCleanup(manager.stop)
        self.task_id = self.manager.create_task(api_server.TaskCreateRequest(dpi=160))
        self.task = self.manager.get_task(self.task_id)

    def upload(self, name):
        return self.api.UploadFile(filename=name, file=io.BytesIO(b'example'))

    async def test_both_inputs_required_and_duplicate_files_rejected(self):
        api = self.api
        await api.upload_voucher(self.task_id, [self.upload('a.pdf')])
        with self.assertRaises(api.HTTPException) as error:
            await api.start_task(self.task_id, api.BackgroundTasks())
        self.assertEqual(error.exception.status_code, 400)
        for files in (['A.PDF'], ['b.pdf', 'B.pdf']):
            with self.assertRaises(api.HTTPException) as duplicate:
                await api.upload_voucher(self.task_id, [self.upload(f) for f in files])
            self.assertEqual(duplicate.exception.status_code, 409)
        self.assertEqual(self.task.total_files, 1)
        await api.upload_reference(self.task_id, [self.upload('a.pdf')])
        await api.start_task(self.task_id, api.BackgroundTasks())
        self.assertEqual(self.task.status, 'processing')
        self.assertEqual(self.task.total_files, 2)

    async def test_partial_report_is_accessible_and_counts_are_honest(self):
        path = self.manager.get_result_dir(self.task_id) / 'report.xlsx'
        path.touch()
        stats = {'status': 'partial', 'successful_files': 2, 'failed_files': 1,
                 'voucher_files': 1, 'reference_files': 2, 'matched': 1, 'conflicts': 2,
                 'pending': 3, 'unmatched': 4, 'report_path': str(path),
                 'errors': ['/data/private/bad.pdf']}
        with patch('run_ocr.run_ocr_pipeline_with_callback', return_value=stats) as pipeline:
            await self.api.process_task(self.task_id)
        self.assertEqual(pipeline.call_args.kwargs, dict(engine='rapid', dpi=160))
        task = self.task
        self.assertEqual((task.status, task.processed_files, task.failed_files), ('partial', 2, 1))
        self.assertEqual((task.matched, task.conflicts, task.pending, task.unmatched), (1, 2, 3, 4))
        self.assertNotIn('/data/', task.error_message)
        results = await self.api.get_results(self.task_id)
        self.assertEqual(results['files'][0]['name'], path.name)

    async def test_status_and_exceptions(self):
        for outcome, status in [({'status': 'success'}, 'completed'),
                                ({'status': 'no_files'}, 'failed'),
                                ({'status': 'failed'}, 'failed'),
                                (RuntimeError('/data/private'), 'failed'),
                                (InterruptedError(), 'cancelled')]:
            with self.subTest(outcome=outcome), patch('run_ocr.run_ocr_pipeline_with_callback',
                                                     side_effect=[outcome]):
                task_id = self.manager.create_task(self.api.TaskCreateRequest())
                await self.api.process_task(task_id)
                task = self.manager.get_task(task_id)
                self.assertEqual(task.status, status)
                self.assertIsNone(task.result_url)
                self.assertNotIn('/data/', task.error_message or '')

    async def test_download_manifest_has_workbook_and_searchable_pdfs(self):
        folder = self.manager.get_result_dir(self.task_id)
        docs = folder / "凭证_可搜索"
        docs.mkdir()
        pdf = docs / "凭证 #1.PDF"
        pdf.touch()
        (folder / "对比报告.xlsx").touch()
        (folder / "临时文件.tmp").touch()
        self.task.result_url = "ready"
        results = await self.api.get_results(self.task_id)
        self.assertEqual(len(results["files"]), 2)
        item = next(f for f in results["files"] if f["name"].endswith(".PDF"))
        self.assertIn("%23", item["download_url"])
        download = await self.api.download_result(self.task_id, item["name"])
        self.assertEqual(download.path, pdf)
        with self.assertRaises(self.api.HTTPException):
            await self.api.download_result(self.task_id, "临时文件.tmp")
