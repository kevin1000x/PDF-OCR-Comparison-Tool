"""
PDF OCR处理工具 - Web API服务
==============================

提供RESTful API接口，支持远程调用OCR处理服务
"""

import os
import sys
import uuid
import shutil
import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from enum import Enum
from urllib.parse import quote

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# 添加当前目录到路径
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================
# 数据模型
# ============================================

class TaskStatus(str, Enum):
    """任务状态"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class OCREngine(str, Enum):
    """OCR引擎"""
    RAPID = "rapid"
    HYBRID = "hybrid"
    DEEPSEEK = "deepseek"
    DEEPSEEK_OCR2 = "deepseek-ocr2"  # 兼容原 API 请求


class TaskCreateRequest(BaseModel):
    """创建任务请求"""
    engine: OCREngine = OCREngine.RAPID
    dpi: int = Field(default=150, ge=72, le=600)
    generate_searchable_pdf: bool = True
    compare_documents: bool = True


class TaskInfo(BaseModel):
    """任务信息"""
    task_id: str
    status: TaskStatus
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    progress: float = 0.0
    total_files: int = 0
    processed_files: int = Field(default=0, description="成功处理的文件数")
    failed_files: int = 0
    matched: int = Field(default=0, description="金额一致的凭证组数")
    conflicts: int = 0
    pending: int = 0
    unmatched: int = 0
    total_pages: int = 0
    processed_pages: int = 0
    error_message: Optional[str] = None
    result_url: Optional[str] = None


class OCRResult(BaseModel):
    """OCR结果"""
    file_name: str
    page_count: int
    text_preview: str
    processing_time: float


class ComparisonResult(BaseModel):
    """比对结果"""
    voucher_file: str
    reference_file: str
    similarity: float
    match_status: str


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_used: Optional[float] = None
    version: str = "1.0.0"


# ============================================
# 任务管理器
# ============================================

class TaskManager:
    """任务管理器"""
    
    def __init__(self, data_dir: str = "/data"):
        self.data_dir = Path(data_dir)
        self.tasks: Dict[str, TaskInfo] = {}
        self.task_data: Dict[str, Dict] = {}
        self.ocr_lock = asyncio.Lock()
        
        # 创建必要的目录
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "results").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "temp").mkdir(parents=True, exist_ok=True)
    
    def create_task(self, config: TaskCreateRequest) -> str:
        """创建新任务"""
        task_id = str(uuid.uuid4())[:8]
        
        task_info = TaskInfo(
            task_id=task_id,
            status=TaskStatus.PENDING,
            created_at=datetime.now().isoformat()
        )
        
        self.tasks[task_id] = task_info
        self.task_data[task_id] = {
            'config': dict(config),
            'voucher_files': [],
            'reference_files': [],
            'uploading': False,
        }
        
        # 创建任务目录
        task_dir = self.data_dir / "uploads" / task_id
        (task_dir / "vouchers").mkdir(parents=True, exist_ok=True)
        (task_dir / "references").mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created task: {task_id}")
        return task_id
    
    def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """获取任务信息"""
        return self.tasks.get(task_id)
    
    def update_task(self, task_id: str, **kwargs):
        """更新任务状态"""
        if task_id in self.tasks:
            task = self.tasks[task_id]
            for key, value in kwargs.items():
                if hasattr(task, key):
                    setattr(task, key, value)
    
    def add_file(self, task_id: str, file_type: str, file_path: str):
        """添加文件到任务"""
        if task_id in self.task_data:
            key = f"{file_type}_files"
            if key in self.task_data[task_id]:
                self.task_data[task_id][key].append(file_path)
    
    def get_task_dir(self, task_id: str) -> Path:
        """获取任务目录"""
        return self.data_dir / "uploads" / task_id
    
    def get_result_dir(self, task_id: str) -> Path:
        """获取结果目录"""
        result_dir = self.data_dir / "results" / task_id
        result_dir.mkdir(parents=True, exist_ok=True)
        return result_dir


# 全局任务管理器
task_manager = TaskManager(os.environ.get("OCR_DATA_DIR", "/data"))


# ============================================
# FastAPI应用
# ============================================

app = FastAPI(
    title="PDF OCR处理服务",
    description="智能PDF OCR识别与文档比对API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# API端点
# ============================================

@app.get("/", tags=["General"])
async def root():
    """根路径"""
    return {
        "service": "PDF OCR处理服务",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """健康检查"""
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        gpu_available = False  # RapidOCR 可在未安装 PyTorch 时运行
    gpu_name = None
    gpu_memory_used = None
    
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
    
    return HealthResponse(
        status="healthy",
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory_used=gpu_memory_used
    )


@app.post("/tasks", response_model=TaskInfo, tags=["Tasks"])
async def create_task(config: TaskCreateRequest = None):
    """创建OCR处理任务"""
    if config is None:
        config = TaskCreateRequest()
    
    task_id = task_manager.create_task(config)
    return task_manager.get_task(task_id)


@app.get("/tasks/{task_id}", response_model=TaskInfo, tags=["Tasks"])
async def get_task(task_id: str):
    """获取任务状态"""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task


async def _upload_files(task_id: str, file_type: str, files: List[UploadFile]):
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.status != TaskStatus.PENDING:
        raise HTTPException(status_code=400, detail="任务已开始处理，无法上传文件")

    data = task_manager.task_data[task_id]
    if data['uploading']:
        raise HTTPException(status_code=409, detail="文件上传中，请稍后重试")
    folder = task_manager.get_task_dir(task_id) / (file_type + 's')
    names = {path.name.casefold() for path in folder.iterdir()}
    for file in files:
        name = file.filename or ''
        if (not name.lower().endswith('.pdf') or any(c in name for c in '/\\:\x00')
                or name.lower() == '.pdf'):
            raise HTTPException(status_code=400, detail="请上传文件名有效的 PDF 文件")
        if name.casefold() in names:
            raise HTTPException(status_code=409, detail="同类资料中有重名文件，请先重命名")
        names.add(name.casefold())

    data['uploading'] = True
    uploaded = []
    try:
        for file in files:
            file_path = folder / file.filename
            with file_path.open('xb') as target:
                uploaded.append(file_path)
                await asyncio.to_thread(shutil.copyfileobj, file.file, target)
    except OSError as exc:
        for path in uploaded:
            path.unlink(missing_ok=True)
        if isinstance(exc, FileExistsError):
            raise HTTPException(status_code=409, detail="文件已存在，请先重命名") from exc
        raise HTTPException(status_code=500, detail="上传失败，请重试") from exc
    finally:
        data['uploading'] = False

    for path in uploaded:
        task_manager.add_file(task_id, file_type, str(path))
    task.total_files = len(data['voucher_files']) + len(data['reference_files'])
    return {"uploaded": [path.name for path in uploaded], "count": len(uploaded)}


@app.post("/tasks/{task_id}/vouchers", tags=["Files"])
async def upload_voucher(task_id: str, files: List[UploadFile] = File(...)):
    """上传凭证文件"""
    return await _upload_files(task_id, "voucher", files)


@app.post("/tasks/{task_id}/references", tags=["Files"])
async def upload_reference(task_id: str, files: List[UploadFile] = File(...)):
    """上传参照资料文件"""
    return await _upload_files(task_id, "reference", files)


@app.post("/tasks/{task_id}/start", response_model=TaskInfo, tags=["Tasks"])
async def start_task(task_id: str, background_tasks: BackgroundTasks):
    """开始处理任务"""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    if task.status != TaskStatus.PENDING:
        raise HTTPException(status_code=400, detail="任务已开始或已完成")
    
    # 检查是否有文件
    task_data = task_manager.task_data[task_id]
    if task_data['uploading']:
        raise HTTPException(status_code=409, detail="请等待文件上传完成")
    if not task_data['voucher_files'] or not task_data['reference_files']:
        raise HTTPException(status_code=400, detail="凭证和参照资料各需至少一个 PDF 文件")
    
    # 更新状态并启动后台任务
    task_manager.update_task(
        task_id,
        status=TaskStatus.PROCESSING,
        started_at=datetime.now().isoformat()
    )
    
    background_tasks.add_task(process_task, task_id)
    
    return task_manager.get_task(task_id)


@app.post("/tasks/{task_id}/cancel", response_model=TaskInfo, tags=["Tasks"])
async def cancel_task(task_id: str):
    """取消任务"""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    if task.status not in (TaskStatus.PENDING, TaskStatus.PROCESSING):
        raise HTTPException(status_code=400, detail="任务已完成，无法取消")
    
    task_manager.update_task(task_id, status=TaskStatus.CANCELLED, completed_at=datetime.now().isoformat())
    
    return task_manager.get_task(task_id)


@app.get("/tasks/{task_id}/results", tags=["Results"])
async def get_results(task_id: str):
    """获取处理结果"""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    if not task.result_url:
        raise HTTPException(status_code=400, detail="暂无可用结果")
    
    result_dir = task_manager.get_result_dir(task_id)
    
    files = []
    for name, path in _result_files(result_dir).items():
        files.append({
            "name": name,
            "size": path.stat().st_size,
            "download_url": f"/tasks/{task_id}/download/{quote(name)}"
        })
    
    return {"files": files}


def _result_files(directory: Path):
    """和列表共用相同的结果清单，仅暴露工作簿与生成的可搜索 PDF。"""
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink():
            continue
        if path.is_file() and path.suffix.lower() == '.xlsx':
            files[path.name] = path
        elif path.is_dir() and path.name in ('凭证_可搜索', '参照资料_可搜索'):
            for pdf in sorted(path.iterdir()):
                if not pdf.is_symlink() and pdf.is_file() and pdf.suffix.lower() == '.pdf':
                    files[pdf.relative_to(directory).as_posix()] = pdf
    return files


@app.get("/tasks/{task_id}/download/{filename:path}", tags=["Results"])
async def download_result(task_id: str, filename: str):
    """下载结果文件"""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    file_path = _result_files(task_manager.get_result_dir(task_id)).get(filename)
    if not task.result_url or file_path is None:
        raise HTTPException(status_code=404, detail="文件不存在")
    
    return FileResponse(
        file_path,
        filename=file_path.name,
        media_type='application/octet-stream'
    )


# ============================================
# 后台任务处理
# ============================================

async def process_task(task_id: str):
    """后台处理任务"""
    try:
        from run_ocr import run_ocr_pipeline_with_callback
        
        task_data = task_manager.task_data[task_id]
        task_dir = task_manager.get_task_dir(task_id)
        result_dir = task_manager.get_result_dir(task_id)
        
        def progress_callback(msg_type, **kwargs):
            task = task_manager.get_task(task_id)
            if task.status == TaskStatus.CANCELLED:
                raise InterruptedError("任务已取消")
            
            if msg_type == 'progress':
                task_manager.update_task(task_id, progress=kwargs.get('value', 0))

        # 模型串行运行以限制显存占用，状态查询和取消请求仍可响应。
        config = task_data['config']
        engine = config['engine'].value
        task = task_manager.get_task(task_id)
        async with task_manager.ocr_lock:
            if task.status == TaskStatus.CANCELLED:
                raise InterruptedError
            stats = await asyncio.to_thread(
                run_ocr_pipeline_with_callback,
                str(task_dir / "vouchers"),
                str(task_dir / "references"),
                str(result_dir),
                progress_callback,
                engine='deepseek' if engine == 'deepseek-ocr2' else engine,
                dpi=config['dpi'],
            )
        if task.status == TaskStatus.CANCELLED or stats.get('status') == 'cancelled':
            raise InterruptedError

        # 错误详情可能包含服务端路径，仅在本地记录。
        status = {'success': TaskStatus.COMPLETED, 'partial': TaskStatus.PARTIAL}.get(
            stats.get('status'), TaskStatus.FAILED
        )
        error_message = None
        if status != TaskStatus.COMPLETED:
            error_message = {
                'partial': '部分文件处理失败，请核对文件清单',
                'no_files': '凭证和参照资料各需至少一个 PDF 文件',
            }.get(stats.get('status'), '处理失败，请检查输入文件或联系管理员')
            logger.warning("Task %s: %s", task_id, stats.get('errors', []))

        report = stats.get('report_path')
        has_report = bool(report and Path(report).is_file())
        pages = stats.get('voucher_pages', 0) + stats.get('reference_pages', 0)
        task_manager.update_task(
            task_id,
            status=status,
            completed_at=datetime.now().isoformat(),
            progress=100.0 if status == TaskStatus.COMPLETED else task.progress,
            processed_files=stats.get('successful_files', 0),
            failed_files=stats.get('failed_files', 0),
            total_pages=pages,
            processed_pages=pages,
            matched=stats.get('matched', 0),
            conflicts=stats.get('conflicts', 0),
            pending=stats.get('pending', 0),
            unmatched=stats.get('unmatched', 0),
            error_message=error_message,
            result_url=f"/tasks/{task_id}/results" if has_report else None,
        )
        logger.info("Task %s: %s", task_id, status.value)

    except InterruptedError:
        task_manager.update_task(
            task_id,
            status=TaskStatus.CANCELLED,
            completed_at=datetime.now().isoformat()
        )
        logger.info(f"Task {task_id} cancelled")
        
    except Exception:
        if task_manager.get_task(task_id).status == TaskStatus.CANCELLED:
            return
        task_manager.update_task(
            task_id,
            status=TaskStatus.FAILED,
            completed_at=datetime.now().isoformat(),
            error_message="处理失败，请检查输入文件或联系管理员"
        )
        logger.exception("Task %s failed", task_id)


# ============================================
# 启动服务
# ============================================

def main():
    """启动API服务"""
    print("=" * 60)
    print("PDF OCR处理服务")
    print("=" * 60)
    print("API文档: http://localhost:8000/docs")
    print("=" * 60)
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1  # GPU模型需要单Worker
    )


if __name__ == "__main__":
    main()
