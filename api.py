"""
FastAPI 后端接口 —— RESTful API
提供文档管理、问答、系统状态三个模块
"""

import os
import tempfile
import logging
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_engine import RAGEngine
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api")

# ========== 全局 RAG 引擎实例 ==========
rag_engine: RAGEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化 RAG 引擎"""
    global rag_engine
    logger.info("正在初始化 RAG 引擎...")
    rag_engine = RAGEngine()
    logger.info("RAG 引擎就绪")
    yield
    logger.info("应用关闭")


app = FastAPI(
    title="RAG 本地知识库智能问答系统",
    description="基于检索增强生成（RAG）架构的私有知识库问答系统 — FastAPI 后端",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 请求/响应模型 ==========

class QuestionRequest(BaseModel):
    question: str
    top_k: int = config.TOP_K_RETRIEVAL


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list
    has_answer: bool


class StatsResponse(BaseModel):
    total_chunks: int
    embedding_model: str
    llm_model: str
    temperature: float
    chunk_size: int
    chunk_overlap: int


class IngestResponse(BaseModel):
    success: bool
    message: str
    chunks_added: int


# ========== API 路由 ==========

@app.get("/health")
def health_check():
    """健康检查"""
    llm_ok = rag_engine.llm.health_check() if rag_engine else False
    return {
        "status": "ok",
        "llm_available": llm_ok,
        "docs_in_kb": rag_engine.vector_store.get_document_count() if rag_engine else 0,
    }


@app.get("/stats", response_model=StatsResponse)
def get_stats():
    """获取知识库统计信息"""
    return rag_engine.get_stats()


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: List[UploadFile] = File(...)):
    """
    上传文档到知识库
    支持 PDF / Word / TXT / Markdown
    """
    if not files:
        raise HTTPException(status_code=400, detail="请上传至少一个文件")

    temp_dir = tempfile.mkdtemp(prefix="rag_upload_")
    saved_paths = []

    try:
        for file in files:
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in config.SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件类型：{ext}。支持：{config.SUPPORTED_EXTENSIONS}",
                )

            file_path = os.path.join(temp_dir, file.filename)
            content = await file.read()
            with open(file_path, "wb") as f:
                f.write(content)
            saved_paths.append(file_path)
            logger.info(f"接收文件：{file.filename} ({len(content)} bytes)")

        # 导入知识库
        count = rag_engine.ingest(saved_paths)

        return IngestResponse(
            success=True,
            message=f"成功导入 {len(saved_paths)} 个文件，{count} 个文本块",
            chunks_added=count,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("文档导入失败")
        raise HTTPException(status_code=500, detail=f"文档处理失败：{str(e)}")
    finally:
        # 清理临时文件
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/qa", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    """
    RAG 问答接口
    提交问题，返回基于知识库文档的答案
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        result = rag_engine.query(req.question, top_k=req.top_k)
        return AnswerResponse(**result)
    except Exception as e:
        logger.exception("问答处理失败")
        raise HTTPException(status_code=500, detail=f"问答处理失败：{str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
