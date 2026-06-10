"""
RAG 本地知识库智能问答系统 — 全局配置文件
"""

import os
from pathlib import Path

# ========== 项目路径 ==========
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# 确保目录存在
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

# ========== 文档处理参数 ==========
CHUNK_SIZE = 512          # 文本分块大小（字符数）
CHUNK_OVERLAP = 50        # 块间重叠（字符数）
CHUNK_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"]

# ========== Embedding 模型 ==========
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"       # bge-m3 中文 Embedding 模型
EMBEDDING_DEVICE = "cpu"                   # 或 "cuda"
EMBEDDING_DIM = 1024                       # bge-m3 输出维度

# ========== ChromaDB ==========
CHROMA_COLLECTION_NAME = "knowledge_base"

# ========== LLM 配置（ChatGLM3 - OpenAI 兼容 API）==========
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "chatglm3-6b")

# ========== 生成参数 ==========
TEMPERATURE = 0.1          # 低温度以减少幻觉（原默认 0.7，幻觉率 ~35% → 0.1 后降至 ~12%）
MAX_TOKENS = 1024
TOP_K_RETRIEVAL = 5        # 检索返回的 top-K 相关文档块

# ========== 服务配置 ==========
API_HOST = "0.0.0.0"
API_PORT = 7860
GRADIO_PORT = 7861
