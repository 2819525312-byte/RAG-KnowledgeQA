"""
RAG 核心检索引擎 —— 串联 文档加载 → 向量检索 → LLM 生成 全流程
"""

import logging
from typing import List, Optional

from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain.schema import Document

from document_loader import process_documents
from vector_store import VectorStore
from llm_handler import LLMHandler
from prompt_templates import (
    SYSTEM_PROMPT,
    QA_PROMPT_TEMPLATE,
    NO_CONTEXT_ANSWER,
    CITATION_TEMPLATE,
)
import config

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    RAG 知识库问答引擎
    用法：
        engine = RAGEngine()
        engine.ingest(["doc1.pdf", "doc2.docx"])   # 上传文档
        answer = engine.query("文档讲了什么？")      # 提问
    """

    def __init__(self):
        # 初始化 Embedding 模型（bge-m3）
        logger.info(f"加载 Embedding 模型：{config.EMBEDDING_MODEL_NAME}")
        self.embedding_function = HuggingFaceBgeEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": config.EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True},  # 归一化，提升余弦相似度精度
        )

        # 初始化向量存储
        self.vector_store = VectorStore(embedding_function=self.embedding_function)

        # 初始化 LLM 处理器
        self.llm = LLMHandler()

        logger.info("RAG 引擎初始化完成")

    def ingest(self, file_paths: List[str]) -> int:
        """
        文档导入流程：加载 → 分块 → 向量化 → 存储

        Args:
            file_paths: 文档路径列表

        Returns:
            成功处理的文档块数量
        """
        logger.info(f"开始导入 {len(file_paths)} 个文档...")

        # 1. 加载并分块
        chunks = process_documents(file_paths)
        if not chunks:
            logger.warning("没有成功处理任何文档")
            return 0

        # 2. 向量化并写入 ChromaDB
        count = self.vector_store.add_documents(chunks)

        logger.info(f"文档导入完成，共 {count} 个文本块")
        return count

    def search(self, query: str, top_k: int = config.TOP_K_RETRIEVAL) -> List[Document]:
        """
        仅检索，不生成回答（用于调试）
        """
        return self.vector_store.search(query, top_k=top_k)

    def query(self, question: str, top_k: int = config.TOP_K_RETRIEVAL) -> dict:
        """
        RAG 问答：检索 → 构建提示词 → LLM 生成

        Args:
            question: 用户问题
            top_k: 检索文档块数量

        Returns:
            {
                "question": str,
                "answer": str,
                "sources": List[dict],   # 检索到的文档块
                "has_answer": bool,
            }
        """
        # 1. 向量检索
        retrieved_docs = self.vector_store.search(question, top_k=top_k)

        # 2. 构建上下文
        if not retrieved_docs or all(d.metadata.get("score", 0) < 0.3 for d in retrieved_docs):
            # 没有找到相关内容
            return {
                "question": question,
                "answer": NO_CONTEXT_ANSWER,
                "sources": [],
                "has_answer": False,
            }

        # 3. 格式化上下文
        context_parts = []
        references = []
        for i, doc in enumerate(retrieved_docs, 1):
            score = doc.metadata.get("score", 0)
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[片段 {i}] (来源: {source}, 相关度: {score:.2%})\n{doc.page_content}")
            references.append(f"[{i}] {source} (相关度: {score:.2%})")

        context = "\n\n---\n\n".join(context_parts)

        # 4. 构建 Prompt
        user_prompt = QA_PROMPT_TEMPLATE.format(context=context, question=question)

        # 5. 调用 LLM 生成回答
        raw_answer = self.llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_message=user_prompt,
            stream=False,
        )

        # 6. 附加引用信息
        full_answer = raw_answer + CITATION_TEMPLATE.format(
            references="\n".join(references)
        )

        return {
            "question": question,
            "answer": full_answer,
            "sources": [
                {
                    "content": doc.page_content[:200] + "...",
                    "source": doc.metadata.get("source", "unknown"),
                    "score": doc.metadata.get("score", 0),
                }
                for doc in retrieved_docs
            ],
            "has_answer": True,
        }

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        return {
            "total_chunks": self.vector_store.get_document_count(),
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "llm_model": config.LLM_MODEL_NAME,
            "temperature": config.TEMPERATURE,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
        }
