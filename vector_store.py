"""
ChromaDB 向量存储模块
负责 Embedding 向量化与持久化存储，确保跨次会话检索一致性
"""

import logging
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain.schema import Document

import config

logger = logging.getLogger(__name__)


class VectorStore:
    """
    封装 ChromaDB 操作：初始化、添加文档、检索
    """

    def __init__(self, embedding_function=None):
        """
        Args:
            embedding_function: LangChain Embeddings 实例，
                               默认使用 bge-m3 模型
        """
        self.embedding_function = embedding_function
        self.client = chromadb.PersistentClient(
            path=str(config.CHROMA_DB_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._get_or_create_collection()
        logger.info(f"ChromaDB 初始化完成，集合：{config.CHROMA_COLLECTION_NAME}")

    def _get_or_create_collection(self):
        """获取或创建 ChromaDB 集合"""
        try:
            collection = self.client.get_collection(config.CHROMA_COLLECTION_NAME)
            logger.info(f"加载已有集合，当前文档数：{collection.count()}")
            return collection
        except Exception:
            collection = self.client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},  # 余弦相似度
            )
            logger.info("创建新集合")
            return collection

    def add_documents(self, chunks: List[Document]) -> int:
        """
        将文档块向量化并写入 ChromaDB

        Returns:
            新增的文档块数量
        """
        if not chunks:
            return 0

        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"chunk_{chunk.metadata.get('chunk_id', i)}" for i, chunk in enumerate(chunks)]

        # 使用 bge-m3 生成 Embedding
        if self.embedding_function:
            embeddings = self.embedding_function.embed_documents(texts)
        else:
            raise RuntimeError("Embedding 模型未初始化")

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

        logger.info(f"已添加 {len(chunks)} 个文档块到向量数据库")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
    ) -> List[Document]:
        """
        语义检索：将查询向量化，返回 top-K 最相关文档块

        Args:
            query: 用户问题
            top_k: 返回的文档块数量

        Returns:
            按相似度降序排列的文档块列表
        """
        if self.embedding_function is None:
            raise RuntimeError("Embedding 模型未初始化")

        query_embedding = self.embedding_function.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        if results and results["documents"] and results["documents"][0]:
            for i, text in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0.0
                doc = Document(
                    page_content=text,
                    metadata={
                        **metadata,
                        "score": round(1 - distance, 4),  # 余弦距离 → 相似度
                    },
                )
                documents.append(doc)

        logger.info(f"检索完成：query='{query[:50]}...' → 返回 {len(documents)} 个结果")
        return documents

    def get_document_count(self) -> int:
        """获取知识库中的文档块总数"""
        return self.collection.count()

    def clear(self):
        """清空知识库（谨慎使用）"""
        count = self.collection.count()
        self.client.delete_collection(config.CHROMA_COLLECTION_NAME)
        self.collection = self.client.create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"知识库已清空，删除了 {count} 个文档块")
