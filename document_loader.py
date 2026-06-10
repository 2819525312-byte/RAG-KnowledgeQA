"""
文档加载与智能分块模块
支持 PDF / Word / TXT / Markdown，使用 LangChain 递归分块
"""

import os
import logging
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

import config

logger = logging.getLogger(__name__)


def load_single_document(file_path: str) -> List[Document]:
    """根据文件类型选择对应加载器，加载单个文档"""
    ext = Path(file_path).suffix.lower()

    loader_map = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
    }

    if ext not in loader_map:
        raise ValueError(f"不支持的文件类型：{ext}。支持的类型：{config.SUPPORTED_EXTENSIONS}")

    loader_class = loader_map[ext]
    loader = loader_class(file_path, encoding="utf-8") if ext in (".txt", ".md") else loader_class(file_path)

    try:
        documents = loader.load()
        logger.info(f"成功加载文档：{file_path}，共 {len(documents)} 页/段")
        return documents
    except Exception as e:
        logger.error(f"加载文档失败：{file_path}，错误：{e}")
        raise


def load_documents(file_paths: List[str]) -> List[Document]:
    """批量加载文档"""
    all_docs = []
    for fp in file_paths:
        if os.path.isfile(fp):
            all_docs.extend(load_single_document(fp))
    logger.info(f"共加载 {len(file_paths)} 个文件，{len(all_docs)} 个文档单元")
    return all_docs


def split_documents(
    documents: List[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[Document]:
    """
    使用递归字符分割器对文档进行分块
    - chunk_size=512：单块最大 512 字符
    - overlap=50：块间重叠 50 字符，保证语义连贯
    """
    text_splitter = RecursiveCharacterTextSplitter(
        separators=config.CHUNK_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.split_documents(documents)
    logger.info(f"文档分块完成：{len(documents)} 个文档 → {len(chunks)} 个块 "
                 f"(chunk_size={chunk_size}, overlap={chunk_overlap})")

    # 为每个块添加元数据
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        if "source" not in chunk.metadata:
            chunk.metadata["source"] = "unknown"

    return chunks


def process_documents(file_paths: List[str]) -> List[Document]:
    """一站式文档处理：加载 → 分块"""
    raw_docs = load_documents(file_paths)
    if not raw_docs:
        logger.warning("没有加载到任何文档内容")
        return []
    chunks = split_documents(raw_docs)
    return chunks
