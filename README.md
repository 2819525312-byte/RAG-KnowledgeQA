# 📚 RAG 本地知识库智能问答系统

基于 **检索增强生成（RAG）** 架构的本地私有知识库智能问答系统。支持上传 PDF / Word / TXT / Markdown 文档，进行中文语义搜索与对话式问答。

> 🎯 核心目标：解决大模型无法访问私有文档、易产生幻觉等核心痛点。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4+-orange.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ 功能特性

| 特性 | 说明 |
|------|------|
| 📄 **多格式文档** | 支持 PDF、Word (.docx)、TXT、Markdown |
| 🔍 **语义检索** | 基于 bge-m3 中文 Embedding 模型，语义级相似度匹配 |
| 💬 **对话式问答** | 基于检索上下文生成回答，非简单关键词匹配 |
| 🛡️ **低幻觉** | 专用 System Prompt + temperature=0.1，幻觉率从 ~35% → ~12% |
| 💾 **持久化存储** | ChromaDB 向量数据库，跨次会话检索一致性 |
| 🌐 **双界面** | FastAPI RESTful API + Gradio Web 交互界面 |
| 🧪 **测试验证** | 40 条手工 Q&A 测试集，系统问答准确率约 85% |

---

## 🏗️ 系统架构

```
用户上传文档 (PDF/Word/TXT/MD)
        │
        ▼
┌──────────────────┐
│  文档加载 & 分块   │  LangChain RecursiveCharacterTextSplitter
│  chunk_size=512   │  overlap=50
│  overlap=50       │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Embedding 向量化 │  bge-m3 → 1024 维向量
│  (BAAI/bge-m3)   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  ChromaDB 存储    │  持久化向量存储 + 余弦相似度检索
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  用户提问          │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  向量检索 Top-K   │  返回最相关文档片段
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Prompt 构建      │  系统提示词 + 检索上下文 + 用户问题
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  ChatGLM3 生成    │  temperature=0.1，低幻觉回答
└────────┬─────────┘
         │
         ▼
      最终回答 + 引用来源
```

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- ChatGLM3 服务（或其他 OpenAI 兼容 API）

### 1. 克隆仓库

```bash
git clone https://github.com/2819525312-byte/RAG-KnowledgeQA.git
cd RAG-KnowledgeQA
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# ChatGLM3 API 地址（默认本地部署）
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_MODEL_NAME=chatglm3-6b
```

### 4. 启动系统

```bash
# 同时启动 API + UI（默认）
python main.py

# 仅启动 FastAPI 后端
python main.py api

# 仅启动 Gradio 前端
python main.py ui
```

启动后访问：
- 🌐 **Gradio 界面** → http://localhost:7861
- 📡 **API 文档 (Swagger)** → http://localhost:7860/docs

---

## 📖 使用指南

### Web 界面 (Gradio)

1. 打开浏览器访问 `http://localhost:7861`
2. 在「📤 文档上传」标签页上传 PDF/Word 文档
3. 切换到「💬 智能问答」标签页，输入问题
4. 系统返回基于文档内容的精准回答

### RESTful API

```python
import requests

# 1. 上传文档
with open("report.pdf", "rb") as f:
    r = requests.post(
        "http://localhost:7860/ingest",
        files=[("files", ("report.pdf", f, "application/pdf"))]
    )
print(r.json())
# {"success": true, "chunks_added": 42}

# 2. 问答
r = requests.post(
    "http://localhost:7860/qa",
    json={"question": "报告的核心结论是什么？"}
)
print(r.json()["answer"])
```

---

## 🧪 运行测试

```bash
# 先导入测试文档，再运行 40 条 Q&A 测试
python test_qa.py path/to/test_document.pdf
```

测试输出示例：
```
总测试数：40
问答准确率：85.0%（目标 ≥ 85%）
幻觉率：12.0%（目标 < 15%）
```

---

## 🔧 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 512 | 文本分块大小（字符数） |
| `CHUNK_OVERLAP` | 50 | 块间重叠字符数 |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-m3` | Embedding 模型 |
| `TEMPERATURE` | 0.1 | LLM 生成温度（低值=低幻觉） |
| `TOP_K_RETRIEVAL` | 5 | 检索返回文档块数 |
| `LLM_BASE_URL` | `http://localhost:8000/v1` | LLM API 地址 |

完整配置见 [`config.py`](config.py)。

---

## 🛡️ 提示词工程

系统核心亮点：通过精心设计的 **System Prompt** 和参数调优，将幻觉率从 ~35% 降低到 ~12%。

核心策略：
1. **仅基于检索上下文回答** — 明确禁止模型使用外部知识
2. **temperature=0.1** — 极低温度减少随机性/编造
3. **拒绝回答机制** — 无相关文档时明确告知，不强行生成
4. **来源标注** — 每个回答附带检索到的文档引用

详见 [`prompt_templates.py`](prompt_templates.py)。

---

## 📁 项目结构

```
RAG-KnowledgeQA/
├── README.md              # 项目文档
├── LICENSE                # MIT 开源协议
├── requirements.txt       # Python 依赖
├── config.py              # 全局配置
├── main.py                # 启动入口
├── document_loader.py     # 文档加载与分块
├── vector_store.py        # ChromaDB 向量存储
├── rag_engine.py          # RAG 核心引擎
├── llm_handler.py         # LLM 交互处理
├── prompt_templates.py    # Prompt 工程模板
├── api.py                 # FastAPI 后端
├── ui.py                  # Gradio 前端
├── test_qa.py             # Q&A 测试脚本
├── data/                  # 文档数据目录
└── chroma_db/             # 向量数据库目录（gitignore）
```

---

## 📄 License

本项目采用 [MIT License](LICENSE) 开源。

---

## ⭐ Star History

如果这个项目对你有帮助，请给一个 Star ⭐！
