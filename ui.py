"""
Gradio 前端交互页面
提供文档上传、知识库问答、状态查看三个 Tab 页
"""

import logging
import gradio as gr

from rag_engine import RAGEngine
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ui")

# ========== 初始化 RAG 引擎 ==========
rag_engine = RAGEngine()


# ========== 回调函数 ==========

def ingest_files(files):
    """处理文档上传"""
    if not files:
        return "❌ 请选择要上传的文件"

    file_paths = [f.name for f in files]
    try:
        count = rag_engine.ingest(file_paths)
        return f"✅ 成功导入 {len(files)} 个文件，共 {count} 个文本块已加入知识库"
    except Exception as e:
        return f"❌ 导入失败：{str(e)}"


def ask_question(question, history):
    """RAG 问答（带对话历史）"""
    if not question.strip():
        return history

    result = rag_engine.query(question)

    # 构建回答气泡
    answer_text = result["answer"]
    if result.get("sources"):
        source_info = "\n\n---\n📂 **检索到的文档来源**：\n"
        for i, src in enumerate(result["sources"][:3], 1):
            source_info += f"\n- [{i}] {src['source']}（相关度：{src['score']:.2%}）"
        answer_text += source_info

    history.append((question, answer_text))
    return history


def clear_knowledge_base():
    """清空知识库"""
    try:
        count = rag_engine.vector_store.get_document_count()
        rag_engine.vector_store.clear()
        return f"✅ 知识库已清空（共删除 {count} 个文本块）"
    except Exception as e:
        return f"❌ 清空失败：{str(e)}"


def show_stats():
    """显示知识库统计"""
    stats = rag_engine.get_stats()
    return (
        f"📊 **知识库统计**\n\n"
        f"- 文档块总数：**{stats['total_chunks']}**\n"
        f"- Embedding 模型：`{stats['embedding_model']}`\n"
        f"- 大语言模型：`{stats['llm_model']}`\n"
        f"- 生成温度：`{stats['temperature']}`（低温度减少幻觉）\n"
        f"- 分块大小：`{stats['chunk_size']}` 字符\n"
        f"- 块间重叠：`{stats['chunk_overlap']}` 字符\n"
    )


# ========== 构建 Gradio 界面 ==========

def create_ui():
    """创建 Gradio Blocks 界面"""
    with gr.Blocks(
        title="RAG 本地知识库智能问答系统",
        theme=gr.themes.Soft(),
        css="""
        .chatbot { min-height: 400px; }
        .upload-area { border: 2px dashed #ccc; border-radius: 8px; padding: 20px; }
        """
    ) as demo:
        gr.Markdown(
            """
            # 📚 RAG 本地知识库智能问答系统
            **基于检索增强生成（RAG）架构** — 上传 PDF / Word 文档，用中文进行对话式问答
            """
        )

        with gr.Tabs():
            # ====== Tab 1: 文档上传 ======
            with gr.TabItem("📤 文档上传"):
                with gr.Row():
                    with gr.Column(scale=2):
                        file_input = gr.File(
                            label="选择文件（PDF / Word / TXT / Markdown）",
                            file_types=[".pdf", ".docx", ".txt", ".md"],
                            file_count="multiple",
                            elem_classes="upload-area",
                        )
                        upload_btn = gr.Button("🚀 导入知识库", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        upload_status = gr.Textbox(
                            label="导入状态",
                            placeholder="选择文件后点击导入...",
                            lines=5,
                            interactive=False,
                        )

                upload_btn.click(
                    fn=ingest_files,
                    inputs=[file_input],
                    outputs=[upload_status],
                )

                gr.Markdown(
                    """
                    ### 📋 使用说明
                    1. 上传您的 PDF、Word、TXT 或 Markdown 文件
                    2. 点击「导入知识库」按钮，系统自动完成文档解析、分块、向量化
                    3. 切换到「💬 智能问答」标签页开始提问
                    """
                )

            # ====== Tab 2: 智能问答 ======
            with gr.TabItem("💬 智能问答"):
                chatbot = gr.Chatbot(
                    label="对话记录",
                    elem_classes="chatbot",
                    height=500,
                    show_copy_button=True,
                )
                with gr.Row():
                    question_input = gr.Textbox(
                        label="输入您的问题",
                        placeholder="例如：这份文档主要讲了什么？核心观点有哪些？",
                        scale=4,
                        lines=2,
                    )
                    with gr.Column(scale=1):
                        ask_btn = gr.Button("🔍 提问", variant="primary", size="lg")
                        clear_chat_btn = gr.Button("🗑️ 清空对话", size="sm")

                ask_btn.click(
                    fn=ask_question,
                    inputs=[question_input, chatbot],
                    outputs=[chatbot],
                ).then(
                    fn=lambda: "",
                    outputs=[question_input],
                )

                question_input.submit(
                    fn=ask_question,
                    inputs=[question_input, chatbot],
                    outputs=[chatbot],
                ).then(
                    fn=lambda: "",
                    outputs=[question_input],
                )

                clear_chat_btn.click(
                    fn=lambda: [],
                    outputs=[chatbot],
                )

            # ====== Tab 3: 系统状态 ======
            with gr.TabItem("📊 系统状态"):
                stats_btn = gr.Button("🔄 刷新状态", variant="secondary")
                stats_output = gr.Markdown("点击按钮查看当前知识库状态")

                stats_btn.click(
                    fn=show_stats,
                    outputs=[stats_output],
                )

                with gr.Row():
                    clear_kb_btn = gr.Button("⚠️ 清空知识库", variant="stop", size="sm")
                    clear_kb_status = gr.Textbox(label="操作结果", interactive=False)

                clear_kb_btn.click(
                    fn=clear_knowledge_base,
                    outputs=[clear_kb_status],
                )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name=config.API_HOST,
        server_port=config.GRADIO_PORT,
        share=False,  # 设为 True 可生成公网链接
    )
