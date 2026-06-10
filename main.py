"""
RAG 本地知识库智能问答系统 — 启动入口
支持三种模式：
  1. python main.py api       → 启动 FastAPI 后端
  2. python main.py ui        → 启动 Gradio 前端
  3. python main.py           → 同时启动 API + UI
"""

import sys
import threading
import logging

import uvicorn

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def run_api():
    """启动 FastAPI 服务"""
    logger.info(f"FastAPI 服务启动 → http://{config.API_HOST}:{config.API_PORT}")
    logger.info(f"API 文档 → http://{config.API_HOST}:{config.API_PORT}/docs")
    uvicorn.run(
        "api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
    )


def run_ui():
    """启动 Gradio 界面"""
    from ui import create_ui
    logger.info(f"Gradio 界面启动 → http://{config.API_HOST}:{config.GRADIO_PORT}")
    demo = create_ui()
    demo.launch(
        server_name=config.API_HOST,
        server_port=config.GRADIO_PORT,
        share=False,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    else:
        mode = "all"

    if mode == "api":
        run_api()
    elif mode == "ui":
        run_ui()
    elif mode == "all":
        logger.info("同时启动 FastAPI 和 Gradio...")
        api_thread = threading.Thread(target=run_api, daemon=True)
        api_thread.start()
        run_ui()
    else:
        print(f"用法：python main.py [api|ui|all]")
        print(f"  api  - 仅启动 FastAPI 后端（端口 {config.API_PORT}）")
        print(f"  ui   - 仅启动 Gradio 前端（端口 {config.GRADIO_PORT}）")
        print(f"  all  - 同时启动 API + UI（默认）")
        sys.exit(1)
