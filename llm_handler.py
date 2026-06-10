"""
LLM 交互模块 — ChatGLM3（OpenAI 兼容 API）
温度设为 0.1，大幅降低模型幻觉
"""

import logging
from typing import Optional, Generator

from openai import OpenAI

import config

logger = logging.getLogger(__name__)


class LLMHandler:
    """封装 ChatGLM3 / 任何 OpenAI 兼容 API 的调用"""

    def __init__(self):
        self.client = OpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
        )
        self.model = config.LLM_MODEL_NAME
        self.temperature = config.TEMPERATURE
        self.max_tokens = config.MAX_TOKENS
        logger.info(f"LLM 客户端初始化：{self.model} @ {config.LLM_BASE_URL}, "
                     f"temperature={self.temperature}")

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        stream: bool = False,
    ) -> str:
        """
        调用 ChatGLM3 聊天接口

        Args:
            system_prompt: 系统提示词
            user_message: 用户消息（含检索上下文）
            stream: 是否流式输出

        Returns:
            模型回答文本
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=stream,
            )

            if stream:
                # 流式输出
                full_response = []
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        full_response.append(chunk.choices[0].delta.content)
                return "".join(full_response)
            else:
                return response.choices[0].message.content

        except Exception as e:
            logger.error(f"LLM 调用失败：{e}")
            return f"大模型服务暂时不可用，请稍后重试。错误信息：{str(e)}"

    def health_check(self) -> bool:
        """检查 LLM 服务是否可用"""
        try:
            # 尝试列出模型（轻量级测试）
            self.client.models.list()
            return True
        except Exception:
            return False
