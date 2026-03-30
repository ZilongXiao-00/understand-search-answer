import os
from dotenv import load_dotenv
from typing import Any, List, Optional, Iterator

import anthropic

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage, AIMessage, AIMessageChunk,
    HumanMessage, SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

load_dotenv()


class LLM(BaseChatModel):
    """
    基于 Anthropic SDK 的 LangChain 兼容聊天模型。
    支持 .invoke() / .stream() 等 LangChain 标准接口，
    也保留了原有的 .think() 方法用于独立调试。
    """

    model: str = ""
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.7

    def __init__(
        self,
        model: Optional[str] = None,
        apiKey: Optional[str] = None,
        baseUrl: Optional[str] = None,
        temperature: float = 0.7,
        **kwargs,
    ):
        model = model or os.getenv("LLM_MODEL_ID", "")
        api_key = apiKey or os.getenv("LLM_API_KEY", "")
        base_url = baseUrl or os.getenv("LLM_BASE_URL", "")

        if not all([model, api_key, base_url]):
            raise ValueError("模型ID、API密钥和服务地址不能为空，请检查环境变量或参数。")

        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # 内部工具：把 LangChain messages 拆成 system + user_messages
    # ------------------------------------------------------------------
    @staticmethod
    def _split_messages(messages: List[BaseMessage]):
        system_content = ""
        chat_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_content = msg.content
            elif isinstance(msg, HumanMessage):
                chat_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                chat_messages.append({"role": "assistant", "content": msg.content})
            else:
                # 兜底：当成 user 消息
                chat_messages.append({"role": "user", "content": str(msg.content)})
        return system_content, chat_messages

    # ------------------------------------------------------------------
    # LangChain BaseChatModel 必须实现的核心方法
    # ------------------------------------------------------------------
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> ChatResult:
        system_content, chat_messages = self._split_messages(messages)

        client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)

        response = client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_content,
            messages=chat_messages,
            temperature=self.temperature,
        )

        text = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        system_content, chat_messages = self._split_messages(messages)

        client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)

        with client.messages.stream(
            model=self.model,
            max_tokens=4096,
            system=system_content,
            messages=chat_messages,
            temperature=self.temperature,
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "thinking_delta":
                        # 思考过程仅打印，不传给 LangChain
                        print(f"\033[90m{event.delta.thinking}\033[0m", end="", flush=True)
                    elif event.delta.type == "text_delta":
                        chunk = AIMessageChunk(content=event.delta.text)
                        yield ChatGenerationChunk(message=chunk)

    @property
    def _llm_type(self) -> str:
        return "custom-anthropic"

    # ------------------------------------------------------------------
    # 保留原有 think() 方法，方便独立调试
    # ------------------------------------------------------------------
    def think(self, messages: List[dict], temperature: float = 0) -> Optional[str]:
        """直接使用 dict 格式消息调用，保留流式打印思考过程。"""
        print(f"🧠 正在通过 Anthropic 协议调用 {self.model} 模型...")

        system_content = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                user_messages.append(msg)

        client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)

        try:
            collected_text = []
            with client.messages.stream(
                model=self.model,
                max_tokens=4096,
                system=system_content,
                messages=user_messages,
                temperature=temperature,
            ) as stream:
                print("✅ 建立连接，输出内容：")
                for event in stream:
                    if event.type == "content_block_delta":
                        if event.delta.type == "thinking_delta":
                            print(f"\033[90m{event.delta.thinking}\033[0m", end="", flush=True)
                        elif event.delta.type == "text_delta":
                            print(event.delta.text, end="", flush=True)
                            collected_text.append(event.delta.text)
            print()
            return "".join(collected_text)

        except Exception as e:
            print(f"❌ 调用失败: {e}")
            return None


# --- 使用示例 ---
if __name__ == "__main__":
    llmClient = LLM()
    # 方式1：原有 think()
    llmClient.think([
        {"role": "system", "content": "你是一个严谨的助手。"},
        {"role": "user", "content": "1.11 和 1.9 哪个大？"},
    ])
    # 方式2：LangChain 标准 invoke()
    result = llmClient.invoke([
        SystemMessage(content="你是一个严谨的助手。"),
        HumanMessage(content="1.11 和 1.9 哪个大？"),
    ])
    print(result.content)