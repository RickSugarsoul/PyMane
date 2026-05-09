"""
LLM 抽象层基础定义。

定义所有 provider 必须遵守的接口,以及请求/响应数据模型。
具体 provider(deepseek.py 等)继承 BaseLLMProvider 并实现 chat 方法。
"""
from abc import ABC, abstractmethod
from typing import Literal
from pydantic import BaseModel


# ============================================================
# 数据模型(provider 无关)
# ============================================================

class ChatMessage(BaseModel):
    """单条对话消息。"""
    role: Literal["system", "user", "assistant"]
    # system = 系统指令(角色设定),user = 用户输入,assistant = 模型回复
    
    content: str


class ChatRequest(BaseModel):
    """对 LLM 的一次完整请求。"""
    messages: list[ChatMessage]
    temperature: float = 0.7
    # 0 = 完全确定性,数值越高越随机有创意。
    # 文案生成 0.7-0.9,代码生成 0-0.2,JSON 输出 0.1
    
    max_tokens: int = 2048
    # 生成的最大 token 数。设大了浪费钱,设小了被截断
    
    response_format: Literal["text", "json"] = "text"
    # 强制 JSON 模式时,模型输出会严格符合 JSON 语法


class ChatResponse(BaseModel):
    """LLM 返回的标准响应,无论哪个 provider 统一格式。"""
    content: str               # 模型回复内容
    model: str                 # 实际使用的模型名(deepseek-chat 等)
    provider: str              # 哪个 provider(deepseek / ollama 等)
    usage: dict                # token 用量字典
    cost_cny: float = 0.0      # 估算成本,人民币(本地模型为 0)


# ============================================================
# Provider 抽象基类
# ============================================================

class BaseLLMProvider(ABC):
    """所有 LLM provider 的接口契约。
    
    新增 provider 只需:
    1. 创建 src/autotuber/llm/providers/<name>.py
    2. 类继承 BaseLLMProvider
    3. 实现 provider_name / get_default_model / chat 三个方法
    4. 在 router.py 的 build_router() 里注册
    """
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        """provider 的标识字符串,如 'deepseek'。"""
        ...
    
    @abstractmethod
    def get_default_model(self) -> str:
        """该 provider 的默认模型名。"""
        ...
    
    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """发送对话请求,返回标准化响应。
        
        子类必须实现的方法,签名固定。
        """
        ...