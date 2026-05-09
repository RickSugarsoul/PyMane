"""
DeepSeek API 的 provider 实现。

DeepSeek 完全兼容 OpenAI API 格式,所以直接用 openai 官方 SDK,
只需要把 base_url 指向 DeepSeek 的接入点。
"""
from openai import AsyncOpenAI

from autotuber.config import settings
from autotuber.llm.base import BaseLLMProvider, ChatRequest, ChatResponse


# DeepSeek 当前价格(参考 2026 年初标准价,实际以官网为准)
# 单位:元 / 100 万 tokens
PRICE_INPUT_PER_M = 0.5
PRICE_OUTPUT_PER_M = 2.0


class DeepSeekProvider(BaseLLMProvider):
    """DeepSeek 的 LLM 适配器。"""
    
    def __init__(self):
        # AsyncOpenAI 是 openai 库提供的异步客户端
        # api_key 和 base_url 决定它连哪个服务
        self.client = AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
        )
    
    @property
    def provider_name(self) -> str:
        return "deepseek"
    
    def get_default_model(self) -> str:
        return settings.default_chat_model
    
    async def chat(self, request: ChatRequest) -> ChatResponse:
        # 1. 准备 API 调用参数
        # model_dump() 是 pydantic 的方法,把 Pydantic 对象转成 dict
        kwargs = {
            "model": self.get_default_model(),
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        
        # 如果要求 JSON 输出,加上 response_format 参数
        # 注意:DeepSeek 要求 messages 里包含 'json' 字样才会真的强制
        if request.response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}
        
        # 2. 发起 API 调用(await 等待远程返回)
        resp = await self.client.chat.completions.create(**kwargs)
        
        # 3. 提取响应数据
        choice = resp.choices[0]
        usage = resp.usage
        
        # 4. 计算成本
        # tokens / 1_000_000 把"百万 tokens"换算成实际数量比例
        cost = (
            usage.prompt_tokens / 1_000_000 * PRICE_INPUT_PER_M
            + usage.completion_tokens / 1_000_000 * PRICE_OUTPUT_PER_M
        )
        
        # 5. 包装成统一格式返回
        return ChatResponse(
            content=choice.message.content or "",
            model=resp.model,
            provider=self.provider_name,
            usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            cost_cny=cost,
        )