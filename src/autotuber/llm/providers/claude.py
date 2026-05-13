"""Claude (Anthropic) provider 实现。

预留启用步骤:
    1. pip install anthropic
    2. .env 加: AUTOTUBER_ANTHROPIC_API_KEY=sk-ant-...
    3. router.py 的 build_router() 里把这个 provider 注册进去
    4. 在你想用 Claude 的地方,通过 router 的 complexity routing 选 'claude'

注意:
- 这是基于已知 BaseLLMProvider 接口写的实现。如果你的 base.py 中
  ChatRequest/ChatResponse 字段名跟下面对不上,改对应的 mapping 即可。
- 价格按 2026 年初参考价填的,启用前去 anthropic.com/pricing 核对。
"""
from typing import Optional

from autotuber.llm.base import BaseLLMProvider, ChatRequest, ChatResponse


# Anthropic 模型 ID 与定价(单位:USD per token,需自行核对最新)
# 按 1 USD = 7.2 CNY 换算到 cost_cny
MODELS = {
    "claude-sonnet-4-6": {
        "input_usd_per_token":  3.0 / 1_000_000,
        "output_usd_per_token": 15.0 / 1_000_000,
    },
    "claude-haiku-4-5": {
        "input_usd_per_token":  1.0 / 1_000_000,
        "output_usd_per_token": 5.0 / 1_000_000,
    },
}
USD_TO_CNY = 7.2


class ClaudeProvider(BaseLLMProvider):
    """Anthropic Claude API provider。
    
    用法:
        from autotuber.llm.providers.claude import ClaudeProvider
        provider = ClaudeProvider(api_key="sk-ant-...", model="claude-sonnet-4-6")
        resp = await provider.chat(chat_request)
    """
    
    name = "claude"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
    ):
        super().__init__()
        self.api_key = api_key
        self.model = model
        self._client = None
        
        if model not in MODELS:
            # 不是已知模型就用默认计费(不会算成本,只记 token 数)
            self._prices = {"input_usd_per_token": 0.0, "output_usd_per_token": 0.0}
        else:
            self._prices = MODELS[model]
    
    def _get_client(self):
        """懒加载 Anthropic client(避免 anthropic 包未安装时启动就崩)。"""
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as e:
                raise RuntimeError(
                    "需要安装 anthropic 包: pip install anthropic"
                ) from e
            self._client = AsyncAnthropic(api_key=self.api_key)
        return self._client
    
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """调用 Claude messages API。"""
        client = self._get_client()
        
        # Anthropic 协议:system 是顶层参数,messages 只放 user/assistant
        system_msg = None
        messages = []
        for m in request.messages:
            if m.role == "system":
                # 多个 system 拼起来
                system_msg = (system_msg + "\n\n" if system_msg else "") + m.content
            else:
                messages.append({"role": m.role, "content": m.content})
        
        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
            "temperature": request.temperature or 0.3,
        }
        if system_msg:
            kwargs["system"] = system_msg
        
        resp = await client.messages.create(**kwargs)
        
        # 提取文本(Anthropic 返回 content blocks 数组)
        text = "".join(
            block.text for block in resp.content
            if getattr(block, "type", None) == "text"
        )
        
        # 算成本
        in_tokens = resp.usage.input_tokens
        out_tokens = resp.usage.output_tokens
        cost_usd = (
            in_tokens * self._prices["input_usd_per_token"]
            + out_tokens * self._prices["output_usd_per_token"]
        )
        cost_cny = cost_usd * USD_TO_CNY
        
        # TODO: 如果你的 ChatResponse 字段不一样,在这里调整 mapping
        return ChatResponse(
            content=text,
            model=self.model,
            tokens=in_tokens + out_tokens,
            cost_cny=cost_cny,
        )