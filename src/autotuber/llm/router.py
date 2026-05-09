"""
LLM 路由器:根据任务复杂度选择合适的 provider。

当前 lean 实现:全部路由到 DeepSeek。架构留出扩展点,
以后加新 provider 只要在 build_router 注册 + 调路由表。
"""
from enum import Enum
from typing import Optional

from loguru import logger

from autotuber.llm.base import BaseLLMProvider, ChatRequest, ChatResponse


class TaskComplexity(Enum):
    """任务复杂度等级,用于路由决策。"""
    TRIVIAL = "trivial"     # 关键词提取、分类等几乎免费的任务
    SIMPLE = "simple"       # 短文本生成、打分
    NORMAL = "normal"       # 一般文案生成
    COMPLEX = "complex"     # 长文创作、深度分析


class LLMRouter:
    """LLM 路由器,持有所有 provider 实例,按 complexity 决定用谁。"""
    
    def __init__(self, providers: dict[str, BaseLLMProvider]):
        self.providers = providers
        # 路由规则:complexity → provider_name
        # 当前全路由到 DeepSeek。未来可以让 TRIVIAL 走 Ollama 省钱
        self.routing: dict[TaskComplexity, str] = {
            TaskComplexity.TRIVIAL: "deepseek",
            TaskComplexity.SIMPLE: "deepseek",
            TaskComplexity.NORMAL: "deepseek",
            TaskComplexity.COMPLEX: "deepseek",
        }
    
    async def chat(
        self,
        request: ChatRequest,
        complexity: TaskComplexity = TaskComplexity.NORMAL,
        force_provider: Optional[str] = None,
    ) -> ChatResponse:
        """统一入口:其他模块都通过这个方法调用 LLM。
        
        force_provider:跳过路由,强制用某个 provider(测试 / 调试用)。
        """
        provider_name = force_provider or self.routing[complexity]
        provider = self.providers.get(provider_name)
        
        if provider is None:
            raise ValueError(
                f"Provider '{provider_name}' 未注册。"
                f"可用 provider: {list(self.providers.keys())}"
            )
        
        logger.info(f"LLM 调用 → {provider_name} | complexity={complexity.value}")
        resp = await provider.chat(request)
        logger.info(
            f"LLM 完成 ← {provider_name} | "
            f"tokens={resp.usage['total_tokens']} | "
            f"cost=¥{resp.cost_cny:.4f}"
        )
        return resp


def build_router() -> LLMRouter:
    """便捷工厂:构建一个包含所有可用 provider 的 router。
    
    其他模块这样用:
        from autotuber.llm.router import build_router
        router = build_router()
        resp = await router.chat(request)
    """
    # 延迟导入避免循环依赖(deepseek.py 也 import 了 base.py)
    from autotuber.llm.providers.deepseek import DeepSeekProvider
    
    providers: dict[str, BaseLLMProvider] = {
        "deepseek": DeepSeekProvider(),
    }
    return LLMRouter(providers)