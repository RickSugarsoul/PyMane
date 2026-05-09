"""临时脚本:验证 DeepSeek API 调通,跑完可删。"""
import asyncio
from autotuber.llm.router import build_router, TaskComplexity
from autotuber.llm.base import ChatRequest, ChatMessage


async def main():
    print("初始化 LLM router...\n")
    router = build_router()
    
    print("发送测试请求到 DeepSeek...\n")
    resp = await router.chat(
        ChatRequest(
            messages=[
                ChatMessage(role="system", content="你是一个简洁直接的助手。"),
                ChatMessage(role="user", content="用一句话介绍小红书。"),
            ],
            max_tokens=100,
        ),
        complexity=TaskComplexity.SIMPLE,
    )
    
    print("=" * 60)
    print(f"返回内容: {resp.content}")
    print("-" * 60)
    print(f"模型:     {resp.model}")
    print(f"Provider: {resp.provider}")
    print(f"Tokens:   prompt={resp.usage['prompt_tokens']}, "
          f"completion={resp.usage['completion_tokens']}, "
          f"total={resp.usage['total_tokens']}")
    print(f"Cost:     ¥{resp.cost_cny:.6f}")
    print("=" * 60)
    print("\n✓ LLM 调用成功")


# asyncio.run() 是同步代码"启动"异步函数的标准方式
# 顶层只能写一次
if __name__ == "__main__":
    asyncio.run(main())