"""临时脚本:只测 PaperReader,不走 composer。"""
import asyncio
import sys

from autotuber.sources.arxiv import ArxivSource
from autotuber.llm.router import build_router
from autotuber.agents.paper_reader.reader import PaperReader
from autotuber.utils.user_context import load_user_context


async def main():
    paper_id = sys.argv[1] if len(sys.argv) > 1 else "1706.03762"
    
    print(f"📥 抓取论文 {paper_id}...")
    paper = ArxivSource().fetch_by_id(paper_id)
    print(f"   → {paper.title[:60]}...\n")
    
    print("📖 开始深度阅读(预计 5-15 秒)...\n")
    reader = PaperReader(build_router())
    user_ctx = load_user_context()
    if user_ctx:
        print(f"📋 加载用户档案,长度 {len(user_ctx)} 字\n")
    
    reading = await reader.read(paper, user_context=user_ctx)
    
    print("=" * 70)
    print(f"📌 一句话: {reading.one_line_summary}\n")
    print(f"🎯 动机:\n{reading.motivation}\n")
    print(f"⭐ 核心贡献:")
    for i, c in enumerate(reading.key_contributions, 1):
        print(f"   {i}. {c}")
    print()
    print(f"🔧 方法:\n{reading.methodology}\n")
    print(f"📊 亮点:\n{reading.results_highlight}\n")
    print(f"⚠️  局限:\n{reading.limitations}\n")
    print(f"💭 研究员评论:\n{reading.raw_thoughts}\n")
    print("=" * 70)
    print(f"提供方: {reading.reader_provider} | 模型: {reading.reader_model}")
    print(f"成本: ¥{reading.cost_cny:.4f}")


if __name__ == "__main__":
    asyncio.run(main())