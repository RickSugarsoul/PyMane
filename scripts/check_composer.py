"""端到端测试:论文 → 深读 → 小红书草稿 全链路。"""
import asyncio
import sys

from autotuber.sources.arxiv import ArxivSource
from autotuber.llm.router import build_router
from autotuber.agents.paper_reader.reader import PaperReader
from autotuber.agents.content_composer.paper import XhsPaperComposer


async def main():
    paper_id = sys.argv[1] if len(sys.argv) > 1 else "1706.03762"
    
    print(f"📥 抓取论文 {paper_id}...")
    paper = ArxivSource().fetch_by_id(paper_id)
    print(f"   → {paper.title[:60]}...\n")
    
    router = build_router()
    
    # Phase 1: 深读
    print("📖 Phase 1: 深度阅读论文...")
    reader = PaperReader(router)
    reading = await reader.read(paper)
    print(f"   → 一句话: {reading.one_line_summary}")
    print(f"   → 阅读成本: ¥{reading.cost_cny:.4f}\n")
    
    # Phase 2: 小红书改写
    print("✨ Phase 2: 改写成小红书笔记...")
    composer = XhsPaperComposer(router)
    draft = await composer.compose(reading)
    
    # 输出
    print("=" * 70)
    print("📝 候选标题:")
    for i, t in enumerate(draft.title_candidates, 1):
        print(f"   {i}. {t}")
    print()
    print("📄 正文:")
    print("-" * 70)
    print(draft.body)
    print("-" * 70)
    print()
    print(f"🏷️  标签 ({len(draft.tags)} 个):")
    print("   " + " · ".join(f"#{t}" for t in draft.tags))
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())