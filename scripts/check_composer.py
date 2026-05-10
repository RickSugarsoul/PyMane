"""临时脚本:跑一次完整 paper → 笔记 流程,看输出。

用法:
    python scripts/check_composer.py 2506.05328
    python scripts/check_composer.py  # 默认用 Transformer 论文
"""
import asyncio
import sys

from autotuber.sources.arxiv import ArxivSource
from autotuber.llm.router import build_router
from autotuber.agents.content_composer.paper import PaperComposer


async def main():
    paper_id = sys.argv[1] if len(sys.argv) > 1 else "1706.03762"
    
    # 1. 抓论文
    print(f"📥 抓取论文 {paper_id}...")
    paper = ArxivSource().fetch_by_id(paper_id)
    print(f"   → {paper.title[:60]}...\n")
    
    # 2. 构建 composer
    print("🔧 构建 composer...")
    router = build_router()
    composer = PaperComposer(router)
    
    # 3. 生成笔记
    print("✨ 调用 LLM 生成笔记草稿(预计 10-20 秒)...\n")
    draft = await composer.compose(paper)
    
    # 4. 漂亮地打印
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