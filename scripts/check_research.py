"""端到端测试:论文 → 深读 → markdown 研究报告。"""
import asyncio
import sys

from autotuber.sources.arxiv import ArxivSource
from autotuber.llm.router import build_router
from autotuber.agents.paper_reader.reader import PaperReader
from autotuber.agents.content_composer.research import ResearchComposer
from autotuber.utils.user_context import load_user_context


async def main():
    paper_id = sys.argv[1] if len(sys.argv) > 1 else "1706.03762"
    
    # Phase 1: 抓论文
    print(f"📥 抓取论文 {paper_id}...")
    paper = ArxivSource().fetch_by_id(paper_id)
    print(f"   → {paper.title[:60]}...\n")
    
    # Phase 2: 深度阅读(调 LLM)
    print("📖 深度阅读论文(预计 5-15 秒)...")
    reader = PaperReader(build_router())
    # 自动加载用户研究档案(若存在)
    user_ctx = load_user_context()
    if user_ctx:
        print(f"📋 加载用户档案,长度 {len(user_ctx)} 字\n")
    else:
        print("ℹ️  未找到用户档案,跳过个性化分析\n")
    
    print("📖 深度阅读论文(预计 5-15 秒)...")
    reading = await reader.read(paper, user_context=user_ctx)
    print(f"   → 阅读成本: ¥{reading.cost_cny:.4f}\n")
    
    # Phase 3: 渲染报告(无 LLM,几乎瞬间完成)
    print("📝 渲染研究报告...")
    composer = ResearchComposer()
    report = composer.compose(reading)
    print(f"   → 字数: {len(report.markdown)}")
    print(f"   → 额外成本: ¥{report.cost_cny:.4f} (无 LLM)\n")
    
    print(f"✓ 报告路径: {report.file_path}\n")
    
    # 预览前 800 字
    print("=" * 70)
    print("📖 报告预览(前 800 字):")
    print("-" * 70)
    print(report.markdown[:800])
    if len(report.markdown) > 800:
        print(f"\n... [还有 {len(report.markdown) - 800} 字未显示]")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())