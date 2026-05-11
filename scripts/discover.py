"""跑一次发现流程,从 HF Daily 拉论文入库。

用法: python scripts/discover.py
"""
import asyncio

from loguru import logger

from autotuber.discovery.hf_daily import HfDailyDiscovery
from autotuber.discovery.orchestrator import DiscoveryOrchestrator
from autotuber.library import PaperLibrary


async def main():
    # 显示库的当前规模
    lib = PaperLibrary()
    before = lib.count()
    print(f"📚 库当前论文数: {before}\n")
    
    # 启用发现源(E2 阶段加 ArxivLatestDiscovery)
    from autotuber.discovery.arxiv_latest import ArxivLatestDiscovery
    
    sources = [
        HfDailyDiscovery(),
        ArxivLatestDiscovery(max_results=30, days_back=7),
    ]
    
    orchestrator = DiscoveryOrchestrator(sources, lib)
    stats = await orchestrator.run()
    
    # 总结
    after = lib.count()
    print()
    print("=" * 70)
    print(f"📊 本次发现统计:")
    print(f"   候选总数:    {stats['total_discovered']}")
    print(f"   已存在(去重): {stats['already_in_library']}")
    print(f"   未过质量门:  {stats['gate_failed']}")
    print(f"   ✓ 入库:      {stats['added']}")
    print(f"   📚 库规模:   {before} → {after}")
    print("=" * 70)
    
    for src_name, src_stats in stats.get("by_source", {}).items():
        print(f"  · {src_name}: 候选 {src_stats['discovered']} → 入库 {src_stats['added']}")


if __name__ == "__main__":
    asyncio.run(main())