"""
Discovery 协调器:跑多个 discovery 源 + 应用 quality_gate + 入库。
"""
from typing import Optional

from loguru import logger

from autotuber.library import PaperLibrary
from autotuber.discovery.base import BaseDiscovery
from autotuber.discovery.quality_gate import passes_quality_gate


class DiscoveryOrchestrator:
    """依次跑多个发现源,把通过质量门的论文入库。"""
    
    def __init__(
        self,
        sources: list[BaseDiscovery],
        library: Optional[PaperLibrary] = None,
    ):
        self.sources = sources
        self.library = library or PaperLibrary()
    
    async def run(self) -> dict:
        """跑一次发现流程。返回统计字典。"""
        stats = {
            "total_discovered": 0,
            "already_in_library": 0,
            "gate_failed": 0,
            "added": 0,
            "by_source": {},
        }
        
        for source in self.sources:
            logger.info(f"\n=== 启用源: {source.discovery_name} ===")
            
            try:
                papers = await source.discover()
            except Exception as e:
                logger.error(f"{source.discovery_name} 整体失败: {e}")
                continue
            
            src_stats = {"discovered": len(papers), "added": 0}
            stats["total_discovered"] += len(papers)
            
            for paper in papers:
                # 去重
                if self.library.exists(paper.source, paper.source_id):
                    stats["already_in_library"] += 1
                    continue
                
                # 硬过滤
                gate = passes_quality_gate(paper)
                if not gate.passed:
                    logger.info(f"  ✗ {paper.source_id}: {gate.reason}")
                    stats["gate_failed"] += 1
                    continue
                
                # 入库
                logger.info(f"  ✓ {paper.source_id}: {gate.reason}")
                self.library.add(
                    paper,
                    discovered_via=source.discovery_name,
                    has_github=gate.has_github,
                    github_url=gate.github_url,
                    has_conference=gate.has_conference,
                    conference_name=gate.conference_name,
                )
                src_stats["added"] += 1
                stats["added"] += 1
            
            stats["by_source"][source.discovery_name] = src_stats
        
        return stats