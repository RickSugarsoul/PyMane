"""
arxiv 最新论文 discovery 源。

按用户研究方向(默认多模态/视频/大模型)搜 cs.CV/cs.MM/cs.CL/cs.LG。
查询关键词包了 multimodal/MLLM/video/vision language 等高频术语,
返回最近 N 天内的论文。
"""
from datetime import datetime, timedelta
from typing import Optional

import arxiv
from loguru import logger

from autotuber.sources.arxiv import ArxivSource
from autotuber.sources.base import Paper
from autotuber.discovery.base import BaseDiscovery


# 默认查询:多模态 / 视频 / MLLM
# arxiv 的查询语法:cat: 是分类,AND/OR 用全大写,引号包多词
DEFAULT_QUERY = (
    '(cat:cs.CV OR cat:cs.MM OR cat:cs.CL OR cat:cs.LG) AND '
    '(multimodal OR MLLM OR LMM OR '
    '"video understanding" OR "video question answering" OR '
    '"long video" OR "vision language")'
)


class ArxivLatestDiscovery(BaseDiscovery):
    """从 arxiv 搜索接口拿最近 N 天的相关论文。"""
    
    def __init__(
        self,
        arxiv_source: Optional[ArxivSource] = None,
        query: str = DEFAULT_QUERY,
        max_results: int = 30,
        days_back: int = 7,
    ):
        self._arxiv = arxiv_source or ArxivSource()
        self.query = query
        self.max_results = max_results
        self.days_back = days_back
    
    @property
    def discovery_name(self) -> str:
        return "arxiv_latest"
    
    async def discover(self) -> list[Paper]:
        logger.info(
            f"🌐 arxiv 最新搜索 (max={self.max_results}, days={self.days_back})..."
        )
        
        # 1. 调 arxiv 搜索(1 次 API 调用,节流由 ArxivSource 内部管理)
        ArxivSource._throttle()  # 借用同一节流器
        search = arxiv.Search(
            query=self.query,
            max_results=self.max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        
        # 2. 时间窗过滤(最近 N 天)
        cutoff = datetime.utcnow() - timedelta(days=self.days_back)
        
        candidate_ids = []
        try:
            client = arxiv.Client()
            for result in client.results(search):
                published = result.published.replace(tzinfo=None)
                if published < cutoff:
                    # 按时间倒序,遇到太旧的就停
                    break
                # 提取 arxiv ID(去掉 vN 版本号)
                raw_id = result.entry_id.split("/")[-1]
                source_id = raw_id.split("v")[0]
                candidate_ids.append(source_id)
        except Exception as e:
            logger.error(f"arxiv 搜索失败: {e}")
            return []
        
        logger.info(f"  arxiv 搜索返回 {len(candidate_ids)} 篇(过去 {self.days_back} 天内)")
        
        # 3. 通过 ArxivSource 拿完整 Paper(每个独立 API 请求,自动节流和缓存)
        papers = []
        for paper_id in candidate_ids:
            try:
                paper = self._arxiv.fetch_by_id(paper_id)
                papers.append(paper)
            except Exception as e:
                logger.warning(f"  arxiv→Paper 失败 {paper_id}: {e}")
        
        logger.info(f"  成功转成 Paper {len(papers)} 篇")
        return papers