"""
Hugging Face Daily Papers 抓取。

HF 有非官方 JSON endpoint:https://huggingface.co/api/daily_papers
返回当日精选论文列表(人工策展,质量较高)。每篇关联到 arxiv ID。

注意:HF 国内访问可能需要代理。
"""
from typing import Optional

import httpx
from loguru import logger

from autotuber.sources.arxiv import ArxivSource
from autotuber.sources.base import Paper
from autotuber.discovery.base import BaseDiscovery


HF_API_URL = "https://huggingface.co/api/daily_papers"


class HfDailyDiscovery(BaseDiscovery):
    """从 HuggingFace Daily Papers 列表里发现论文。"""
    
    def __init__(self, arxiv_source: Optional[ArxivSource] = None):
        # 用 ArxivSource 来根据 ID 拿完整 Paper(带缓存)
        self._arxiv = arxiv_source or ArxivSource()
    
    @property
    def discovery_name(self) -> str:
        return "hf_daily"
    
    async def discover(self) -> list[Paper]:
        """主入口。"""
        logger.info("🌐 从 Hugging Face Daily Papers 抓取...")
        
        # 1. 调 HF API 拿候选列表
        candidates = await self._fetch_hf_list()
        if not candidates:
            logger.warning("HF Daily 没返回候选,跳过")
            return []
        logger.info(f"  HF 列表共 {len(candidates)} 条候选")
        
        # 2. 对每个 arxiv ID,通过 ArxivSource 拿完整 Paper
        papers = []
        for c in candidates:
            arxiv_id = c.get("arxiv_id")
            if not arxiv_id:
                continue
            try:
                paper = self._arxiv.fetch_by_id(arxiv_id)
                papers.append(paper)
            except Exception as e:
                logger.warning(f"  HF→arxiv 抓取失败 {arxiv_id}: {e}")
        
        logger.info(f"  成功转成 Paper 对象 {len(papers)} 篇")
        return papers
    
    async def _fetch_hf_list(self) -> list[dict]:
        """调 HF API 拿当日 daily papers 列表。
        
        返回简化后的字典列表:[{"arxiv_id": "...", "title": "...", "upvotes": int}]
        """
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(HF_API_URL)
        except httpx.HTTPError as e:
            logger.error(f"HF API 网络错误: {e}")
            return []
        
        if resp.status_code != 200:
            logger.error(f"HF API 返回 HTTP {resp.status_code}")
            return []
        
        try:
            data = resp.json()
        except Exception as e:
            logger.error(f"HF API JSON 解析失败: {e}")
            return []
        
        # HF API 返回的结构(基于观察,可能变动):
        # [{"paper": {"id": "2506.05328", "title": "...", "summary": "..."}, "upvotes": 42, ...}, ...]
        # 我们提取出 arxiv_id 即可
        candidates = []
        for item in data:
            paper_info = item.get("paper", {})
            arxiv_id = paper_info.get("id")
            if not arxiv_id:
                continue
            candidates.append({
                "arxiv_id": arxiv_id,
                "title": paper_info.get("title", ""),
                "upvotes": item.get("upvotes", 0),
            })
        return candidates