"""
arXiv 内容源。

通过 arxiv 库调用 arXiv 官方 API。
支持多种输入形式的 ID:
- 纯 ID: '2501.12345'
- 带版本: '2501.12345v2'
- 完整 URL: 'https://arxiv.org/abs/2501.12345'
- PDF URL: 'https://arxiv.org/pdf/2501.12345.pdf'
"""
import re
from typing import Optional

import arxiv
from loguru import logger

from autotuber.sources.base import BaseContentSource, Paper
from autotuber.sources.cache import PaperCache


class ArxivSource(BaseContentSource):
    """arXiv 论文源。"""

    _MIN_API_INTERVAL_SEC = 1.5   # 实际 API 调用间隔
    _last_api_call_ts = 0.0       # 上一次实际调用的时间戳
    
    def __init__(self):
        self._cache = PaperCache()

    @classmethod
    def _throttle(cls):
        """实际 API 调用前节流,避免被 arxiv 限流。"""
        import time
        now = time.time()
        elapsed = now - cls._last_api_call_ts
        if elapsed < cls._MIN_API_INTERVAL_SEC:
            sleep_for = cls._MIN_API_INTERVAL_SEC - elapsed
            time.sleep(sleep_for)
        cls._last_api_call_ts = time.time()

    @property
    def source_name(self) -> str:
        return "arxiv"
    
    def fetch_by_id(self, arxiv_id: str) -> Paper:
        """根据 arxiv ID 抓取一篇论文,优先走本地缓存。"""
        clean_id = self._normalize_id(arxiv_id)
        
        # 先查缓存
        cached = self._cache.get("arxiv", clean_id)
        if cached is not None:
            logger.info(f"📦 缓存命中: arxiv/{clean_id}")
            return cached
        
        # 缓存未命中,调 API
        # 缓存未命中,真要打 API,先节流
        self._throttle()
        
        logger.info(f"🌐 从 arxiv API 抓取: {clean_id}")
        client = arxiv.Client()
        search = arxiv.Search(id_list=[clean_id])
        results = list(client.results(search))
        
        if not results:
            raise ValueError(f"未找到 arxiv ID: {clean_id}")
        
        paper = self._convert(results[0])
        
        # 写缓存
        self._cache.put(paper)
        logger.info(f"💾 已缓存: arxiv/{clean_id}")
        
        return paper
    
    def fetch_recent(
        self,
        query: str,
        max_results: int = 10,
    ) -> list[Paper]:
        """搜索/抓取多篇论文,query 用 arxiv 查询语法。
        
        例子:
            'cat:cs.CV AND ti:video' - cs.CV 分类且标题含 video
            'multimodal video understanding' - 全文搜这三个词
        
        当前不在 Day 2 主路径,留给 Day 4+ 做发现模式。
        """
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        return [self._convert(r) for r in client.results(search)]
    
    @staticmethod
    def _normalize_id(arxiv_id: str) -> str:
        """规范化各种形式的 arxiv ID 输入,返回不带版本号的纯 ID。"""
        arxiv_id = arxiv_id.strip()
        
        # 1. 处理 URL
        if "/abs/" in arxiv_id:
            arxiv_id = arxiv_id.split("/abs/")[-1]
        elif "/pdf/" in arxiv_id:
            arxiv_id = arxiv_id.split("/pdf/")[-1]
        
        # 2. 去掉 .pdf 后缀
        if arxiv_id.endswith(".pdf"):
            arxiv_id = arxiv_id[:-4]
        
        # 3. 去掉版本号 ('2501.12345v2' → '2501.12345')
        # \d+ 表示一个或多个数字,$ 表示行尾,这是正则表达式
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        
        # 4. 去掉可能残留的查询字符串
        arxiv_id = arxiv_id.split("?")[0]
        
        return arxiv_id
    
    @staticmethod
    def _convert(result: arxiv.Result) -> Paper:
        """arxiv.Result 对象 → 我们的 Paper 数据模型。"""
        # entry_id 形如 'http://arxiv.org/abs/2501.12345v1',
        # 我们提取出干净 ID
        clean_id = result.entry_id.split("/abs/")[-1]
        clean_id = re.sub(r"v\d+$", "", clean_id)
        
        return Paper(
            source="arxiv",
            source_id=clean_id,
            title=result.title.strip().replace("\n", " "),
            abstract=result.summary.strip().replace("\n", " "),
            authors=[a.name for a in result.authors],
            published_at=result.published,
            updated_at=result.updated,
            pdf_url=result.pdf_url,
            abs_url=result.entry_id,
            categories=list(result.categories),
            comments=result.comment,  # 顶会信息常在这里
            journal_ref=result.journal_ref,
            raw={
                "doi": result.doi,
                "primary_category": result.primary_category,
            },
        )