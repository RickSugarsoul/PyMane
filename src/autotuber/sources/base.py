"""
内容源抽象层。

定义所有内容源(arxiv、openreview、用户输入...)必须遵守的接口,
以及统一的论文数据模型 Paper。

为什么单独搞一个 Paper 模型而不是用 db.models.Topic？
- Topic 是源中立的(数据库行),字段保守通用
- Paper 是论文特化的(内存对象),含 PDF URL、conference comment 等
- 业务流程:Source 返回 Paper → 转换函数 → Topic 存库
"""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class Paper(BaseModel):
    """论文的统一表示,源中立但论文特化。"""
    
    # 源识别
    source: str  # "arxiv" / "openreview" / "manual"
    source_id: str  # 在源里的唯一 ID(arxiv 是 "2501.12345" 这种)
    
    # 核心字段
    title: str
    abstract: str
    authors: list[str]
    
    # 时间
    published_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    # 链接
    pdf_url: Optional[str] = None
    abs_url: Optional[str] = None  # 论文页面 URL
    
    # 论文特化字段(arxiv 风格,但其他源可以重用)
    categories: list[str] = []  # 如 ["cs.CV", "cs.MM"]
    comments: Optional[str] = None  # 作者备注,常含会议信息("Accepted at ICLR 2026")
    journal_ref: Optional[str] = None  # 期刊引用
    
    # 源特化的原始数据(JSON-able 的 dict)
    # 当 Topic 入库时,这部分会塞进 Topic.raw_data
    raw: dict = Field(default_factory=dict)


class BaseContentSource(ABC):
    """所有内容源的接口契约。
    
    新增内容源(如 OpenReview):
    1. 创建 src/autotuber/sources/<source_name>.py
    2. 类继承 BaseContentSource
    3. 实现 source_name 和 fetch_by_id 两个方法
    4. 在使用方实例化即可,不用注册中心
    """
    
    @property
    @abstractmethod
    def source_name(self) -> str:
        """源的标识字符串,如 'arxiv'。"""
        ...
    
    @abstractmethod
    def fetch_by_id(self, source_id: str) -> Paper:
        """根据源特定的 ID 拿一篇论文。
        
        失败抛异常(找不到论文 / 网络错误等)。
        """
        ...