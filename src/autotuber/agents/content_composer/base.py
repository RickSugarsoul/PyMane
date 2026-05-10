"""ContentComposer 共享类型定义。

所有 composer 的产出物都在这里集中定义,方便后续 orchestrator 统一处理。
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class GeneratedContent(BaseModel):
    """LLM 生成的小红书笔记草稿。"""
    title_candidates: list[str]
    body: str
    tags: list[str]


class ResearchReport(BaseModel):
    """研究风格的 markdown 报告(给自己/研究小组看)。"""
    paper_source_id: str
    title: str
    markdown: str
    file_path: Optional[str] = None      # 落盘后填这个
    cost_cny: float = 0.0                # 纯模板=0,以后加 LLM polish 才有值
    generated_at: datetime = Field(default_factory=datetime.utcnow)