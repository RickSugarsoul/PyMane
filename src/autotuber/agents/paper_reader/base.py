"""
PaperReader 的输出数据模型 DeepReading。

这是项目里的"中间表示(IR)":
- 上游:由 PaperReader 从 Paper 生成
- 下游:被多个 composer(XhsComposer / ResearchComposer / ...)消费
"""
from typing import Optional
from pydantic import BaseModel


class DeepReading(BaseModel):
    """对一篇论文的深度阅读笔记。"""
    
    # 溯源
    paper_source: str       # "arxiv" 等
    paper_source_id: str    # arxiv ID 等
    paper_title: str        # 原标题(英文)
    
    # 核心理解(reader 必填)
    one_line_summary: str
    motivation: str
    key_contributions: list[str]
    methodology: str
    results_highlight: str
    limitations: str
    raw_thoughts: str
    
    # 个人化(Phase C 才填,现在保持 None)
    personal_relevance: Optional[str] = None
    
    # 元数据(便于成本追踪和审计)
    reader_provider: str = ""    # deepseek / claude / etc
    reader_model: str = ""       # 实际使用的模型名
    cost_cny: float = 0.0