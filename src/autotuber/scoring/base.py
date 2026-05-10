"""Scoring 公共数据模型 + 权重方案。"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# === 权重方案 ===
# 已发表:论文已经过同行评议,质量背书较强,代码可用性最重要
WEIGHTS_PUBLISHED = {
    "relevance": 0.40,
    "github": 0.50,
    "lab": 0.10,
}

# 仅 arxiv:质量未经验证,必须高度相关于自己研究才值得花时间
WEIGHTS_ARXIV_ONLY = {
    "relevance": 0.50,
    "github": 0.40,
    "lab": 0.10,
}


class ScoreCard(BaseModel):
    """单篇论文的评分明细。所有数据可解释,不是黑盒。"""
    
    # 基本信息
    paper_source_id: str
    paper_title: str
    
    # 检测到的属性(用作子分数的依据)
    is_published: bool = False
    conference_name: Optional[str] = None
    github_url: Optional[str] = None
    github_alive: bool = False
    matched_labs: list[str] = Field(default_factory=list)
    
    # 子分数(每个 0-100)
    relevance_score: float = 0.0       # LLM 给的 1-10 → 缩放成 0-100
    relevance_reason: Optional[str] = None
    github_score: float = 0.0
    lab_score: float = 0.0
    
    # 加权后的最终分数
    final_score: float = 0.0
    weights_used: dict = Field(default_factory=dict)
    threshold: int = 60
    pass_threshold: bool = False
    
    # 元数据
    cost_cny: float = 0.0              # 这一次打分用了多少钱
    error: Optional[str] = None        # 出错时记录原因
    scored_at: datetime = Field(default_factory=datetime.utcnow)