"""
数据库模型定义。

每个 class（带 table=True）对应一张数据库表，SQLModel 自动生成 DDL。
本文件还提供 get_session() 和 create_all_tables() 两个工具函数，
其他模块需要操作数据库时统一通过它们访问。
"""
from datetime import datetime
from typing import Optional
from sqlmodel import SQLModel, Field, Session, create_engine
from sqlalchemy import UniqueConstraint

from autotuber.config import settings


# ============================================================
# 表定义
# ============================================================

class Account(SQLModel, table=True):
    """账号表 —— 多平台、多账号系统的根基。
    
    一行 = 一个社交平台账号。tracks 字段是 JSON 字符串，
    决定这个账号会发哪些类型的内容（论文/吐槽/项目日志）。
    """
    __tablename__ = "accounts"
    
    id: str = Field(primary_key=True)
    # 自定义字符串 ID，比如 "xhs_main"、"bili_dev"。
    # 比自增 int 更易读，方便配置文件里指定账号。
    
    name: str
    persona: str  # 账号人设描述，会注入到 LLM prompt 里
    platform: str  # 'xiaohongshu' | 'bilibili' | 'douyin'
    tracks: str  # JSON: ["paper_share", "casual_thought"]
    posting_schedule: Optional[str] = None  # 可选 JSON：发布时间偏好
    active: bool = True
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Topic(SQLModel, table=True):
    """选题/内容源表 —— 论文、热点、用户输入都存这里。"""
    __tablename__ = "topics"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    
    # 来源识别(联合唯一)
    source: str = Field(index=True)           # 'arxiv' / 'manual' / etc.
    source_id: str = Field(index=True)        # 'arxiv ID' 等
    
    # 核心元数据(从 Paper 拷贝来的便于查询)
    title: str
    summary: Optional[str] = None             # = abstract
    url: Optional[str] = None                 # = abs_url
    
    # 时间
    published_at: Optional[datetime] = None
    fetched_at: datetime = Field(default_factory=datetime.utcnow)
    discovered_at: datetime = Field(default_factory=datetime.utcnow)
    
    # 发现源(哪个 discovery agent 找到的)
    discovered_via: str = "manual"            # 'hf_daily' / 'arxiv_latest' / 'manual'
    
    # 质量信号(quality_gate 的产物)
    has_github: bool = False
    github_url: Optional[str] = None
    has_conference: bool = False
    conference_name: Optional[str] = None
    
    # 完整 Paper JSON 备份(便于重建对象,免去再抓 arxiv)
    raw_data: Optional[str] = None

    # 评分缓存(单用户假设;多用户场景需单独 scores 表)
    latest_score: Optional[float] = None
    latest_score_reason: Optional[str] = None
    scored_at: Optional[datetime] = None
    
    # 使用计数
    used_count: int = 0

class Task(SQLModel, table=True):
    """任务表 —— 每一次"生成一篇内容"是一个 task。
    
    state 流转：pending → composing → ready → published（或 failed）
    seed_topic_id 关联到选题（可空：手动输入的内容没选题）。
    """
    __tablename__ = "tasks"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    account_id: str = Field(foreign_key="accounts.id")
    track: str  # 'paper_share' | 'project_log' | 'casual_thought' | 'tech_share'
    content_form: str  # 'image_note' | 'long_video' | 'short_video'
    state: str = "pending"
    seed_topic_id: Optional[int] = Field(default=None, foreign_key="topics.id")
    user_input: Optional[str] = None  # 手动模式下用户原始输入
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    error_log: Optional[str] = None
    retry_count: int = 0
    metadata_json: Optional[str] = None  # SQLModel 保留 'metadata' 名,这里加后缀避开


class Content(SQLModel, table=True):
    """内容表 —— task 跑完产出的成品(标题、文案、图片路径、最终 zip)。"""
    __tablename__ = "contents"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    task_id: int = Field(foreign_key="tasks.id")
    content_form: str
    title: Optional[str] = None
    body: Optional[str] = None
    tags: Optional[str] = None  # JSON list
    asset_paths: Optional[str] = None  # JSON list,图片/视频文件路径
    final_artifact_path: Optional[str] = None  # 打包好的 zip 路径
    platform_id: Optional[str] = None  # 发布后的平台 ID(笔记 ID / BV 号)
    published_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ============================================================
# 数据库连接工具
# ============================================================

# 引擎是连接池的"管理员",全局只创建一次
# echo=False:不在控制台打印每条 SQL(改 True 用于调试)
# pool_pre_ping=True:每次借连接前先 ping 一下,防止连接断了不知道
_engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
)

class PaperScore(SQLModel, table=True):
    """每个 (论文, 研究包) 的评分快照。允许多包同时持有不同分数。"""
    __tablename__ = "paper_scores"
    __table_args__ = (
        UniqueConstraint(
            "paper_source", "paper_source_id", "package_name",
            name="uq_paper_package",
        ),
    )
    
    id: Optional[int] = Field(default=None, primary_key=True)
    
    paper_source: str = Field(index=True)
    paper_source_id: str = Field(index=True)
    package_name: str = Field(index=True)
    
    score: float
    reason: Optional[str] = None
    scored_at: datetime = Field(default_factory=datetime.utcnow)


def get_engine():
    """获取数据库引擎单例。其他模块直接用 get_session 即可,这个一般不直接用。"""
    return _engine


def get_session() -> Session:
    """创建一个数据库会话。
    
    用法:
        with get_session() as s:
            s.add(account)
            s.commit()
    
    with 块退出时会自动关闭 session,不用手动调 close。
    """
    return Session(_engine)


def create_all_tables() -> None:
    """根据本文件的 class 定义,在数据库里创建所有表(已存在的跳过)。
    
    这是幂等操作——重复跑不会报错,但也不会改已有表的结构。
    如果你改了字段类型,需要手动 ALTER 或者用 Alembic 做 migration。
    """
    SQLModel.metadata.create_all(_engine)