"""
PaperLibrary:对 topics 表的 CRUD 集中封装。

所有对论文库的操作都通过这个类,避免数据库代码散落业务层。
"""
from datetime import datetime
from typing import Optional

from loguru import logger
from sqlmodel import select

from autotuber.db.models import Topic, PaperScore, get_session
from autotuber.sources.base import Paper

from sqlalchemy import desc, and_, exists, not_

class PaperLibrary:
    """论文库的仓库类(Repository pattern)。"""
    
    def exists(self, source: str, source_id: str) -> bool:
        """这篇论文是否已在库中。用于发现阶段去重。"""
        with get_session() as s:
            stmt = select(Topic).where(
                Topic.source == source,
                Topic.source_id == source_id,
            ).limit(1)
            return s.exec(stmt).first() is not None
    
    def add(
        self,
        paper: Paper,
        *,
        discovered_via: str,
        has_github: bool = False,
        github_url: Optional[str] = None,
        has_conference: bool = False,
        conference_name: Optional[str] = None,
    ) -> Topic:
        """加入新论文。如果已存在,返回已有的(不重复插入)。"""
        if self.exists(paper.source, paper.source_id):
            logger.debug(f"已在库,跳过: {paper.source}/{paper.source_id}")
            return self.get(paper.source, paper.source_id)
        
        topic = Topic(
            source=paper.source,
            source_id=paper.source_id,
            title=paper.title,
            summary=paper.abstract,
            url=paper.abs_url,
            published_at=paper.published_at,
            discovered_via=discovered_via,
            has_github=has_github,
            github_url=github_url,
            has_conference=has_conference,
            conference_name=conference_name,
            raw_data=paper.model_dump_json(),
        )
        
        with get_session() as s:
            s.add(topic)
            s.commit()
            s.refresh(topic)
        
        logger.info(f"📚 入库: {paper.source}/{paper.source_id} - {paper.title[:50]}")
        return topic
    
    def get(self, source: str, source_id: str) -> Optional[Topic]:
        """按 (source, source_id) 取一条。"""
        with get_session() as s:
            stmt = select(Topic).where(
                Topic.source == source,
                Topic.source_id == source_id,
            )
            return s.exec(stmt).first()
    
    def list_recent(self, limit: int = 20) -> list[Topic]:
        """按发现时间倒序列出。"""
        with get_session() as s:
            stmt = select(Topic).order_by(Topic.discovered_at.desc()).limit(limit)
            return list(s.exec(stmt))
    
    def count(self) -> int:
        """库里共多少条。"""
        with get_session() as s:
            stmt = select(Topic)
            return len(list(s.exec(stmt)))
        
    # ---- 评分相关 ----
    
    def list_unscored(self, limit: Optional[int] = None) -> list[Topic]:
        """列出还没评分的论文(latest_score IS NULL),按发现时间倒序。"""
        with get_session() as s:
            stmt = (
                select(Topic)
                .where(Topic.latest_score.is_(None))
                .order_by(Topic.discovered_at.desc())
            )
            if limit:
                stmt = stmt.limit(limit)
            return list(s.exec(stmt))
    
    def list_top_scored(self, limit: int = 10) -> list[Topic]:
        """按评分倒序列出已评分的。"""
        with get_session() as s:
            stmt = (
                select(Topic)
                .where(Topic.latest_score.is_not(None))
                .order_by(desc(Topic.latest_score))
                .limit(limit)
            )
            return list(s.exec(stmt))
    
    def save_score(
        self,
        source: str,
        source_id: str,
        score: float,
        reason: Optional[str] = None,
    ) -> Optional[Topic]:
        """更新论文的评分,返回更新后的 Topic。"""
        with get_session() as s:
            stmt = select(Topic).where(
                Topic.source == source,
                Topic.source_id == source_id,
            )
            topic = s.exec(stmt).first()
            if topic is None:
                return None
            topic.latest_score = score
            topic.latest_score_reason = reason
            topic.scored_at = datetime.utcnow()
            s.add(topic)
            s.commit()
            s.refresh(topic)
        return topic
    
    # ---- 多包评分相关 ----
    
    def list_unscored_by_package(
        self,
        package_name: str,
        limit: Optional[int] = None,
    ) -> list[Topic]:
        """列出该包还没评分过的论文,按发现时间倒序。
        
        通过 NOT EXISTS 子查询过滤掉 paper_scores 表里已有该包记录的论文。
        """
        with get_session() as s:
            score_exists = exists().where(
                and_(
                    PaperScore.paper_source == Topic.source,
                    PaperScore.paper_source_id == Topic.source_id,
                    PaperScore.package_name == package_name,
                )
            )
            stmt = (
                select(Topic)
                .where(not_(score_exists))
                .order_by(Topic.discovered_at.desc())
            )
            if limit:
                stmt = stmt.limit(limit)
            return list(s.exec(stmt))
    
    def save_package_score(
        self,
        source: str,
        source_id: str,
        package_name: str,
        score: float,
        reason: Optional[str] = None,
    ) -> Optional[PaperScore]:
        """UPSERT: 该包已评过分就更新,否则新增。"""
        with get_session() as s:
            stmt = select(PaperScore).where(
                PaperScore.paper_source == source,
                PaperScore.paper_source_id == source_id,
                PaperScore.package_name == package_name,
            )
            existing = s.exec(stmt).first()
            
            if existing:
                existing.score = score
                existing.reason = reason
                existing.scored_at = datetime.utcnow()
                s.add(existing)
                s.commit()
                s.refresh(existing)
                return existing
            
            new_score = PaperScore(
                paper_source=source,
                paper_source_id=source_id,
                package_name=package_name,
                score=score,
                reason=reason,
            )
            s.add(new_score)
            s.commit()
            s.refresh(new_score)
            return new_score
    
    def get_package_scores(
        self,
        source: str,
        source_id: str,
    ) -> dict[str, PaperScore]:
        """返回某篇论文在所有包里的评分,key 是包名。"""
        with get_session() as s:
            stmt = select(PaperScore).where(
                PaperScore.paper_source == source,
                PaperScore.paper_source_id == source_id,
            )
            rows = list(s.exec(stmt))
            return {row.package_name: row for row in rows}