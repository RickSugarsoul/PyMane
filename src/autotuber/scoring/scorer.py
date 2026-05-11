"""
PaperScorer:综合多维度对论文打分。

调用方式:
    scorer = PaperScorer(router)
    card = await scorer.score(paper, user_context, threshold=60)
"""
import json

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.llm.base import ChatMessage, ChatRequest
from autotuber.llm.router import LLMRouter, TaskComplexity
from autotuber.sources.base import Paper

from autotuber.scoring.base import (
    ScoreCard, WEIGHTS_PUBLISHED, WEIGHTS_ARXIV_ONLY,
)
from autotuber.scoring.github_checker import (
    extract_github_signal, check_github_alive,
)
from autotuber.scoring.conference import detect_conference
from autotuber.scoring.lab_matcher import match_top_labs


PROMPTS_DIR = PROJECT_ROOT / "prompts" / "paper_scorer" / "v1"


class PaperScorer:
    """综合打分器。组合规则信号(便宜)和 LLM 相关性(贵)。"""
    
    def __init__(self, router: LLMRouter):
        self.router = router
        self._tpl_relevance = (
            PROMPTS_DIR / "relevance_score.txt"
        ).read_text(encoding="utf-8")
    
    async def score(
        self,
        paper: Paper,
        user_context: str,
        threshold: int = 60,
    ) -> ScoreCard:
        """对一篇论文打分。"""
        logger.info(f"开始打分: {paper.title[:50]}...")
        
        card = ScoreCard(
            paper_source_id=paper.source_id,
            paper_title=paper.title,
            threshold=threshold,
        )
        
        # 1. 顶会信号 → 决定权重方案
        conf = detect_conference(paper)
        card.is_published = conf is not None
        card.conference_name = conf
        weights = WEIGHTS_PUBLISHED if card.is_published else WEIGHTS_ARXIV_ONLY
        card.weights_used = weights
        
        # 2. 知名机构匹配(0 或 100,二值)
        labs = match_top_labs(paper)
        card.matched_labs = labs
        card.lab_score = 100.0 if labs else 0.0
        
        # 3. GitHub
        from autotuber.scoring.github_checker import extract_github_signal

        github_url, github_kind = extract_github_signal(paper)
        card.github_url = github_url

        if github_kind == "repo":
            # github.com/owner/repo —— 调 API 验证
            alive, err = await check_github_alive(github_url)
            card.github_alive = alive
            card.github_score = 100.0 if alive else 30.0
            if err:
                logger.warning(f"GitHub 检查 {github_url}: {err}")
        elif github_kind == "pages":
            # xxx.github.io —— 项目页存在,强信号但没验证,给 80
            card.github_alive = True
            card.github_score = 80.0
        else:
            card.github_score = 0.0
        
        # 4. LLM 相关性(最贵,单独一次 LLM 调用)
        relevance_0_100, reason, llm_cost = await self._score_relevance(
            paper, user_context
        )
        card.relevance_score = relevance_0_100
        card.relevance_reason = reason
        card.cost_cny = llm_cost
        
        # 5. 加权求和
        card.final_score = (
            weights["relevance"] * card.relevance_score
            + weights["github"] * card.github_score
            + weights["lab"] * card.lab_score
        )
        card.pass_threshold = card.final_score >= threshold
        
        logger.info(
            f"打分完成: {card.final_score:.1f}/100 "
            f"({'✓' if card.pass_threshold else '✗'} 阈值 {threshold}) | "
            f"R={card.relevance_score:.0f} G={card.github_score:.0f} L={card.lab_score:.0f}"
        )
        return card
    
    async def _score_relevance(
        self, paper: Paper, user_context: str
    ) -> tuple[float, str, float]:
        """LLM 给相关性 1-10 分 + 一句话理由。返回 (score_0_100, reason, cost)。"""
        prompt = self._tpl_relevance.format(
            user_context=user_context,
            title=paper.title,
            abstract=paper.abstract,
            authors=", ".join(paper.authors[:5]),
        )
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.3,        # 评分要稳定,温度低
                max_tokens=300,
                response_format="json",
            ),
            complexity=TaskComplexity.SIMPLE,
        )
        data = self._parse_json(resp.content)
        score_1_10 = float(data.get("score", 0))
        reason = data.get("reason", "(无理由)")
        # 1-10 分缩放到 0-100
        return score_1_10 * 10, reason, resp.cost_cny
    
    @staticmethod
    def _parse_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"评分 JSON 解析失败: {e}\n{text[:200]}")