"""
PaperReader:把一篇 Paper 转成 DeepReading。

这是论文理解的统一入口,所有需要"理解一篇论文"的下游(小红书发布 /
研究组报告 / 知识库收录 / 推荐系统打分等)都从它的输出消费。
"""
import json
from pathlib import Path
from typing import Optional

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.llm.base import ChatMessage, ChatRequest
from autotuber.llm.router import LLMRouter, TaskComplexity
from autotuber.sources.base import Paper
from autotuber.agents.paper_reader.base import DeepReading


PROMPTS_DIR = PROJECT_ROOT / "prompts" / "paper_reader" / "v1"


class PaperReader:
    """论文 → 深度阅读笔记。
    
    当前实现只用摘要,future work:可以下载 PDF 全文做更深的阅读。
    user_context 参数为 Phase C 预留,现在传任何值都被忽略。
    """
    
    def __init__(self, router: LLMRouter):
        self.router = router
        self._tpl_deep_read = (PROMPTS_DIR / "deep_read.txt").read_text(encoding="utf-8")
    
    async def read(
        self,
        paper: Paper,
        user_context: Optional[str] = None,  # Phase C 用,现在忽略
    ) -> DeepReading:
        """主入口。"""
        logger.info(f"开始深度阅读: {paper.title[:50]}...")
        
        prompt = self._tpl_deep_read.format(
            title=paper.title,
            authors=", ".join(paper.authors[:5]),
            categories=", ".join(paper.categories),
            published=paper.published_at.strftime("%Y-%m") if paper.published_at else "未知",
            abstract=paper.abstract,
        )
        
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.5,        # 客观理解用低温度
                max_tokens=2000,        # 完整 JSON 比较长
                response_format="json",
            ),
            complexity=TaskComplexity.NORMAL,
        )
        
        # 解析 JSON
        data = self._parse_json(resp.content)
        
        # 组装 DeepReading
        reading = DeepReading(
            paper_source=paper.source,
            paper_source_id=paper.source_id,
            paper_title=paper.title,
            one_line_summary=data.get("one_line_summary", ""),
            motivation=data.get("motivation", ""),
            key_contributions=data.get("key_contributions", []),
            methodology=data.get("methodology", ""),
            results_highlight=data.get("results_highlight", ""),
            limitations=data.get("limitations", ""),
            raw_thoughts=data.get("raw_thoughts", ""),
            reader_provider=resp.provider,
            reader_model=resp.model,
            cost_cny=resp.cost_cny,
        )
        
        logger.info(
            f"深读完成: {len(reading.key_contributions)} 个 contribution, "
            f"raw_thoughts {len(reading.raw_thoughts)} 字, "
            f"花费 ¥{reading.cost_cny:.4f}"
        )
        return reading
    
    @staticmethod
    def _parse_json(text: str) -> dict:
        """容错解析 LLM 返回的 JSON。"""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"PaperReader 返回 JSON 解析失败: {e}\n原始内容:\n{text[:300]}"
            )