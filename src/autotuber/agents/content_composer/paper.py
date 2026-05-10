"""
XhsPaperComposer:把 DeepReading 转成小红书笔记草稿(GeneratedContent)。

注意:这个 composer 不再直接消费 Paper,而是消费 DeepReading。
论文理解工作已经被 PaperReader 做完,本 composer 只做"社交化改写"。
"""
import asyncio
import json

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.llm.base import ChatMessage, ChatRequest
from autotuber.llm.router import LLMRouter, TaskComplexity
from autotuber.agents.paper_reader.base import DeepReading
from autotuber.agents.content_composer.base import GeneratedContent


PROMPTS_DIR = PROJECT_ROOT / "prompts" / "paper_composer" / "v1"


class XhsPaperComposer:
    """DeepReading → 小红书笔记草稿。"""
    
    def __init__(self, router: LLMRouter):
        self.router = router
        self._tpl_body = (PROMPTS_DIR / "body_writer.txt").read_text(encoding="utf-8")
        self._tpl_title = (PROMPTS_DIR / "title_generator.txt").read_text(encoding="utf-8")
        self._tpl_tag = (PROMPTS_DIR / "tag_generator.txt").read_text(encoding="utf-8")
    
    async def compose(self, reading: DeepReading) -> GeneratedContent:
        logger.info(f"开始小红书改写: {reading.one_line_summary[:30]}...")
        
        # Step 1: 正文
        body = await self._write_body(reading)
        logger.info(f"正文生成完成,{len(body)} 字")
        
        # Step 2 & 3: 标题 + 标签并行
        titles, tags = await asyncio.gather(
            self._generate_titles(body),
            self._generate_tags(reading.paper_title, body),
        )
        logger.info(f"小红书改写完成: {len(titles)} 标题, {len(tags)} 标签")
        
        return GeneratedContent(
            title_candidates=titles,
            body=body,
            tags=tags,
        )
    
    # ─── 私有步骤 ───
    
    async def _write_body(self, reading: DeepReading) -> str:
        # 把 list 形式的 contributions 转成 markdown 子弹列表
        contributions_md = "\n".join(f"- {c}" for c in reading.key_contributions)
        
        prompt = self._tpl_body.format(
            one_line_summary=reading.one_line_summary,
            motivation=reading.motivation,
            contributions_list=contributions_md,
            methodology=reading.methodology,
            results_highlight=reading.results_highlight,
            limitations=reading.limitations,
            raw_thoughts=reading.raw_thoughts,
        )
        
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.85,
                max_tokens=800,
            ),
            complexity=TaskComplexity.NORMAL,
        )
        return resp.content.strip()
    
    async def _generate_titles(self, body: str) -> list[str]:
        prompt = self._tpl_title.format(body=body)
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.9,
                max_tokens=300,
                response_format="json",
            ),
            complexity=TaskComplexity.SIMPLE,
        )
        data = self._parse_json(resp.content)
        return data.get("titles", [])
    
    async def _generate_tags(self, title: str, body: str) -> list[str]:
        prompt = self._tpl_tag.format(title=title, body=body)
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.5,
                max_tokens=200,
                response_format="json",
            ),
            complexity=TaskComplexity.SIMPLE,
        )
        data = self._parse_json(resp.content)
        return data.get("tags", [])
    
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
            raise ValueError(f"JSON 解析失败: {e}\n内容: {text[:200]}")


# 向后兼容别名:旧代码用 PaperComposer 这个名字也能跑
# 一段过渡期后可以删掉
PaperComposer = XhsPaperComposer