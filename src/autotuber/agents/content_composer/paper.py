"""
PaperComposer:把一篇论文(Paper)转成小红书笔记草稿(GeneratedContent)。

核心流程:
1. 用论文信息渲染 body_writer prompt → LLM 生成正文
2. 用正文渲染 title_generator prompt → LLM 生成 3 个标题
3. 用正文+标题渲染 tag_generator prompt → LLM 生成标签
   (步骤 2 和 3 用 asyncio.gather 并行)
"""
import asyncio
import json
from pathlib import Path

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.llm.base import ChatMessage, ChatRequest
from autotuber.llm.router import LLMRouter, TaskComplexity
from autotuber.sources.base import Paper
from autotuber.agents.content_composer.base import GeneratedContent


# 当前用 v1 版本的 prompt
PROMPTS_DIR = PROJECT_ROOT / "prompts" / "paper_composer" / "v1"


class PaperComposer:
    """论文 → 小红书笔记草稿。"""
    
    def __init__(self, router: LLMRouter):
        self.router = router
        # 启动时一次性加载所有 prompt 模板,避免每次调用都读盘
        self._tpl_body = (PROMPTS_DIR / "body_writer.txt").read_text(encoding="utf-8")
        self._tpl_title = (PROMPTS_DIR / "title_generator.txt").read_text(encoding="utf-8")
        self._tpl_tag = (PROMPTS_DIR / "tag_generator.txt").read_text(encoding="utf-8")
    
    async def compose(self, paper: Paper) -> GeneratedContent:
        """主入口:接收 Paper,返回 GeneratedContent。"""
        logger.info(f"开始为论文生成笔记: {paper.title[:50]}...")
        
        # Step 1: 必须先有正文(标题和标签都依赖它)
        body = await self._write_body(paper)
        logger.info(f"正文生成完成,{len(body)} 字")
        
        # Step 2 & 3: 标题和标签可以并行
        # asyncio.gather 同时启动两个 coroutine,等两个都完成才往下走
        titles, tags = await asyncio.gather(
            self._generate_titles(body),
            self._generate_tags(paper.title, body),
        )
        logger.info(f"生成完成: {len(titles)} 标题候选, {len(tags)} 标签")
        
        return GeneratedContent(
            title_candidates=titles,
            body=body,
            tags=tags,
        )
    
    # ─── 私有步骤 ───
    
    async def _write_body(self, paper: Paper) -> str:
        prompt = self._tpl_body.format(
            title=paper.title,
            authors=", ".join(paper.authors[:5]),
            categories=", ".join(paper.categories),
            published=paper.published_at.strftime("%Y-%m") if paper.published_at else "未知",
            abstract=paper.abstract,
        )
        
        resp = await self.router.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.85,   # 创作类任务,温度高一些
                max_tokens=800,     # 380 字中文 ≈ 600 token,留余量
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
                response_format="json",  # 强制 JSON 输出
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
                temperature=0.5,    # 标签更偏确定性,低温
                max_tokens=200,
                response_format="json",
            ),
            complexity=TaskComplexity.SIMPLE,
        )
        data = self._parse_json(resp.content)
        return data.get("tags", [])
    
    @staticmethod
    def _parse_json(text: str) -> dict:
        """容错解析 LLM 返回的 JSON。
        
        DeepSeek JSON 模式下输出本应已经合法,
        但偶尔模型还是会包 markdown ``` 围栏,所以做一层清洗。
        """
        text = text.strip()
        
        # 去掉 markdown code fence 围栏
        if text.startswith("```"):
            lines = text.split("\n")
            # 跳过开头围栏
            lines = lines[1:]
            # 去掉末尾围栏(如果有)
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines)
        
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"LLM 返回的 JSON 解析失败: {e}\n"
                f"原始内容前 200 字符:\n{text[:200]}"
            )