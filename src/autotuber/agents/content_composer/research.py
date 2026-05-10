"""
ResearchComposer:把 DeepReading 渲染成 markdown 研究报告。

注意:本 composer 不调用 LLM。DeepReading 已经是结构化中文内容,
直接编排到 markdown 模板即可。把 LLM 的事情留给 reader 做。
"""
from datetime import datetime
from pathlib import Path

from loguru import logger

from autotuber.config import PROJECT_ROOT
from autotuber.agents.paper_reader.base import DeepReading
from autotuber.agents.content_composer.base import ResearchReport


OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "research"


class ResearchComposer:
    """DeepReading → markdown 研究报告 + 落盘。"""
    
    def __init__(self):
        # 启动时确保输出目录存在,免得运行时再 mkdir
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    def compose(self, reading: DeepReading) -> ResearchReport:
        """同步方法,无 LLM 调用,执行很快。"""
        logger.info(f"渲染研究报告: {reading.one_line_summary[:30]}...")
        
        markdown = self._render(reading)
        file_path = self._save(reading, markdown)
        
        logger.info(f"报告已保存到 {file_path}")
        
        return ResearchReport(
            paper_source_id=reading.paper_source_id,
            title=reading.paper_title,
            markdown=markdown,
            file_path=str(file_path),
            cost_cny=0.0,
        )
    
    def _render(self, reading: DeepReading) -> str:
        """模板渲染 markdown,无 LLM。"""
        # 把 contributions list 变成有序列表
        contributions_md = "\n".join(
            f"{i}. {c}" for i, c in enumerate(reading.key_contributions, 1)
        )
        
        # 个人相关性段落:Phase C 加完才有内容,现在为 None 就跳过
        relevance_section = ""
        if reading.personal_relevance:
            relevance_section = (
                f"\n## 与我的研究的关系\n\n{reading.personal_relevance}\n"
            )
        
        date_str = datetime.now().strftime("%Y-%m-%d")
        
        # 主体 markdown 模板
        # 用三引号字符串就是 markdown 模板,Python 自动处理换行
        return f"""# {reading.paper_title}

*{reading.paper_source} · {reading.paper_source_id} · {date_str} 阅读*

## 一句话总结

{reading.one_line_summary}

## 研究动机

{reading.motivation}

## 核心贡献

{contributions_md}

## 方法

{reading.methodology}

## 实验亮点

{reading.results_highlight}

## 局限

{reading.limitations}

## 研究员评论

{reading.raw_thoughts}
{relevance_section}
---

*reader: {reading.reader_provider} / {reading.reader_model} · 阅读成本 ¥{reading.cost_cny:.4f}*
"""
    
    def _save(self, reading: DeepReading, markdown: str) -> Path:
        """落盘到 data/outputs/research/。"""
        date_str = datetime.now().strftime("%Y%m%d")
        # 文件名:日期_源_ID.md(可读 + 可排序)
        filename = f"{date_str}_{reading.paper_source}_{reading.paper_source_id}.md"
        file_path = OUTPUT_DIR / filename
        file_path.write_text(markdown, encoding="utf-8")
        return file_path