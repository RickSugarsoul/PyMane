"""ResearchPackage:研究包对象。"""
import tomllib
from pathlib import Path
from typing import Optional

from loguru import logger

from autotuber.sources.arxiv import ArxivSource
from autotuber.sources.base import Paper


def _read_id_list(path: Path) -> list[str]:
    """读取一行一个 ID 的文本文件,跳过 # 注释和空行。"""
    if not path.exists():
        return []
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 行内注释:  2506.05328   # AV-Reasoner  → 取前面的
        if "#" in line:
            line = line.split("#")[0].strip()
        if line:
            ids.append(line)
    return ids


class ResearchPackage:
    """一个研究包:你研究方向的完整描述。
    
    包含:
    - notes:你的研究方向 + 当前进度(自由文本)
    - keywords:arxiv 搜索关键词
    - core_papers:核心参考论文(IDs)
    - reference_papers:关联参考论文(IDs)
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        is_default: bool,
        notes: str,
        keywords: list[str],
        core_paper_ids: list[str],
        reference_paper_ids: list[str],
        package_dir: Path,
    ):
        self.name = name
        self.description = description
        self.is_default = is_default
        self.notes = notes
        self.keywords = keywords
        self.core_paper_ids = core_paper_ids
        self.reference_paper_ids = reference_paper_ids
        self.package_dir = package_dir
        
        # 论文对象懒加载(第一次访问时调 arxiv,通常命中缓存)
        self._core_papers: Optional[list[Paper]] = None
        self._reference_papers: Optional[list[Paper]] = None
        self._arxiv = ArxivSource()
    
    def get_core_papers(self) -> list[Paper]:
        if self._core_papers is None:
            self._core_papers = self._fetch_papers(self.core_paper_ids, "核心")
        return self._core_papers
    
    def get_reference_papers(self) -> list[Paper]:
        if self._reference_papers is None:
            self._reference_papers = self._fetch_papers(self.reference_paper_ids, "参考")
        return self._reference_papers
    
    def _fetch_papers(self, ids: list[str], label: str) -> list[Paper]:
        papers = []
        for pid in ids:
            try:
                papers.append(self._arxiv.fetch_by_id(pid))
            except Exception as e:
                logger.warning(f"包 {self.name} 加载{label}论文 {pid} 失败: {e}")
        return papers
    
    def to_llm_context(self) -> str:
        """把整个研究包组装成喂给 LLM 的描述字符串。
        
        包括:研究方向 + 核心论文 abstract + 参考论文标题。
        这是 relevance LLM 用来判断"候选论文与本包相关性"的所有依据。
        """
        parts = [
            f"# 研究包: {self.name}",
            f"## 描述",
            self.description,
            "",
            "## 研究方向与当前进度",
            self.notes,
        ]
        
        core = self.get_core_papers()
        if core:
            parts.append("")
            parts.append("## 核心参考论文(直接服务于本研究方向)")
            for p in core:
                parts.append("")
                parts.append(f"### [{p.source_id}] {p.title}")
                # 截 400 字符,够 LLM 理解核心论文是什么的
                abstract = (p.abstract or "").strip()
                parts.append(abstract[:400] + ("..." if len(abstract) > 400 else ""))
        
        refs = self.get_reference_papers()
        if refs:
            parts.append("")
            parts.append("## 关联参考论文(背景/比较/启发来源)")
            for p in refs:
                parts.append(f"- [{p.source_id}] {p.title}")
        
        return "\n".join(parts)
    
    @classmethod
    def from_dir(cls, package_dir: Path) -> "ResearchPackage":
        """从目录加载一个包。"""
        if not package_dir.is_dir():
            raise ValueError(f"包目录不存在: {package_dir}")
        
        # 读元数据
        toml_path = package_dir / "package.toml"
        if not toml_path.exists():
            raise ValueError(f"缺少 package.toml: {toml_path}")
        with open(toml_path, "rb") as f:
            meta = tomllib.load(f)
        
        # 读其他内容
        notes_path = package_dir / "notes.md"
        notes = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
        
        return cls(
            name=meta.get("name", package_dir.name),
            description=meta.get("description", ""),
            is_default=meta.get("is_default", False),
            notes=notes,
            keywords=_read_id_list(package_dir / "keywords.txt"),
            core_paper_ids=_read_id_list(package_dir / "core_papers.txt"),
            reference_paper_ids=_read_id_list(package_dir / "reference_papers.txt"),
            package_dir=package_dir,
        )