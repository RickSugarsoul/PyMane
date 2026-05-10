"""
Paper 本地缓存。

避免重复抓取同一篇论文(对 arXiv 友好 + 加速测试 + 限流保护)。
缓存文件 JSON 格式,落在 data/cache/papers/。
"""
import json
from pathlib import Path
from typing import Optional

from autotuber.config import PROJECT_ROOT
from autotuber.sources.base import Paper


CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "papers"


class PaperCache:
    """以 (source, source_id) 为 key 的本地文件缓存。"""
    
    def __init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    def _path(self, source: str, source_id: str) -> Path:
        # 文件名规范化:source_id 可能含 '/' 等不能做文件名的字符
        safe_id = source_id.replace("/", "_").replace("\\", "_")
        return CACHE_DIR / f"{source}_{safe_id}.json"
    
    def get(self, source: str, source_id: str) -> Optional[Paper]:
        """命中返回 Paper,未命中返回 None。"""
        path = self._path(source, source_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Paper.model_validate 会重建带 datetime 等类型的对象
            return Paper.model_validate(data)
        except Exception:
            # 缓存文件损坏,假装没有,让上层重新抓
            return None
    
    def put(self, paper: Paper) -> None:
        """存入缓存。"""
        path = self._path(paper.source, paper.source_id)
        # model_dump_json 自动把 datetime 等序列化成 JSON 兼容格式
        path.write_text(
            paper.model_dump_json(indent=2),
            encoding="utf-8",
        )