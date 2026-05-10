"""加载用户研究背景文档。"""
from pathlib import Path
from typing import Optional

from autotuber.config import PROJECT_ROOT


USER_CONTEXT_DIR = PROJECT_ROOT / "data" / "user_context"
DEFAULT_PROFILE_PATH = USER_CONTEXT_DIR / "research_profile.md"


def load_user_context(path: Optional[Path] = None) -> Optional[str]:
    """读取用户研究档案。
    
    默认读 data/user_context/research_profile.md。
    文件不存在返回 None(用户可以选择不写,系统降级到无个性化模式)。
    """
    target = path or DEFAULT_PROFILE_PATH
    if not target.exists():
        return None
    content = target.read_text(encoding="utf-8").strip()
    return content if content else None  # 空文件也当不存在