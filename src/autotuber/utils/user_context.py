"""加载用户研究档案。

为了向后兼容,load_user_context() 现在返回**默认包的完整 LLM context**。
新代码应该直接用 packages.loader.load_default_package()。
"""
from typing import Optional

from loguru import logger


def load_user_context() -> Optional[str]:
    """加载默认研究包的 LLM context 字符串。
    
    返回 None 表示包加载失败(脚本应该报错退出)。
    """
    try:
        from autotuber.packages.loader import load_default_package
        pkg = load_default_package()
        return pkg.to_llm_context()
    except Exception as e:
        logger.error(f"加载默认包失败: {e}")
        return None