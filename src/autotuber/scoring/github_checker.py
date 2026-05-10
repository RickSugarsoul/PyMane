"""GitHub URL 抽取 + repo 存活检查(异步)。"""
import re
from typing import Optional

import httpx
from loguru import logger

from autotuber.sources.base import Paper


# 匹配 https://github.com/owner/repo 格式
# [\w.-]+ 是 owner/repo 名(字母数字下划线中划线点)
GITHUB_URL_PATTERN = re.compile(
    r"https?://github\.com/([\w.-]+)/([\w.-]+)",
    re.IGNORECASE,
)


def extract_github_url(paper: Paper) -> Optional[str]:
    """从论文 metadata 中提取 GitHub URL。
    
    搜索 abstract、comments、journal_ref 三个字段。
    返回规范化的 URL,没找到返回 None。
    """
    text_corpus = " ".join([
        paper.abstract or "",
        paper.comments or "",
        paper.journal_ref or "",
    ])
    
    match = GITHUB_URL_PATTERN.search(text_corpus)
    if not match:
        return None
    
    owner = match.group(1)
    # 去掉 repo 名末尾可能的标点(如 'repo.', 'repo,')
    repo = match.group(2).rstrip(".,;:!?)")
    return f"https://github.com/{owner}/{repo}"


async def check_github_alive(url: str) -> tuple[bool, Optional[str]]:
    """检查 GitHub repo 是否存在且非空。
    
    用 GitHub 公共 API,匿名访问,无需 token。
    匿名限流是每小时 60 次,我们一天最多打分几篇,完全够。
    
    返回 (alive, error_msg)。
    """
    match = GITHUB_URL_PATTERN.search(url)
    if not match:
        return False, "URL 格式不对"
    
    owner = match.group(1)
    repo = match.group(2).rstrip(".,;:!?)")
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                api_url,
                headers={"Accept": "application/vnd.github+json"},
            )
    except httpx.HTTPError as e:
        return False, f"网络错误: {e}"
    
    if resp.status_code == 404:
        return False, "repo 不存在(可能私有或已删除)"
    if resp.status_code == 403:
        return False, "GitHub API 限流(每小时 60 次)"
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}"
    
    data = resp.json()
    # GitHub API 的 size 字段是 KB,空 repo 是 0
    if data.get("size", 0) == 0:
        return False, "repo 是空的"
    
    return True, None