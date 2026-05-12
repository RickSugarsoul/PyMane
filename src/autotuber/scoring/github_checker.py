"""GitHub URL 抽取 + repo 存活检查。"""
import os
import re
from typing import Optional

import httpx
from loguru import logger

from autotuber.sources.base import Paper


# github.com/owner/repo - 可以 API 验证
GITHUB_URL_PATTERN = re.compile(
    r"https?://github\.com/([\w.-]+)/([\w.-]+)",
    re.IGNORECASE,
)
# xxx.github.io - GitHub Pages 项目页(无法直接 API 验证,但是强信号)
GITHUB_IO_PATTERN = re.compile(
    r"https?://([a-zA-Z0-9][\w-]*)\.github\.io(?:/([\w.-]+))?",
    re.IGNORECASE,
)


def extract_github_signal(paper: Paper) -> tuple[Optional[str], Optional[str]]:
    """提取 GitHub 信号。
    
    返回 (url, kind):
    - ("https://github.com/owner/repo", "repo") - 可验证
    - ("https://xxx.github.io", "pages")        - 项目页,认为有开源但无法验证
    - (None, None) - 完全没有
    """
    text = " ".join([
        paper.abstract or "",
        paper.comments or "",
        paper.journal_ref or "",
    ])
    
    # 优先 github.com/owner/repo
    m = GITHUB_URL_PATTERN.search(text)
    if m:
        owner = m.group(1)
        repo = m.group(2).rstrip(".,;:!?)")
        return f"https://github.com/{owner}/{repo}", "repo"
    
    # 次选 xxx.github.io
    m = GITHUB_IO_PATTERN.search(text)
    if m:
        subdomain = m.group(1)
        path = m.group(2)
        if path:
            return f"https://{subdomain}.github.io/{path}", "pages"
        return f"https://{subdomain}.github.io", "pages"
    
    return None, None


def extract_github_url(paper: Paper) -> Optional[str]:
    """向后兼容接口:返回主 GitHub URL 或 None。"""
    url, _ = extract_github_signal(paper)
    return url


async def check_github_alive(url: str) -> tuple[bool, Optional[str]]:
    """检查 github.com/owner/repo 是否存在且非空。
    
    注意:只支持 github.com 域名的 URL(项目页 .github.io 不能直接验证)。
    """
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("AUTOTUBER_GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    
    match = GITHUB_URL_PATTERN.search(url)
    if not match:
        return False, "URL 格式不对"
    
    owner = match.group(1)
    repo = match.group(2).rstrip(".,;:!?)")
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(api_url, headers=headers)
    except httpx.HTTPError as e:
        err = str(e) or repr(e) or type(e).__name__
        return False, f"网络错误({type(e).__name__}): {err}"
    
    if resp.status_code == 404:
        return False, "repo 不存在(可能私有或已删除)"
    if resp.status_code == 403:
        return False, "GitHub API 限流"
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}"
    
    data = resp.json()
    if data.get("size", 0) == 0:
        return False, "repo 是空的"
    
    return True, None