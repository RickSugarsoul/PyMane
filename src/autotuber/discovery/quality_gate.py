"""质量硬过滤:决定一篇论文是否值得入库。"""
from typing import Optional

from autotuber.sources.base import Paper
from autotuber.scoring.conference import detect_conference
from autotuber.scoring.github_checker import extract_github_url


class GateResult:
    """质量过滤的结果(数据 + 信号)。"""
    def __init__(
        self,
        passed: bool,
        has_github: bool,
        github_url: Optional[str],
        has_conference: bool,
        conference_name: Optional[str],
        reason: str,
    ):
        self.passed = passed
        self.has_github = has_github
        self.github_url = github_url
        self.has_conference = has_conference
        self.conference_name = conference_name
        self.reason = reason


def passes_quality_gate(paper: Paper) -> GateResult:
    """硬过滤:有 GitHub URL 或 有顶会信号,任一即可。
    
    注意:这里只检测 URL 是否存在,不发起 HTTP 验证 alive。
    alive 检查留给后续 scorer 做(避免发现阶段对每篇都打 GitHub API)。
    """
    github_url = extract_github_url(paper)
    has_github = github_url is not None
    
    conf = detect_conference(paper)
    has_conference = conf is not None
    
    passed = has_github or has_conference
    
    if passed:
        signals = []
        if has_github:
            signals.append(f"GitHub({github_url})")
        if has_conference:
            signals.append(f"顶会({conf})")
        reason = "✓ " + " + ".join(signals)
    else:
        reason = "✗ 无 GitHub URL,无顶会信号"
    
    return GateResult(
        passed=passed,
        has_github=has_github,
        github_url=github_url,
        has_conference=has_conference,
        conference_name=conf,
        reason=reason,
    )