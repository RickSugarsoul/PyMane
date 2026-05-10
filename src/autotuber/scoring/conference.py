"""顶会信号检测:从论文 metadata 判断是否被顶会接收。"""
import re
from typing import Optional

from autotuber.sources.base import Paper


# 顶会名称 + 年份的正则模式
# \b 是单词边界,\d{4} 是 4 位年份
CONFERENCE_PATTERNS = {
    "ICLR":     r"\bICLR\s*\d{4}\b",
    "NeurIPS":  r"\b(?:NeurIPS|NIPS)\s*\d{4}\b",
    "CVPR":     r"\bCVPR\s*\d{4}\b",
    "ICCV":     r"\bICCV\s*\d{4}\b",
    "ECCV":     r"\bECCV\s*\d{4}\b",
    "ICML":     r"\bICML\s*\d{4}\b",
    "ACL":      r"\bACL\s*\d{4}\b",
    "EMNLP":    r"\bEMNLP\s*\d{4}\b",
    "AAAI":     r"\bAAAI\s*\d{4}\b",
    "IJCAI":    r"\bIJCAI\s*\d{4}\b",
    "SIGGRAPH": r"\bSIGGRAPH\s*\d{4}\b",
    "MICCAI":   r"\bMICCAI\s*\d{4}\b",
    "WWW":      r"\bWWW\s*\d{4}\b",
    "KDD":      r"\bKDD\s*\d{4}\b",
}


def detect_conference(paper: Paper) -> Optional[str]:
    """检测论文是否被顶会接收。
    
    返回会议名称(含年份),如 "ICLR 2026"。未发表则返回 None。
    
    检测来源:论文的 comments 字段和 journal_ref 字段(arxiv 元数据)。
    作者通常会在 comments 里写 "Accepted at NeurIPS 2025" 之类。
    """
    text_corpus = " ".join([
        paper.comments or "",
        paper.journal_ref or "",
    ])
    
    for _name, pattern in CONFERENCE_PATTERNS.items():
        match = re.search(pattern, text_corpus, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    
    return None