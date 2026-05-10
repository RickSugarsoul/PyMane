"""知名机构匹配。

策略:
- 英文机构名:用 \b 单词边界,避免 'mit' 匹配 'submit'
- 中文机构名:直接 substring(中文没有词边界)

LIMITATION: arxiv API 经常不返回作者 affiliation,我们只能在
abstract + 作者列表 文本里搜机构名。一些论文不在 abstract 里
提自己机构,所以会漏。Phase E 改进。
"""
import re

from autotuber.sources.base import Paper


# 知名机构关键词列表
TOP_LABS = [
    # 美国 学术
    "MIT", "Stanford", "Berkeley", "CMU", "Carnegie Mellon",
    "Princeton", "Harvard", "Yale", "Columbia",
    "UCLA", "UCSD", "UCSB", "Caltech", "UPenn", "NYU", "Cornell",
    
    # 美国 工业
    "Google", "DeepMind", "Google Research",
    "OpenAI", "Anthropic",
    "Meta AI", "FAIR", "Facebook AI",  # 注意:不要单独写 "Meta",太容易撞 metadata
    "Microsoft Research", "MSR",
    "Adobe Research",
    "NVIDIA Research", "IBM Research",
    
    # 中国 学术
    "Tsinghua", "清华",
    "Peking University", "PKU", "北京大学",
    "Nanjing University", "NJU", "南京大学",
    "Shanghai Jiao Tong", "SJTU", "上海交通",
    "Zhejiang University", "ZJU", "浙江大学",
    "USTC", "Fudan", "复旦",
    "HKUST", "CUHK", "HKU",
    "Harbin Institute of Technology",  # HIT 拼全,避免 'hit' 误命中
    "Shandong University",             # SDU 同理
    "Shandong University", "SDU", "山东大学", 
    "Harbin Institute of Technology", "HIT", "哈尔滨工业大学",
    "Qilu University of Technology", "QLU", "齐鲁工业大学",
    "Shandong Computer Science Center", "SCSC", "山东省计算中心",
    
    # 中科院体系
    "Chinese Academy of Sciences", "中国科学院", "中科院", "CASIA",
    
    # 知名 lab / 公司
    "MMLab", "OpenGVLab", "Shanghai AI Lab",
    "ByteDance", "字节跳动",
    "SenseTime", "商汤",
    "Tencent AI", "腾讯",  # "Tencent" 单独可能撞别的,加 "AI" 更准
    "Alibaba", "阿里巴巴",
    "Baidu Research", "百度",
    "Huawei", "华为",
    "Kuaishou", "快手",
]


def _is_chinese(s: str) -> bool:
    """字符串是否包含中文字符。"""
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def _build_matcher(lab: str):
    """为一个机构名构造匹配函数。
    
    英文用 \b 单词边界,中文用 substring。
    """
    if _is_chinese(lab):
        # 中文:大小写不敏感(虽然中文无所谓) substring
        target = lab
        return lambda text: target in text
    else:
        # 英文:\b 单词边界 + case insensitive
        # re.escape 处理可能的特殊字符(如 .、+ 等)
        pattern = re.compile(rf"\b{re.escape(lab)}\b", re.IGNORECASE)
        return lambda text: bool(pattern.search(text))


# 启动时一次性把所有 lab 编译成 matcher,避免每次调用重复编译
_LAB_MATCHERS = [(lab, _build_matcher(lab)) for lab in TOP_LABS]


def match_top_labs(paper: Paper) -> list[str]:
    """检查论文里是否提到了知名机构。"""
    text_corpus = " ".join([
        paper.abstract or "",
        ", ".join(paper.authors) if paper.authors else "",
        paper.comments or "",
    ])
    
    # 大小写不敏感(英文)+中文原样
    matches = []
    seen = set()
    for lab, matcher in _LAB_MATCHERS:
        if matcher(text_corpus):
            key = lab.lower()
            if key not in seen:
                seen.add(key)
                matches.append(lab)
    
    return matches