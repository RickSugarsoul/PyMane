"""知名机构匹配。

LIMITATION: arxiv API 经常不返回作者 affiliation,我们只能在
abstract 文本里搜机构名(粗糙但简单)。Phase E 改进。
"""
from autotuber.sources.base import Paper


# 知名机构关键词列表(可根据需要扩展)
TOP_LABS = [
    # 美国 学术
    "MIT", "Stanford", "Berkeley", "CMU", "Carnegie Mellon",
    "Princeton", "Harvard", "Yale", "Columbia",
    "UCLA", "UCSD", "UCSB", "Caltech", "UPenn", "NYU", "Cornell",
    
    # 美国 工业
    "Google", "DeepMind", "Google Research",
    "OpenAI", "Anthropic",
    "Meta", "FAIR", "Facebook AI",
    "Microsoft Research", "MSR",
    "Apple", "Adobe Research",
    "NVIDIA Research", "IBM Research",
    
    # 中国 学术
    "Tsinghua", "清华",
    "Peking University", "PKU", "北京大学",
    "Nanjing University", "NJU", "南京大学",
    "Shanghai Jiao Tong", "SJTU", "上海交通",
    "Zhejiang University", "ZJU", "浙江大学",
    "USTC", "Fudan", "复旦",
    "HKUST", "CUHK", "HKU",
    "Shandong University", "SDU", "山东大学", 
    "Harbin Institute of Technology", "HIT", "哈尔滨工业大学",
    "Qilu University of Technology", "QLU", "齐鲁工业大学",
    "Shandong Computer Science Center", "SCSC", "山东省计算中心",
    
    # 中科院体系
    "Chinese Academy of Sciences", "中国科学院", "中科院", "CASIA",
    
    # 知名 lab/公司
    "MMLab", "OpenGVLab", "Shanghai AI Lab",
    "ByteDance", "字节跳动",
    "SenseTime", "商汤",
    "Tencent", "腾讯",
    "Alibaba", "阿里巴巴",
    "Baidu", "百度",
    "Huawei", "华为",
    "Kuaishou", "快手",
]


def match_top_labs(paper: Paper) -> list[str]:
    """检查论文里是否提到了知名机构。
    
    返回匹配到的机构名列表(去重保序)。
    
    LIMITATION: 不返回 affiliation 时只能搜 abstract,会漏掉。
    一些论文不在 abstract 里提自己机构。Phase E 改进。
    """
    text_corpus = " ".join([
        paper.abstract or "",
        ", ".join(paper.authors) if paper.authors else "",
        paper.comments or "",
    ])
    text_lower = text_corpus.lower()
    
    # 大小写不敏感匹配 + 去重
    seen = set()
    deduped = []
    for lab in TOP_LABS:
        if lab.lower() in text_lower:
            key = lab.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(lab)
    
    return deduped