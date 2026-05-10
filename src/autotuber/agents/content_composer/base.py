"""
ContentComposer 共享类型定义。

不同的 composer(论文/吐槽/技术分享)会输入不同的数据,
但产出统一格式 GeneratedContent,方便后续统一处理打包/发布。
"""
from pydantic import BaseModel


class GeneratedContent(BaseModel):
    """LLM 生成的笔记草稿。
    
    title_candidates: 3 个候选标题,后续用户从中选 1
    body: 笔记正文(已经是中文小红书风格)
    tags: 推荐的话题标签
    """
    title_candidates: list[str]
    body: str
    tags: list[str]