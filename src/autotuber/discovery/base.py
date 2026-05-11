"""Discovery 抽象层。"""
from abc import ABC, abstractmethod

from autotuber.sources.base import Paper


class BaseDiscovery(ABC):
    """所有论文发现源(HF Daily / arxiv latest / OpenReview...)的接口。"""
    
    @property
    @abstractmethod
    def discovery_name(self) -> str:
        """标识字符串,用于入库时记录 discovered_via。"""
        ...
    
    @abstractmethod
    async def discover(self) -> list[Paper]:
        """返回候选 Paper 列表。
        
        实现需自行处理:
        - 从外部源(API/HTML)拉数据
        - 转成 Paper 对象(可能复用其他 Source 帮助完成)
        - 失败应记录并返回部分成功的结果(不应抛异常导致整个 orchestrator 中断)
        """
        ...