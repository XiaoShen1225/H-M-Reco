"""
召回通道抽象基类

新增通道只需: 继承 AbstractRecallChannel → 实现 recall_one() → 1 行 YAML 注册
"""
from abc import ABC, abstractmethod


class AbstractRecallChannel(ABC):
    """召回通道抽象基类（可插拔架构）

    每个召回通道实现:
      - recall_one(uid, k): 返回 k 个候选 article_id (list[int])
      - recall_many(uids, k): 默认逐用户调用 recall_one，可覆写为批量优化
    """

    channel_name: str = "base"

    @abstractmethod
    def recall_one(self, user_id: str, k: int) -> list:
        """为单个用户召回 k 个候选"""
        ...

    def recall_many(self, user_ids, k: int) -> dict:
        """批量召回（默认逐用户，子类可覆写为批量优化）"""
        result = {}
        for uid in user_ids:
            cands = self.recall_one(int(uid), k)
            if cands:
                result[int(uid)] = cands
        return result

    def __repr__(self):
        return f"{self.__class__.__name__}(channel='{self.channel_name}')"
