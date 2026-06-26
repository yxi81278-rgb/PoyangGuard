# -*- coding: utf-8 -*-
"""
PoyangGuard - ChromaDB 向量存储（历史案例检索）
=============================================================================

这个文件实现了 RAG（Retrieval-Augmented Generation，检索增强生成）的数据层。

核心概念：什么是 RAG？
  想象你去面试，面试官问了一个问题。你有两种回答方式：
    方式 A：凭记忆回答                          → 纯 LLM
    方式 B：先翻笔记本找到相关内容，再结合回答    → RAG
  
  RAG = 先从知识库检索相关信息 + 再把信息喂给 LLM 生成答案
  这样 LLM 的回答就有了"事实依据"，不容易胡说八道。

在这个项目里：
  - 知识库 = 鄱阳湖历史洪水案例（水位、降雨、结果）
  - 检索 = Node 2 用当前水位去查"历史上类似的情况"
  - 生成 = Node 3 (DeepSeek) 结合历史案例做风险评估

核心技术：ChromaDB
  ChromaDB 是一个轻量级的向量数据库。
  向量的意思：把文字转成一串数字（embedding），语义相近的文字
  在向量空间里距离也近。比如：
    "水位 19.5m 暴雨 炸坝"    →  [0.23, -0.45, 0.78, ...]
    "水位 19.3m 大雨 溃堤"    →  [0.21, -0.43, 0.75, ...]  ← 距离很近！
    "水位 15.0m 晴天 安全"    →  [-0.11, 0.32, -0.55, ...] ← 距离很远！

面试考点：向量数据库 vs 传统数据库
  问：为什么不直接用 SQL 的 WHERE water_level > 19.0？
  答：SQL 只能做精确匹配或范围查询。向量数据库能做"语义相似"查询。
      比如"上游暴雨，水位快速上涨"和"强降雨导致水位飙升"——
      这两句话没有共同关键词，但意思一样。SQL 查不出来，向量数据库可以。
      在防汛场景，历史案例的描述方式千变万化，语义匹配比关键词匹配更可靠。

面试考点：为什么选择 ChromaDB 而不是 Pinecone/Weaviate/Milvus？
  答：ChromaDB 是嵌入式、零配置、Python 原生。适合原型验证和小规模部署。
      Pinecone 是 SaaS，数据要上传云端（防汛数据敏感，不适合）；
      Milvus 功能强但部署重（需要 Docker + etcd），对这个小项目是过度设计。
      选型体现"够用就好"的工程判断——奥卡姆剃刀原则。
"""
from typing import Optional
import chromadb
# chromadb: 向量数据库客户端库
# 安装方式: pip install chromadb
# PersistentClient: 数据存磁盘（重启不丢失）
# Settings: 客户端行为配置

from chromadb.config import Settings
from config import VECTOR_DB_DIR
# VECTOR_DB_DIR: 来自 config.py，默认是 D:\Projects\PoyangGuard\data\chromadb


class CaseStore:
    """
    ChromaDB 案例存储封装类。

    面试考点：为什么封装一层而不是直接调 ChromaDB API？
      答：依赖倒置。Node 代码只依赖 CaseStore 的接口（add_case / search_similar），
          不依赖 ChromaDB 的具体 API。
          以后换成 Pinecone / Milvus / PostgreSQL pgvector，只需改这个类，
          Node 代码一行不动。这是面向接口编程的核心思想。
    
    ChromaDB 的数据模型（理解这三个概念很重要）：
      - Collection: 类似 SQL 的"表"，里面存文档
      - Document:  一段文本（会被自动转成向量）
      - Metadata:  附加的结构化数据（不参与向量搜索，但随结果返回）
    
    为什么要把水位、降雨这些数值放在 Metadata 而不是 Document 里？
      答：Document 用于向量相似度匹配（语义层面），
          Metadata 用于精确过滤和结果展示（结构化层面）。
          比如搜索时用"水位快速上涨"做语义匹配，
          返回结果时直接取 metadata["water_level"] 拿到具体数值，
          不需要再从文本里解析数字。
    """

    def __init__(self):
        """
        初始化 ChromaDB 客户端和 Collection。

        面试考点：PersistentClient vs Client
          问：为什么用 PersistentClient？
          答：PersistentClient 把数据存到磁盘（VECTOR_DB_DIR），进程重启数据还在。
              Client 是内存模式，进程结束数据就没了。
              防汛历史数据需要持久化——你不可能每次启动都重新录入历史案例。
        
        面试考点：get_or_create_collection 的设计
          问：为什么用 get_or_create 而不是 create_collection？
          答：create_collection 第二次调用会报错（Collection 已存在）。
              get_or_create 是幂等操作——无论调用多少次结果都一样。
              这在 Agent 系统中很重要：Agent 可能被多次启动，
              但数据基础设施的初始化应该"重复执行也安全"。
        """
        # 第 1 步：创建持久化客户端
        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR),
            # str() 转换：VECTOR_DB_DIR 是 Path 对象，
            # ChromaDB 需要字符串路径
            settings=Settings(anonymized_telemetry=False),
            # anonymized_telemetry=False: 关闭匿名遥测
            # 防汛系统可能在内网运行，不能往外发数据
        )

        # 第 2 步：获取或创建 Collection
        self.collection = self.client.get_or_create_collection(
            name="flood_cases",
            # Collection 名称——类似 SQL 表名
            metadata={"description": "鄱阳湖历史洪水案例库"},
            # metadata 是给人类看的描述，不影响数据存储
        )

    def add_case(
        self,
        case_id: str,        # 案例唯一ID，如 "20200710_poyang"
        water_level: float,  # 当时水位（米）
        water_change: float, # 水位变化（米/时段）
        rainfall: float,     # 降雨量（mm/h）
        risk_level: str,     # 风险等级：safe/watch/warning/critical
        outcome: str,        # 最终结果，如 "炸坝分洪，2万人转移"
        timestamp: str,      # 时间戳，如 "2020-07-10T08:00:00"
    ):
        """
        向向量数据库添加一条历史案例。

        面试考点：Document 的设计
          问：为什么 Document 用自然语言拼接而不是 JSON？
          答：ChromaDB 用 embedding 模型把 Document 转成向量。
              embedding 模型是在自然语言上训练的，对自然语言的理解
              远好于对 JSON 的理解。用自然语言描述案例能得到更好的
              语义表示和检索效果。
        
        面试考点：Metadata 存什么？
          答：存结构化的、可能需要精确过滤或展示的字段。
              比如以后想筛选"risk_level=critical 的案例"，
              可以直接用 ChromaDB 的 where 条件过滤 metadata，
              不需要额外的 SQL 查询。
        """
        # 拼接 Document 文本（自然语言描述，用于向量化）
        doc = (
            f"水位: {water_level}m | 水位变化: {water_change}m | "
            f"降雨: {rainfall}mm/h | 风险: {risk_level} | 结果: {outcome}"
        )
        # f-string: Python 3.6+ 的字符串格式化语法
        # f"水位: {water_level}m" 会把变量值嵌入字符串，如 "水位: 19.8m"

        # 构建 Metadata 字典（结构化数据，用于结果展示）
        metadata = {
            "water_level": water_level,
            "water_change": water_change,
            "rainfall": rainfall,
            "risk_level": risk_level,
            "outcome": outcome,
            "timestamp": timestamp,
        }

        # 写入 ChromaDB
        self.collection.add(
            ids=[case_id],
            # ids 必须是列表（即使只加一条）
            documents=[doc],
            # documents 也必须是列表
            metadatas=[metadata],
            # metadatas 也必须是列表
        )
        # 面试考点：为什么 ids/documents/metadatas 都要是列表？
        #   答：ChromaDB 的 add() 支持批量写入。
        #      即使只写一条，API 也要求列表格式以保持一致性。
        #      这是"面向批量设计"的 API 风格。

    def search_similar(
        self,
        query_text: str,
        # query_text: 查询文本，如 "水位 19.5m 暴雨 快速上涨"
        n_results: int = 3,
        # n_results: 返回最相似的几个案例（Top-K）
    ) -> list[dict]:
        """
        用语义相似度搜索历史案例（RAG 的 Retrieval 步骤）。

        面试考点：这个方法在整个 Agent 流程中的角色
          问：search_similar 在哪里被调用？
          答：在 agent/nodes.py 的 Node 2 (fetch_external_data) 中调用。
              Node 2 用当前水位构建查询文本，调用此方法获取历史上
              类似情况，然后把历史案例写入 State.historical_cases，
              供 Node 3 (assess_risk) 使用。这就是 RAG 的"检索"步骤。

        Args:
            query_text: 查询文本（自然语言，描述当前情况）
            n_results: 返回 Top-K 个最相似案例

        Returns:
            list[dict]: 相似案例列表，每个元素包含水位、降雨、结果等字段
                       如果没有匹配案例，返回空列表 []
        """
        # 调用 ChromaDB 的向量相似度搜索
        results = self.collection.query(
            query_texts=[query_text],
            # query_texts: 查询文本列表（可同时查多个）
            n_results=n_results,
            # 返回最相似的 n_results 个结果
        )
        # results 的结构（简化）：
        # {
        #     "ids": [["case1", "case2", "case3"]],        ← 双层列表
        #     "documents": [["doc1", "doc2", "doc3"]],
        #     "metadatas": [["meta1", "meta2", "meta3"]],
        #     "distances": [[0.12, 0.34, 0.56]],           ← 向量距离
        # }
        # 外层列表对应 query_texts（这里只有一个查询，所以长度为1）
        # 内层列表对应 n_results 个结果

        # 防御性检查：结果为空的情况
        if not results or not results["metadatas"] or not results["metadatas"][0]:
            return []
        # 三层判断：
        #   1. results 本身是否为 None/空
        #   2. results["metadatas"] 是否存在
        #   3. results["metadatas"][0]（第一个查询的结果）是否为空

        # 转换 Metadata 列表为更友好的字典列表
        cases = []
        for meta in results["metadatas"][0]:
            # results["metadatas"][0] = 第一个查询的所有匹配结果的 metadata
            if meta:
                # meta 是一个字典，如 {"water_level": 19.8, ...}
                cases.append({
                    "water_level": meta.get("water_level"),
                    "water_change": meta.get("water_change"),
                    "rainfall": meta.get("rainfall"),
                    "risk_level": meta.get("risk_level"),
                    "outcome": meta.get("outcome"),
                    "timestamp": meta.get("timestamp"),
                })
                # .get() 方法：如果 key 不存在，返回 None 而不报错
                # （比 meta["water_level"] 更安全）

        return cases

    def count(self) -> int:
        """
        返回 Collection 中的案例总数。
        用于调试和监控——看看向量库里有多少历史数据。
        """
        return self.collection.count()


# ============================================================
# 单例管理 — 整个应用共享一个 CaseStore 实例
# ============================================================
# 面试高频考点：单例模式
#   问：为什么 CaseStore 也用单例？
#   答：ChromaDB 的 PersistentClient 内部维护了文件锁和连接池。
#       多个实例同时操作同一个数据目录可能导致锁冲突或数据不一致。
#       单例保证全局只有一个写入者，避免并发问题。
#   
#   这和 models/llm.py 的 DeepSeekClient 单例、models/vlm.py 的
#   QwenVLMClient 单例、agent/graph.py 的 Agent 单例是同一个模式。
#   面试时如果你能说出"项目中所有重量级资源都用单例管理"，
#   面试官会觉得你有系统性思维。

_store: CaseStore | None = None
# CaseStore | None: Python 3.10+ 联合类型
# 等价于 Optional[CaseStore]
# 初始值为 None — 延迟初始化


def get_case_store() -> CaseStore:
    """
    获取 CaseStore 单例。

    面试考点：工厂函数 vs 直接 new CaseStore()
      答：工厂函数可以做延迟初始化（首次调用才创建）、
          单例管理（全局共享）、权限检查、缓存等。
          直接 new 这些能力都没有。
          这是设计模式中的"简单工厂模式"。
    """
    global _store
    # global 关键字：告诉 Python 我们要修改外层变量 _store，
    # 而不是创建一个同名的局部变量
    if _store is None:
        _store = CaseStore()
    return _store
