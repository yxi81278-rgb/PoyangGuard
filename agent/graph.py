# -*- coding: utf-8 -*-
"""
PoyangGuard - LangGraph Agent 流水线 v2.0
=============================================================================

这是整个 Agent 的"大脑"——定义五个 Node 怎么串联、怎么分支。

核心概念：StateGraph
  LangGraph 的核心数据结构，像一个流程图：
  - 每个 Node 是一个处理步骤
  - 每条 Edge 定义了 Node 之间的流转方向
  - Conditional Edge 根据运行时状态动态决定下一步

v2.0 流程图：
    [无人机上传两张图] → Node1(水位+坝体) → Node2(多源数据)
       → Node3(风险评估) → [safe/watch → END]
                        → [warning/critical → Node3.5(通知) → Node4(报告) → END]

面试考点：Conditional Edge — v2.0 有两个条件分支
  问：你的 Agent 是固定流程吗？
  答：不是。safe/watch → 直接结束（节省API）；warning/critical → 通知→报告。
      这体现了 Agent 的"自主决策"能力。
"""

from langgraph.graph import StateGraph, END
from agent.state import PoyangGuardState, create_initial_state
from agent.nodes import (
    extract_water_level,     # Node 1: 看图提取水位 + 坝体检测
    fetch_external_data,     # Node 2: 获取外部数据(天气/水文/SAR/ChromaDB)
    assess_risk,             # Node 3: 风险评估
    execute_alert,           # Node 3.5: 预警执行(v2.0新增)
    generate_report,         # Node 4: 报告生成
)


# ============================================================
# should_alert — 条件边决策函数（v2.0 升级）
# ============================================================
def should_alert(state: PoyangGuardState) -> str:
    """
    根据风险评估结果，决定是否执行预警通知。
    safe/watch → "end"（直接结束）
    warning/critical → "execute_alert"（走 Node 3.5）
    面试考点：条件边决策函数的返回值决定下一步走哪个Node
    """
    risk = state.get("risk_level", "watch")
    if risk in ("warning", "critical"):
        return "execute_alert"
    return "end"


# ============================================================
# build_graph — 构建 LangGraph 状态图（v2.0 升级）
# ============================================================
def build_graph():
    """构建完整的 Agent 流水线并编译。"""
    graph = StateGraph(PoyangGuardState)

    # 注册五个 Node
    graph.add_node("extract_water_level", extract_water_level)
    graph.add_node("fetch_external_data", fetch_external_data)
    graph.add_node("assess_risk", assess_risk)
    graph.add_node("execute_alert", execute_alert)       # v2.0新增
    graph.add_node("generate_report", generate_report)

    # 线性边
    graph.set_entry_point("extract_water_level")
    graph.add_edge("extract_water_level", "fetch_external_data")
    graph.add_edge("fetch_external_data", "assess_risk")

    # 条件边: Node3 → [safe/watch→END | warning/critical→Node3.5]
    graph.add_conditional_edges(
        "assess_risk", should_alert,
        {"execute_alert": "execute_alert", "end": END},
    )

    # Node3.5 → Node4 → END
    graph.add_edge("execute_alert", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()


# ============================================================
# 单例 + 对外入口
# ============================================================
_agent = None

def get_agent():
    """获取 Agent 单例。"""
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


def run_analysis(current_image_path: str, previous_image_path: str) -> dict:
    """
    执行一次完整的防汛分析。api/main.py 和 ui/app.py 的唯一入口。
    """
    agent = get_agent()
    initial_state = create_initial_state(current_image_path, previous_image_path)
    result = agent.invoke(initial_state)
    return result
