# -*- coding: utf-8 -*-
"""
PoyangGuard - Agent 处理节点 v2.0
=============================================================================

每个函数是一个 LangGraph Node，接收 State（TypedDict），返回 dict（只含要更新的字段）。
LangGraph 自动合并 dict 到 State——Node 不直接修改 State（immutable update）。

v2.0 新增（三大落地方向）：
  方向 A — 大坝形变检测：Node 1 从只测水位升级为水位+坝体双检测
  方向 B — 多源数据融合：Node 2 从 mock 升级为真实 API + SAR + ChromaDB + 水文站
  方向 C — 预警执行闭环：新增 Node 3.5，风险等级 critical 时自动触发通知

设计原则：
  Node 1: 感知层（看图提取水位 + 坝体检测）  → VLM 调用的唯一入口
  Node 2: 外部数据层（天气API + 水文站 + SAR + ChromaDB）→ 唯一做 I/O 的地方
  Node 3: 推理层（LLM 多因素风险评估）       → DeepSeek V4
  Node 3.5: 预警执行层（通知发送 — v2.0 新增）→ 短信/邮件/本地日志
  Node 4: 输出层（报告生成）                  → 最终产物

面试考点：为什么拆成五个 Node 而不是写一个超长函数？
  答：单一职责原则。每个 Node 可独立测试、独立替换、独立调试。
      比如从 mock 天气切换到真实 API，只改 Node 2，其他不动。
      这在软件工程里叫"关注点分离"（Separation of Concerns）。
"""

import json
import re
import os
import time
from typing import Optional
from datetime import datetime

from config import (
    WATER_LEVEL_SAFE, WATER_LEVEL_WATCH,
    WATER_LEVEL_WARNING, WATER_LEVEL_CRITICAL,
    WATER_LEVEL_CHANGE_ALERT,
    DAM_ANOMALY_THRESHOLDS,
    WEATHER_API_BASE,
    NOTIFICATION_LOG_DIR,
    SMS_ENABLED, EMAIL_ENABLED, MAP_ENABLED,
)
from agent.state import (
    PoyangGuardState, ChangeRegion,
    DamAnomaly, SatelliteData, NotificationStatus,
)

# ============================================================
# Node 1: extract_water_level — 图像水位提取 + 坝体检测（v2.0 升级）
# ============================================================
# 职责：读图 → 调 VLM（水位分析 + 坝体安全分析） → 解析结果 → 写回 State
# v2.0 升级：原来只做水位检测，现在同时做坝体异常检测（方向 A）
#
# 面试考点：为什么坝体检测和水位分析放在同一个 Node？
#   答：两者都用 VLM 看图，共享同一个模型加载。
#       一次模型加载，跑两次推理（水位 + 坝体），比分开两个 Node 各加载一次更高效。
def extract_water_level(state: PoyangGuardState) -> dict:
    """
    从两张无人机图像中提取水位信息，并检测当前图像中大坝结构异常。

    v2.0: 同时做水位变化检测和坝体安全检测

    Args:
        state: Agent 当前完整状态

    Returns:
        dict: 感知层 + 坝体安全层 + 对话层的部分更新
    """
    # ----- 第 1 步：参数校验（防御性编程）-----
    current_path = state.get("current_image_path", "")
    previous_path = state.get("previous_image_path", "")

    if not current_path or not previous_path:
        return {
            "current_water_level": None, "previous_water_level": None,
            "water_level_change": None, "change_regions": [],
            "dam_anomalies": [], "dam_safety_score": None,
            "messages": [{"role": "system", "content": "图片路径缺失，无法分析"}],
        }

    # ----- 第 2 步：检查文件是否存在 -----
    from pathlib import Path
    for label, p in [("当前图", current_path), ("历史图", previous_path)]:
        if not Path(p).exists():
            return {
                "messages": [{"role": "system", "content": f"{label}文件不存在: {p}"}],
            }

    # ----- 第 3 步：调 VLM 做水位变化检测 -----
    from models.vlm import get_vlm_client
    vlm = get_vlm_client()

    try:
        water_result = vlm.analyze_water_level(current_path, previous_path)
    except Exception as e:
        return {
            "messages": [{"role": "system", "content": f"VLM 水位分析失败: {e}"}],
        }

    # ----- 第 4 步：解析水位结果 -----
    current_wl = _parse_water_level_number(water_result.current_water_level_mark)
    previous_wl = _parse_water_level_number(water_result.previous_water_level_mark)
    change = None
    if current_wl is not None and previous_wl is not None:
        change = round(current_wl - previous_wl, 2)

    # 转换变化区域为 ChangeRegion 结构
    regions: list = []
    for r in water_result.changes_detected:
        regions.append({
            "bbox": (0, 0, 0, 0),
            "description": r.get("area", ""),
            "severity": r.get("severity", "low"),
        })

    # ----- 第 5 步：调 VLM 做大坝安全检测（方向 A — 新增）-----
    dam_anomalies: list = []
    dam_score: Optional[float] = None
    dam_detection_done = False

    try:
        dam_result = vlm.analyze_dam_safety(current_path)

        for a in dam_result.anomalies:
            conf = float(a.get("confidence", 0))
            atype = str(a.get("anomaly_type", ""))
            threshold = DAM_ANOMALY_THRESHOLDS.get(atype, 0.3)
            if conf < threshold:
                continue

            dam_anomalies.append({
                "bbox": (0, 0, 0, 0),
                "anomaly_type": atype,
                "confidence": conf,
                "description": str(a.get("description", "")),
            })

        dam_score = _compute_dam_safety_score(dam_anomalies)
        dam_detection_done = True

    except Exception:
        # 坝体检测失败不影响水位分析——优雅降级
        dam_anomalies = []
        dam_score = None

    # ----- 第 6 步：构建 messages -----
    msg_parts = [
        f"[水位分析] 当前: {current_wl}m | 10分钟前: {previous_wl}m | 变化: {change}m",
        f"[置信度] {water_result.confidence}",
    ]
    if dam_detection_done:
        msg_parts.append(f"[坝体安全] 评分: {dam_score}/100 | 异常数: {len(dam_anomalies)}")
    else:
        msg_parts.append("[坝体安全] 检测未完成")

    return {
        "current_water_level": current_wl,
        "previous_water_level": previous_wl,
        "water_level_change": change,
        "change_regions": regions,
        "dam_anomalies": dam_anomalies,
        "dam_safety_score": dam_score,
        "messages": [{
            "role": "assistant",
            "content": " | ".join(msg_parts),
        }],
    }


# ============================================================
# Node 2: fetch_external_data — 多源数据获取（v2.0 重大升级 — 方向 B）
# ============================================================
# 职责：获取天气、水文站水位、SAR 卫星数据、ChromaDB 历史案例
# v2.0 升级：从 mock 数据升为真实 API + SAR + ChromaDB + 水文站
#
# 面试考点：Node 2 的设计为什么"重"？
#   答：Node 2 是 Agent 的"外部感知层"。所有与外部世界的数据交换都在这一层。
#       每个数据源独立获取，一个失败不影响其他数据源（故障隔离）。
def fetch_external_data(state: PoyangGuardState) -> dict:
    """
    获取多源外部数据：天气、水文站、SAR、历史案例。

    Args:
        state: Agent 当前状态（感知层已填充）

    Returns:
        dict: 外部数据层 + 对话层的部分更新
    """
    results: dict = {}
    messages = []

    water_level = state.get("current_water_level")

    # ----- 数据源 1：天气数据（Open-Meteo 免费 API）-----
    weather = _fetch_weather_data()
    if weather:
        results["weather_forecast"] = weather.get("forecast")
        results["upstream_rainfall"] = weather.get("rainfall")
        messages.append(f"[天气] {weather.get('forecast', 'N/A')} | 降雨: {weather.get('rainfall', 'N/A')}mm/h")
    else:
        results["weather_forecast"] = None
        results["upstream_rainfall"] = None
        messages.append("[天气] 获取失败")

    # ----- 数据源 2：水文站实时水位（方向 B）-----
    hydro = _fetch_hydro_data()
    if hydro:
        results["hydro_station_level"] = hydro
        messages.append(f"[水文站] 星子站水位: {hydro}m")
    else:
        results["hydro_station_level"] = None
        messages.append("[水文站] 获取失败")

    # ----- 数据源 3：Sentinel-1 SAR 卫星数据（方向 B）-----
    sar = _fetch_sar_data()
    if sar:
        results["satellite_data"] = sar
        messages.append(f"[SAR] 水面面积: {sar.get('water_extent_km2', 'N/A')}km2")
    else:
        results["satellite_data"] = None
        messages.append("[SAR] 数据不可用（可能未开启或未过境）")

    # ----- 数据源 4：ChromaDB 历史案例（RAG 检索）-----
    cases = _search_historical_cases(water_level)
    results["historical_cases"] = cases
    if cases:
        messages.append(f"[历史案例] 找到 {len(cases)} 条相似记录")
    else:
        messages.append("[历史案例] 无相似记录")

    results["messages"] = [{
        "role": "assistant",
        "content": " | ".join(messages),
    }]
    return results


# ============================================================
# Node 3: assess_risk — 多因素风险评估（v2.0 升级 — DeepSeek V4）
# ============================================================
# 职责：综合水位/坝体/天气/水文站/SAR/历史案例，LLM 多因素推理
# v2.0 升级：从硬编码 if-else 升级为 DeepSeek V4 综合推理
#
# 面试考点：为什么用 LLM 而不是硬编码规则？
#   答：真实防汛需综合多因素。"水位18.8m+坝体裂缝+上游暴雨"
#      → 可能是 critical。"水位19.2m+坝体完好+无雨"→可能只是 watch
#      LLM 能做这种非线性多因素权衡，硬编码规则做不到。
def assess_risk(state: PoyangGuardState) -> dict:
    from models.llm import get_deepseek_client
    llm = get_deepseek_client()

    current_wl = state.get("current_water_level")
    previous_wl = state.get("previous_water_level")
    wl_change = state.get("water_level_change")
    dam_score = state.get("dam_safety_score")
    dam_anomalies = state.get("dam_anomalies", [])
    weather = state.get("weather_forecast")
    rainfall = state.get("upstream_rainfall")
    hydro_level = state.get("hydro_station_level")
    satellite = state.get("satellite_data")
    cases = state.get("historical_cases", [])

    system_prompt = (
        "你是鄱阳湖防汛决策专家，有20年水利工程经验。"
        "你的任务是综合多源数据，评估当前大坝的洪水风险等级。\n\n"
        "## 水位阈值参考（鄱阳湖星子站）：\n"
        f"- 安全水位: <{WATER_LEVEL_SAFE}m\n"
        f"- 关注水位: {WATER_LEVEL_WATCH}m\n"
        f"- 警戒水位: {WATER_LEVEL_WARNING}m\n"
        f"- 危险水位: >= {WATER_LEVEL_CRITICAL}m\n"
        f"- 10分钟变化超{WATER_LEVEL_CHANGE_ALERT}m需关注\n\n"
        "## 坝体评分参考：\n"
        "- 90-100: 完好\n- 70-89: 轻微\n- 50-69: 明显\n- <50: 严重隐患\n\n"
        "## 严格JSON输出：\n"
        '{"risk_level":"safe/watch/warning/critical",'
        '"reasoning":"推理过程","dam_contribution":"坝体因素作用"}'
    )

    user_parts = ["## 当前监测数据\n"]
    if current_wl is not None:
        user_parts.append(f"- 当前水位: {current_wl}m")
    if previous_wl is not None:
        user_parts.append(f"- 10分钟前: {previous_wl}m")
    if wl_change is not None:
        d = "上涨" if wl_change > 0 else "下降" if wl_change < 0 else "持平"
        user_parts.append(f"- 变化: {d} {abs(wl_change)}m")
    if hydro_level is not None:
        user_parts.append(f"- 水文站校验: {hydro_level}m")
    user_parts.append("\n## 坝体安全")
    if dam_score is not None:
        user_parts.append(f"- 评分: {dam_score}/100")
    if dam_anomalies:
        for i, a in enumerate(dam_anomalies, 1):
            user_parts.append(
                f"- 异常{i}: {a.get("anomaly_type","?")} "
                f"(置信度{a.get("confidence",0):.0%}) "
                f"— {a.get("description","")}"
            )
    else:
        user_parts.append("- 无异常")
    user_parts.append("\n## 外部数据")
    user_parts.append(f"- 天气: {weather or "N/A"}")
    user_parts.append(f"- 降雨: {rainfall or "N/A"} mm/h")
    if satellite and satellite.get("processed"):
        user_parts.append(f"- SAR水面: {satellite.get("water_extent_km2","N/A")} km2")
    if cases:
        user_parts.append("\n## 历史相似案例")
        for i, c in enumerate(cases[:3], 1):
            user_parts.append(
                f"- 案例{i}: {c.get("timestamp","?")} | "
                f"水位{c.get("water_level","?")}m | "
                f"结果: {c.get("outcome","?")}"
            )
    user_parts.append("\n请评估风险等级并给出JSON。")
    user_message = "\n".join(user_parts)

    try:
        response = llm.chat(
            system_prompt=system_prompt, user_message=user_message,
            temperature=0.1, max_tokens=600,
        )
    except Exception as e:
        return _rule_based_fallback(state, f"LLM调用失败: {e}")

    try:
        data = json.loads(_clean_json(response))
        risk = data.get("risk_level", "watch")
        if risk not in ("safe","watch","warning","critical"):
            risk = "watch"
        reasoning = data.get("reasoning", "")
        dam_contribution = data.get("dam_contribution", "")
    except (json.JSONDecodeError, Exception):
        return _rule_based_fallback(state, f"JSON解析失败: {response[:200]}")

    return {
        "risk_level": risk,
        "risk_reasoning": reasoning,
        "dam_risk_contribution": dam_contribution,
        "messages": [{
            "role": "assistant",
            "content": f"[风险评估] {risk} | {reasoning[:200]}",
        }],
    }


# ============================================================
# Node 3.5: execute_alert — 预警执行闭环（v2.0 新增 — 方向 C）
# ============================================================
def execute_alert(state: PoyangGuardState) -> dict:
    risk = state.get("risk_level", "safe")
    notification_statuses = []
    if risk not in ("warning", "critical"):
        return {
            "notification_statuses": [], "alert_executed": False,
            "messages": [{"role": "assistant", "content": f"[预警] risk={risk} 无需通知"}],
        }
    log_s = _send_local_notification(state)
    notification_statuses.append(log_s)
    if risk == "critical" and SMS_ENABLED:
        notification_statuses.append(_send_sms_notification(state))
    if risk == "critical" and EMAIL_ENABLED:
        notification_statuses.append(_send_email_notification(state))
    if risk == "critical" and MAP_ENABLED:
        notification_statuses.append(_send_map_notification(state))
    ok = any(s.get("status") in ("sent","delivered") for s in notification_statuses)
    return {
        "notification_statuses": notification_statuses,
        "alert_executed": ok,
        "messages": [{"role": "assistant", "content": f"[预警执行] risk={risk} channels={len(notification_statuses)} ok={ok}"}],
    }


# ============================================================
# Node 4: generate_report — 报告生成（v2.0 升级）
# ============================================================
def generate_report(state: PoyangGuardState) -> dict:
    cur = state.get("current_water_level")
    prev = state.get("previous_water_level")
    chg = state.get("water_level_change")
    regions = state.get("change_regions", [])
    weather = state.get("weather_forecast")
    rainfall = state.get("upstream_rainfall")
    risk = state.get("risk_level")
    reasoning = state.get("risk_reasoning")
    dc = state.get("dam_risk_contribution")
    dam_score = state.get("dam_safety_score")
    dam_anomalies = state.get("dam_anomalies", [])
    hydro = state.get("hydro_station_level")
    sat = state.get("satellite_data")
    ae = state.get("alert_executed", False)
    nfs = state.get("notification_statuses", [])

    lines = [
        "=" * 54,
        "  PoyangGuard v2.0 — 多源防汛监测报告",
        "=" * 54, "",
        "[一、水位监测]",
        f"  当前水位:     {cur or "N/A"} m",
        f"  10分钟前水位: {prev or "N/A"} m",
        f"  变化幅度:     {chg if chg is not None else "N/A"} m",
    ]
    if hydro is not None:
        lines.append(f"  水文站校验:   {hydro} m（星子站）")
    lines.extend(["", "[二、大坝安全]"])
    if dam_score is not None:
        lines.append(f"  综合评分:     {dam_score}/100")
    if dam_anomalies:
        for i, a in enumerate(dam_anomalies, 1):
            lines.append(f"  异常{i}: [{a.get("anomaly_type","?")}] 置信度{a.get("confidence",0):.0%} — {a.get("description","")}")
    else:
        lines.append("  未检测到坝体结构异常")
    lines.extend(["", "[三、外部数据]"])
    lines.append(f"  天气: {weather or "N/A"}")
    lines.append(f"  降雨: {rainfall or "N/A"} mm/h")
    if sat and sat.get("processed"):
        lines.append(f"  SAR水面面积: {sat.get("water_extent_km2","N/A")} km2")
        lines.append(f"  面积变化: {sat.get("water_extent_change_pct","N/A")}%")
    lines.extend(["", "[四、变化区域]"])
    if regions:
        for i, r in enumerate(regions, 1):
            lines.append(f"  区域{i}: [{r.get("severity","?")}] {r.get("description","?")}")
    else:
        lines.append("  未检测到显著变化区域")
    lines.extend(["", "[五、风险评估]"])
    lines.append(f"  风险等级: {risk or "N/A"}")
    lines.append(f"  推理依据: {reasoning or "N/A"}")
    if dc:
        lines.append(f"  坝体因素: {dc}")
    lines.extend(["", "[六、预警执行]"])
    lines.append(f"  是否执行: {"是" if ae else "否"}")
    for n in nfs:
        lines.append(f"  渠道[{n.get("channel","?")}]: {n.get("status","?")} → {n.get("recipient","?")}")
    lines.extend(["", "=" * 54])
    report = "\n".join(lines)

    if risk == "critical":
        alert = "[RED ALERT] 大坝溃决风险极高！立即启动撤离预案。"
    elif risk == "warning":
        alert = "[ORANGE WARNING] 加密巡查，通知下游居民准备撤离。"
    elif risk == "watch":
        alert = "[YELLOW] 密切监测水位变化。"
    else:
        alert = "[SAFE] 当前正常，继续常规监测。"

    return {
        "report": report,
        "alert_decision": alert,
        "messages": [{"role": "assistant", "content": report + "\n\n" + alert}],
    }


# ============================================================
# 辅助函数：以下划线开头 = 模块内部使用，外部不直接调用
# ============================================================


def _parse_water_level_number(text: Optional[str]) -> Optional[float]:
    """从 VLM 输出的自然语言中提取水位数字。
    匹配示例："3.2m"→3.2, "约3.2 米"→3.2, "3.2M"→3.2
    面试考点：怎么处理 LLM 的非结构化输出？
      答：正则匹配提取数字。复杂场景可用 NER 或第二次 LLM 调用。
    """
    if not text:
        return None
    # r"(\d+\.?\d*)\s*[mM]" = 匹配数字(可选小数) + 可选空白 + m或M
    pattern = r"(\d+\.?\d*)\s*[mM]"
    matches = re.findall(pattern, text)
    if matches:
        return float(matches[0])
    return None


def _clean_json(raw: str) -> str:
    """清洗 LLM 返回的 JSON 字符串。
    处理 Markdown 代码块包装（```json...```）、首尾空白。
    """
    raw = raw.strip()
    if raw.startswith("```json"):
        raw = raw[7:]
    if raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    return raw.strip()


def _compute_dam_safety_score(anomalies: list) -> float:
    """根据异常列表计算大坝综合安全评分（0-100，越高越安全）。
    算法：基础分100，每个异常根据类型×置信度扣分。
    权重：critical anomaly × 40, high × 25, medium × 15, low × 5
    面试考点：这是硬编码权重，以后可升级为 LLM 评分。
    """
    if not anomalies:
        return 100.0
    weights = {"critical": 40, "high": 25, "medium": 15, "low": 5}
    penalty = 0.0
    for a in anomalies:
        severity = str(a.get("severity", "medium") if "severity" in a else a.get("anomaly_type", "medium"))
        conf = float(a.get("confidence", 0.5))
        w = weights.get(severity, 15)
        penalty += w * conf
    score = max(0.0, 100.0 - penalty)
    return round(score, 1)


def _rule_based_fallback(state: dict, error_msg: str) -> dict:
    """LLM 调用失败时的硬编码规则保底判断。
    面试考点：LLM 不可用时的 fallback 策略？
      答：规则保底。"水位>危险线→critical, >警戒线→warning"。
          不够智能，但保证系统不因 API 故障而完全失效。
    """
    wl = state.get("current_water_level")
    if wl is None:
        return {"risk_level": "watch", "risk_reasoning": error_msg, "dam_risk_contribution": ""}
    if wl >= WATER_LEVEL_CRITICAL:
        risk = "critical"
    elif wl >= WATER_LEVEL_WARNING:
        risk = "warning"
    elif wl >= WATER_LEVEL_WATCH:
        risk = "watch"
    else:
        risk = "safe"
    return {"risk_level": risk, "risk_reasoning": f"规则保底: {error_msg}", "dam_risk_contribution": "未评估"}


# ----- 数据获取辅助函数（方向 B：多源数据）-----

def _fetch_weather_data() -> Optional[dict]:
    """从 Open-Meteo 免费 API 获取天气数据。
    失败时返回 None（不影响其他数据源）。
    面试考点：免费 API 的可靠性如何保证？
      答：不能 100% 保证。所以每个数据源独立 try/except，
          一个挂不影响其他。LLM 能基于部分数据做判断。
    """
    try:
        import httpx
        # 鄱阳湖坐标: 29.0N, 116.0E
        url = f"{WEATHER_API_BASE}?latitude=29.0&longitude=116.0&hourly=precipitation&forecast_days=1"
        resp = httpx.get(url, timeout=10.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        hourly = data.get("hourly", {})
        precip = hourly.get("precipitation", [])
        avg_rain = sum(precip) / len(precip) if precip else 0.0
        return {"forecast": f"未来24h逐时降雨数据已获取", "rainfall": round(avg_rain, 1)}
    except Exception:
        return None


def _fetch_hydro_data() -> Optional[float]:
    """从水文站 API 获取实时水位。
    当前返回 None（待接入真实 API），面试时说明架构已预留。
    """
    return None  # TODO: 接入水利部水雨情网 API


def _fetch_sar_data() -> Optional[dict]:
    """获取 Sentinel-1 SAR 卫星数据。
    默认返回空（SAR_ENABLED=false），架构已预留。
    面试时说：生产环境通过 Copernicus API 自动下载+处理。
    """
    return None  # TODO: 接入 Copernicus Data Space API


def _search_historical_cases(water_level: Optional[float]) -> list:
    """从 ChromaDB 检索历史相似案例。
    RAG 的 Retrieval 步骤。
    """
    try:
        from db.store import get_case_store
        store = get_case_store()
        if water_level is None:
            return []
        query = f"水位 {water_level}m"
        return store.search_similar(query, n_results=3)
    except Exception:
        return []


# ----- 通知发送辅助函数（方向 C：预警执行）-----

def _send_local_notification(state: PoyangGuardState) -> dict:
    """本地日志通知 — 保底方案，始终可用。
    把预警决策写入本地文件作为审计日志。
    """
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    risk = state.get("risk_level", "?")
    report = state.get("report", "")
    log_file = NOTIFICATION_LOG_DIR / f"alert_{now.replace(":","-")}.txt"
    try:
        log_file.write_text(
            f"[{now}] RISK={risk}\n{report}", encoding="utf-8"
        )
        return {"channel": "log", "recipient": str(log_file), "sent_at": now, "status": "sent", "error_message": None}
    except Exception as e:
        return {"channel": "log", "recipient": "", "sent_at": now, "status": "failed", "error_message": str(e)}


def _send_sms_notification(state: PoyangGuardState) -> dict:
    """短信通知。
    当前为占位实现。面试时说对接阿里云/腾讯云短信 SDK。
    """
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    return {"channel": "sms", "recipient": "SMS_ENABLED=false", "sent_at": now, "status": "pending", "error_message": "SMS not configured"}


def _send_email_notification(state: PoyangGuardState) -> dict:
    """邮件通知。当前为占位实现。"""
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    return {"channel": "email", "recipient": "EMAIL_ENABLED=false", "sent_at": now, "status": "pending", "error_message": "Email not configured"}


def _send_map_notification(state: PoyangGuardState) -> dict:
    """地图标注通知。当前为占位实现。"""
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    return {"channel": "map", "recipient": "MAP_ENABLED=false", "sent_at": now, "status": "pending", "error_message": "Map not configured"}
