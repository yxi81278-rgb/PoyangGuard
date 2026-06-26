# -*- coding: utf-8 -*-
"""
PoyangGuard - Agent 状态定义 v2.0
=============================================================================

AgentState 是流水线上传递的"工件"。每个 Node 读取它、修改它、传递它。

核心概念：State（状态）
  State 就像你防汛判断时脑子里的工作记忆：
  - "上一张图水位 3.2 米"            → previous_water_level
  - "这张图水位 3.5 米"              → current_water_level
  - "上游在暴雨"                     → weather_forecast
  - "历史上这种情况出现过 3 次"       → historical_cases
  - "大坝左侧有疑似裂缝"              → dam_anomalies        ← v2.0 新增
  - "综合判断：危险"                  → risk_level
  - "已发送短信给村支书"              → notification_status   ← v2.0 新增

设计原则：
  1. 渐进式填充 — 初始时大部分字段为 None，随 Node 流转逐步填充
  2. 存路径不存数据 — image_path 是 str，图片本身按需从磁盘读取（延迟加载）
  3. 分层命名 — 输入/感知/外部/推理/对话/输出 各归各类
  4. v2.0 新增 — 坝体安全层、多源数据层、预警执行层

面试考点：为什么用 TypedDict 而不是 dataclass？
  答：TypedDict 是"有类型约束的字典"，与 LangGraph 的 State 管理机制兼容。
      LangGraph 的 State 更新是字典合并（merge），TypedDict 就是字典。
      dataclass 是类实例，LangGraph 需要额外配置才能支持属性级合并。
"""

from typing import TypedDict, List, Optional, Annotated
# TypedDict: 带类型约束的字典 — 有字典的灵活性 + 类型检查的安全性
# List: 列表类型标注，如 List[dict] 表示"字典组成的列表"
# Optional: 可选类型，Optional[str] = str | None = 可以是字符串也可以是 None
# Annotated: 给类型加"标签"——这里用来指定 add_messages 作为合并策略

from langgraph.graph.message import add_messages
# add_messages: LangGraph 内置的消息合并函数
# 保证 messages 字段更新时是"追加"而不是"覆盖"
# 类比：微信群聊，新消息加在后面，不删旧消息


# ============================================================
# DamAnomaly — 大坝异常子结构（v2.0 新增 — 方向 A）
# ============================================================
class DamAnomaly(TypedDict):
    """
    VLM 在大坝图像中检测到的单个异常区域。

    面试考点：为什么单独定义 DamAnomaly 而不是复用 ChangeRegion？
      答：ChangeRegion 描述的是"两张图的差异区域"（水位线变化、植被变化），
          DamAnomaly 描述的是"单张图中的坝体异常"（裂缝、管涌、形变）。
          两者语义不同，字段不同。强行复用会字段混乱。
          单一职责原则——每个 TypedDict 描述一类事物。

    bbox: 边界框，四元组 (x1, y1, x2, y2)
          x1, y1 = 左上角坐标（像素），x2, y2 = 右下角坐标
          后续可接 SAM (Segment Anything Model) 做精确分割
    anomaly_type: 异常类型
          "crack"        — 裂缝
          "seepage"      — 管涌/渗水
          "deformation"  — 形变/位移
          "vegetation"   — 植被异常（可能是管涌前兆）
    confidence: VLM 判断的置信度，0.0 ~ 1.0
                面试考点：为什么存置信度？
                答：保留不确定性。0.35 的裂缝 vs 0.92 的裂缝，
                    后续风险评估应区别对待。0.35 的可能是光照造成的伪影。
    description: 自然语言描述，VLM 输出的原文
                如 "大坝左岸距坝顶约 5m 处发现疑似纵向裂缝，长约 2m"
    """
    bbox: tuple
    anomaly_type: str
    confidence: float
    description: str


# ============================================================
# ChangeRegion — 变化区域的子结构
# ============================================================
class ChangeRegion(TypedDict):
    """
    无人机图像中检测到的单个变化区域。

    面试考点：为什么单独定义 ChangeRegion 而不是用 dict？
      答：类型安全。IDE 会提示有哪些字段，拼写错误当场红线。
          普通 dict 拼错字段名（description → descrption）运行时才炸。

    bbox: 边界框，四元组 (x1, y1, x2, y2)
          当前版本 VLM 不输出像素坐标，默认为 (0,0,0,0)
          后续可接 SAM (Segment Anything Model) 做精确分割
    description: 变化描述，如 "水位线上升区域"、"新增渗水点"
    severity: 严重程度，四个等级
          "low"     — 低风险变化（如轻微植被变化）
          "medium"  — 中等风险（如岸边农田被淹）
          "high"    — 高风险（如新增渗水点）
          "critical" — 极高风险（如坝体裂缝）
    """
    bbox: tuple
    description: str
    severity: str


# ============================================================
# SatelliteData — 卫星数据子结构（v2.0 新增 — 方向 B）
# ============================================================
class SatelliteData(TypedDict):
    """
    Sentinel-1 SAR 卫星数据处理后的结构化结果。

    面试考点：为什么 SAR 数据和无人机数据分开存？
      答：数据源独立、获取频率不同（SAR 每 6-12 天过境一次，
      无人机每 10 分钟一次）、处理方式不同。
      分开存方便独立测试和替换数据源。

    acquisition_time: 卫星数据采集时间（ISO 8601 格式）
    water_extent_km2: 水面面积（平方公里），从 SAR 影像中提取
    water_extent_change_pct: 与上次过境相比水面面积变化百分比
    flood_risk_zones: 洪水风险区域列表，每个区域的描述
    processed: 是否已处理（True = 数据可用，False = 数据待处理或不可用）
    """
    acquisition_time: str
    water_extent_km2: Optional[float]
    water_extent_change_pct: Optional[float]
    flood_risk_zones: List[str]
    processed: bool


# ============================================================
# NotificationStatus — 预警通知状态（v2.0 新增 — 方向 C）
# ============================================================
class NotificationStatus(TypedDict):
    """
    预警执行闭环中每条通知渠道的状态。

    面试考点：为什么每条通知都要记录状态？
      答：防汛通知是"发出去就完了吗？"——不行。
          必须知道是否送达、是否被阅读。
          万一短信网关故障，有这个记录就能切换到备用渠道（如卫星电话）。
          这是"可审计性"——防汛决策的每一环都必须留痕。

    channel: 通知渠道
          "sms"     — 手机短信
          "email"   — 电子邮件
          "map"     — 地图标注（高德/百度）
          "log"     — 本地日志（保底方案，始终可用）
    recipient: 接收人/地址
    sent_at: 发送时间
    status: 发送状态
          "pending"   — 等待发送
          "sent"      — 已发送
          "delivered" — 已送达（有回执）
          "failed"    — 发送失败
    error_message: 失败原因（成功时为 None）
    """
    channel: str
    recipient: str
    sent_at: str
    status: str
    error_message: Optional[str]


# ============================================================
# PoyangGuardState — Agent 的完整工作记忆（v2.0 八层结构）
# ============================================================
class PoyangGuardState(TypedDict):
    """
    鄱湖守卫 Agent 的完整状态。

    v2.0 八层结构（原六层 + 新增两层）：
      输入层    → Agent 启动时就有值（用户提供）
      感知层    → Node 1 填充（VLM 看图分析 — v2.0 升级为水位+坝体双检测）
      坝体安全层 → Node 1 填充（v2.0 新增 — 方向 A）
      外部数据层 → Node 2 填充（天气 API + SAR + 水文站 + ChromaDB — v2.0 升级）
      推理层    → Node 3 填充（LLM 风险评估）
      预警执行层 → Node 3.5 填充（v2.0 新增 — 方向 C）
      对话层    → 所有 Node 追加（LangGraph add_messages）
      输出层    → Node 4 填充（最终报告 + 警报）
    """

    # ==================== 输入层 ====================
    # Agent 启动时就有，来自用户或无人机系统
    # 存的是文件路径（字符串），不是图片本身——延迟加载节省内存
    current_image_path: str             # 无人机当前图像文件路径
    previous_image_path: str            # 10 分钟前图像文件路径

    # ==================== 感知层 ====================
    # 由 Node 1（extract_water_level）填充
    current_water_level: Optional[float]       # 当前图像中的水位（米）
    previous_water_level: Optional[float]      # 上一张图像中的水位（米）
    water_level_change: Optional[float]        # 水位变化（当前 - 上一张，正数 = 上涨）
    change_regions: List[ChangeRegion]         # 检测到的变化区域列表

    # ==================== 坝体安全层（v2.0 新增 — 方向 A）====================
    # 面试考点：为什么独立一层而不是塞进感知层？
    #   答：坝体安全和水位提取虽然都用 VLM 看图，但分析的是不同对象。
    #       水位分析看的是水陆交界线，坝体分析看的是坝身结构。
    #       分层后可以独立开关（比如 SAR 数据可用时跳过坝体的 VLM 检测）、
    #       独立测试、独立配置阈值。
    dam_anomalies: List[DamAnomaly]            # 大坝异常区域列表
    dam_safety_score: Optional[float]           # 大坝综合安全评分（0-100，越高越安全）
    # dam_safety_score 计算逻辑：如果没有异常区域 → 100
    #                           有 low confidence 异常 → 80-95
    #                           有 high confidence 异常 → 0-50

    # ==================== 外部数据层 ====================
    # 由 Node 2（fetch_external_data）填充
    weather_forecast: Optional[str]            # 气象预报文本（自然语言）
    upstream_rainfall: Optional[float]         # 上游降雨量（mm/h）
    # ——— v2.0 新增的外部数据源 ———
    hydro_station_level: Optional[float]       # 水文站实时水位（米）— 方向 B
    # 水文站数据和 VLM 估算的水位可以交叉验证：
    #   VLM 说 19.3m，水文站说 19.1m → 差异 0.2m，可接受
    #   VLM 说 19.3m，水文站说 17.5m → 差异太大，VLM 可能看错了
    satellite_data: Optional[SatelliteData]    # Sentinel-1 SAR 卫星数据 — 方向 B
    # SAR 能穿透云层，在阴雨天仍然可用（光学卫星不行）
    # 面试考点：SAR 数据怎么处理？
    #   答：Python 用 rasterio/GDAL 读 GeoTIFF → 水陆分割 → 计算水面面积。
    #      当前版本默认关闭（SAR_ENABLED=false），架构上已预留接口。
    historical_cases: List[dict]               # 历史相似案例（来自 ChromaDB）

    # ==================== 推理层 ====================
    # 由 Node 3（assess_risk）填充
    risk_level: Optional[str]                  # 风险等级
    # 四个可能值：
    #   "safe"      — 安全，无需额外关注
    #   "watch"     — 关注级，加密监测
    #   "warning"   — 警戒级，准备应对
    #   "critical"  — 危险级，可能炸坝
    risk_reasoning: Optional[str]              # 推理链
    # 面试考点：为什么存 reasoning？
    #   答：LLM 的判断必须可追溯、可审计。
    #       防汛决策关系到人命，不能是黑盒。
    #       存推理链让人类决策者能理解"为什么 AI 说危险"。
    dam_risk_contribution: Optional[str]       # 坝体因素在风险评估中的贡献说明 — v2.0 新增
    # 如 "坝体裂缝置信度 0.92 是本次 critical 判断的主要原因"

    # ==================== 预警执行层（v2.0 新增 — 方向 C）====================
    # 由 Node 3.5（execute_alert）填充
    notification_statuses: List[NotificationStatus]  # 各渠道通知发送状态
    alert_executed: bool                             # 是否已执行预警通知

    # ==================== 对话层 ====================
    # 面试考点：为什么 messages 用 Annotated[list, add_messages]？
    #   答：LangGraph 默认 State 更新是字典合并（新值覆盖旧值）。
    #       如果 messages 是普通 list，Node A 追加一条消息后
    #       Node B 返回的 messages 会覆盖 Node A 的。
    #       add_messages 重写了合并行为——追加而非覆盖。
    #       类比：微信群聊，新消息加在后面，不删旧消息。
    messages: Annotated[list, add_messages]
    # Annotated[list, add_messages] 的含义：
    #   - 类型是 list
    #   - 更新时用 add_messages 函数处理（LangGraph 自动调用）
    #   - add_messages 实现了：追加新消息、去重、保留顺序

    # ==================== 输出层 ====================
    # 由 Node 4（generate_report）填充
    report: Optional[str]                      # 最终分析报告（结构化文本）
    alert_decision: Optional[str]              # 警报决策 + 决策依据


# ============================================================
# create_initial_state — Agent 的起点（初始化工厂函数）
# ============================================================
def create_initial_state(
    current_image_path: str,
    previous_image_path: str,
) -> PoyangGuardState:
    """
    创建 Agent 的初始状态——流水线的起点。

    设计意图：
      只有输入层有值（用户上传的两张图路径），
      其余字段全部为 None 或空列表——等待后续 Node 逐步填充。
      这就是"渐进式填充"的核心思想。

    类比：
      就像一张空白的防汛检查表，只填了"当前照片编号"和"上次照片编号"，
      水位、风险等级、报告都还空着。

    面试考点：为什么要有 factory 函数而不是手动创建 dict？
      答：封装初始化逻辑。以后如果 State 增加新字段（如 GPS 坐标），
          只需改这一个函数，所有调用方（api、ui、tests）不受影响。
          这是"单一数据源"原则的体现。

    Args:
        current_image_path: 当前无人机图的文件路径
        previous_image_path: 10 分钟前无人机图的文件路径

    Returns:
        PoyangGuardState: 初始化后的 Agent 状态（只有输入层有值）
    """
    return PoyangGuardState(
        # ===== 输入层 — 有值 =====
        current_image_path=current_image_path,
        previous_image_path=previous_image_path,

        # ===== 感知层 — 待 Node 1 填充 =====
        current_water_level=None,
        previous_water_level=None,
        water_level_change=None,
        change_regions=[],

        # ===== 坝体安全层 — 待 Node 1 填充（v2.0 新增）=====
        dam_anomalies=[],
        dam_safety_score=None,

        # ===== 外部数据层 — 待 Node 2 填充 =====
        weather_forecast=None,
        upstream_rainfall=None,
        hydro_station_level=None,      # v2.0 新增
        satellite_data=None,           # v2.0 新增
        historical_cases=[],

        # ===== 推理层 — 待 Node 3 填充 =====
        risk_level=None,
        risk_reasoning=None,
        dam_risk_contribution=None,    # v2.0 新增

        # ===== 预警执行层 — 待 Node 3.5 填充（v2.0 新增）=====
        notification_statuses=[],
        alert_executed=False,

        # ===== 对话层 — 空列表起始 =====
        messages=[],

        # ===== 输出层 — 待 Node 4 填充 =====
        report=None,
        alert_decision=None,
    )
