# -*- coding: utf-8 -*-
"""
鄱湖守卫 (PoyangGuard) — 全局配置 v2.0
=============================================================================
所有魔法数字和硬编码字符串集中管理，方便维护和部署切换。

v2.0 新增（三大落地方向）：
  方向 A — 大坝形变检测：新增坝体异常检测阈值
  方向 B — 多源数据融合：新增水文站 API、Sentinel-1 SAR、降雨雷达配置
  方向 C — 预警执行闭环：新增短信/邮件/地图通知配置
"""

import os
from pathlib import Path

# ============================================================
# 项目根目录 — 自动推导，无论在哪台电脑都能正确找到项目位置
# ============================================================
# __file__   = 这个 config.py 自己的路径
# .parent    = 往上一级，即项目根目录
# .resolve() = 转成绝对路径（从 D:\Projects\PoyangGuard\config.py → D:\Projects\PoyangGuard）
# 面试考点：为什么用 pathlib.Path 而不是 os.path？
#   答：Path 是面向对象的，支持 / 运算符拼接、.parent 语义清晰、
#       跨平台自动处理斜杠方向。os.path 是函数式的，代码更啰嗦。
#       Python 3.4+ 官方推荐用 pathlib。
PROJECT_ROOT = Path(__file__).parent.resolve()

# ============================================================
# VLM 视觉语言模型配置（看图任务 — 本地 Qwen-VL，零成本）
# ============================================================
# VLM (Vision Language Model) 是大模型的"能看图"版本
# v2.0 中 VLM 承担两个任务：
#   任务 1：水位线提取（原有）
#   任务 2：大坝形变/管涌/裂缝检测（新增 — 方向 A）
# 环境变量优先 > 默认值，方便不同环境切换（12-Factor App 原则）
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "qwen")  # 目前只支持本地 Qwen-VL
QWEN_MODEL_PATH = os.getenv(
    "QWEN_MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"
)
# QWEN_MODEL_PATH: HuggingFace 模型名或本地路径
# 首次运行会自动从 HuggingFace 下载（约 15GB），之后缓存到本地

# DeepSeek V4 文本推理配置（纯文本推理 — 云端 API，约 0.02 元/次）
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "deepseek-chat")
# deepseek-chat 是 DeepSeek V4 的 API 模型名
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "你的DeepSeek_API_Key填这里")
# 实际使用时在 .env 文件里填，不要硬编码 API key
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
# DeepSeek 兼容 OpenAI 协议，改 base_url 即可切换

# ============================================================
# 图像采集配置
# ============================================================
DRONE_IMAGE_SIZE = (1920, 1080)          # 无人机传回的图像分辨率
ANALYSIS_INTERVAL_MINUTES = 10           # 分析间隔（分钟）
# 面试考点：为什么 10 分钟？
#   答：防汛场景的实时性需求——水位变化以分钟计而非秒。
#       10 分钟是工程权衡：太短浪费算力，太长错过预警窗口。
#       鄱阳湖历史数据表明，溃坝前水位变化在 30-60 分钟内显著，
#       10 分钟采样间隔足以捕获趋势。

# ============================================================
# 防汛水位阈值（鄱阳湖星子站参考值，单位：米）
# ============================================================
# 四级预警体系：
#   safe     — 正常，无需额外关注
#   watch    — 关注级，加密监测频率
#   warning  — 警戒级，准备应对措施
#   critical — 危险级，可能炸坝分洪
WATER_LEVEL_SAFE = 17.0           # 安全水位线以下
WATER_LEVEL_WATCH = 18.0          # 关注水位线
WATER_LEVEL_WARNING = 19.0        # 警戒水位线（鄱阳湖星子站警戒水位）
WATER_LEVEL_CRITICAL = 19.5       # 危险水位线（接近历史溃坝水位）
WATER_LEVEL_CHANGE_ALERT = 0.5    # 10 分钟内上涨超过 0.5m 触发警报
# 面试考点：这些阈值从哪来？
#   答：参考鄱阳湖水利枢纽工程的水位标准和历史溃坝数据。
#       星子站警戒水位 19.0m 是水利部官方标准。
#       实际部署时需要对接水利部门获取最新标准，通过环境变量覆盖。

# ============================================================
# 方向 A：大坝形变检测阈值（v2.0 新增）
# ============================================================
# 大坝安全检测不止看水位，还要看大坝本身的状态
# 无人机图像中可检测的坝体异常类型：
DAM_ANOMALY_THRESHOLDS = {
    "crack": 0.3,        # 裂缝置信度阈值（VLM 判断"有裂缝"的置信度超过 0.3 即报告）
    "seepage": 0.3,      # 管涌/渗水置信度阈值
    "deformation": 0.4,  # 形变/位移置信度阈值
    "vegetation_change": 0.5,  # 植被异常变化（可能是管涌前兆 — 局部土壤含水率突变）
}
# 面试考点：为什么用置信度阈值而不是二值判断？
#   答：VLM 输出不是 0/1，而是概率。"有裂缝 confidence=0.35"表示
#       VLM 不太确定但有怀疑。设 0.3 的低阈值宁可多报不漏报
#       （防汛场景漏报代价远大于误报）。这与医学影像 AI 的原则一致。

# ============================================================
# 方向 B：多源数据融合配置（v2.0 新增）
# ============================================================
# 真正的防汛决策不能只靠一张图，需要融合多种数据源

# ——— 水文站实时水位（河流流量）———
# 注：水利部水雨情网(http://xxfb.mwr.cn)中文站名被加密混淆，不可用。
#     改用 Open-Meteo Flood API。流量增大 = 上游来水增加 = 水位上涨。
# ——— 水文站实时水位（河流流量）——— API ———
# Open-Meteo Flood API — 免费、无需注册、已验证可用（河流流量 m³/s）
HYDRO_API_BASE = os.getenv(
    "HYDRO_API_BASE",
    "https://flood-api.open-meteo.com/v1/flood"
)
# 参数：?latitude=29.0&longitude=116.0&daily=river_discharge
# 返回：{"daily":{"river_discharge":[12340.5],"time":["..."]}}

# ——— 气象降雨雷达 ———
# Open-Meteo 免费天气 API（无需 API key，学术用途完全免费）
WEATHER_API_BASE = os.getenv(
    "WEATHER_API_BASE",
    "https://api.open-meteo.com/v1/forecast"
)
# 参数示例：?latitude=29.0&longitude=116.0&hourly=precipitation&forecast_days=1
# 返回未来 24 小时逐小时降雨预报，完全免费

# ——— Sentinel-1 SAR 卫星数据 ———
# SAR (Synthetic Aperture Radar) 合成孔径雷达
# 能穿透云层看水位——光学卫星（Sentinel-2）在阴雨天什么也看不见
# 而鄱阳湖汛期恰好天天阴雨。SAR 是防汛的"全天候眼睛"
# 欧空局 Copernicus 项目完全免费，学术用途零成本
SAR_DATA_DIR = PROJECT_ROOT / "data" / "sar_images"
# 存放从 Copernicus Data Space 下载的 SAR 影像（GeoTIFF 格式）
SAR_ENABLED = os.getenv("SAR_ENABLED", "false").lower() == "true"
# SAR 数据处理较重（需要 GDAL/snappy），默认关闭
# 面试时可以说明"架构上已预留，生产环境开启"

# ——— ChromaDB 历史案例库 ———
# VECTOR_DB_DIR 已在下方定义，历史案例存储鄱阳湖历年溃坝/预警记录
# 面试考点：为什么存历史案例？
#   答：防汛决策需要"类比历史"——当前水位 19.3m、降雨 12mm/h，
#       2020 年类似情况炸了坝，2020 年就是最重要的参考。
#       RAG 检索历史案例 = AI 防汛的"经验系统"。

# ============================================================
# 方向 C：预警执行闭环配置（v2.0 新增）
# ============================================================
# Agent 不只要"判断"，还要"执行"——这是 Agent 和普通程序的根本区别

# ——— 短信通知 ———
SMS_ENABLED = os.getenv("SMS_ENABLED", "false").lower() == "true"
# 默认关闭，面试时说"生产环境对接阿里云/腾讯云短信 SDK"
SMS_API_ENDPOINT = os.getenv("SMS_API_ENDPOINT", "")
SMS_EMERGENCY_CONTACTS = os.getenv("SMS_EMERGENCY_CONTACTS", "").split(",")
# 紧急联系人手机号列表，用逗号分隔
# 面试考点：为什么短信通知要独立开关？
#   答：测试环境和生产环境需要不同的通知策略。
#       测试环境关短信（避免误报警），生产环境开短信（人命关天）。

# ——— 邮件通知 ———
EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "false").lower() == "true"
EMAIL_SMTP_HOST = os.getenv("EMAIL_SMTP_HOST", "smtp.qq.com")
EMAIL_SMTP_PORT = int(os.getenv("EMAIL_SMTP_PORT", "587"))
EMAIL_SENDER = os.getenv("EMAIL_SENDER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")  # QQ邮箱授权码，非QQ密码

# ——— 地图标注 ———
MAP_ENABLED = os.getenv("MAP_ENABLED", "false").lower() == "true"
# 高德/百度地图 API，标注撤离路线和危险区域
MAP_API_KEY = os.getenv("MAP_API_KEY", "")

# ============================================================
# 本地通知（不依赖外部服务，始终可用）— 方向 C 的保底方案
# ============================================================
NOTIFICATION_LOG_DIR = PROJECT_ROOT / "notifications"
# 通知记录目录：每次预警决策都落盘，作为审计日志
# 即使短信/邮件服务挂了，本地仍有完整记录

# ============================================================
# 数据路径
# ============================================================
DATA_DIR = PROJECT_ROOT / "data"
DRONE_IMAGES_DIR = DATA_DIR / "drone_images"
HISTORY_DIR = DATA_DIR / "history"
VECTOR_DB_DIR = DATA_DIR / "chromadb"

# ============================================================
# API 服务配置
# ============================================================
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ============================================================
# 启动时自动创建必要的目录（幂等操作 — 重复执行安全）
# ============================================================
DRONE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
SAR_DATA_DIR.mkdir(parents=True, exist_ok=True)
NOTIFICATION_LOG_DIR.mkdir(parents=True, exist_ok=True)
# parents=True: 如果父目录不存在也一并创建
# exist_ok=True: 目录已存在时不报错（幂等）
# 面试考点：为什么在 config.py 里创建目录？
#   答：config 是模块级代码，import 时自动执行。
#       保证后续代码依赖的目录一定存在。
#       这也是 12-Factor 里"启动阶段做环境校验"的体现。
