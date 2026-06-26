# -*- coding: utf-8 -*-
"""
PoyangGuard - 日志系统
=============================================================================

这个文件配置了 Python 标准库的 logging 模块，让项目具备生产级的日志能力。

核心概念：为什么需要日志系统？
  你觉得 print() 够用吗？在开发阶段可能够。
  但到了生产环境：
    - print 输出到控制台，进程重启就没了
    - print 不能区分级别（调试/信息/警告/错误）
    - print 不带时间戳，出了问题不知道什么时候发生的
    - print 没法同时输出到文件和终端
    
  logging 模块解决所有这些问题。

面试考点：日志级别
  问：DEBUG / INFO / WARNING / ERROR / CRITICAL 分别什么时候用？
  答：
    DEBUG   — 开发调试时的详细信息（如"变量 x 的值是 3.2"）
    INFO    — 关键业务流程节点（如"Node 1 开始分析图像"）
    WARNING — 可能出问题但不影响运行（如"API 响应慢于预期"）
    ERROR   — 功能出错了但程序还能跑（如"JSON 解析失败，降级处理"）
    CRITICAL — 程序可能要挂了（如"GPU 显存不足，VLM 无法加载"）

面试考点：FileHandler vs StreamHandler
  问：为什么要同时输出到文件和终端？
  答：文件 = 持久化，出问题后能排查（"昨天凌晨3点为什么炸了？"）
      终端 = 实时监控，部署时能立刻看到异常
      而且可以设置不同的级别：
        文件 → DEBUG（记录一切，排查用）
        终端 → INFO（只看关键信息，不刷屏）
"""
import logging
# logging: Python 标准库的日志模块
# 无需额外安装

import sys
# sys: 系统相关功能
# sys.stdout: 标准输出流（终端）

from pathlib import Path
from config import PROJECT_ROOT
# PROJECT_ROOT: 项目根目录，来自 config.py


# ============================================================
# 日志目录
# ============================================================
LOG_DIR = PROJECT_ROOT / "logs"
# 日志文件存放目录：D:\Projects\PoyangGuard\logs
LOG_DIR.mkdir(exist_ok=True)
# mkdir: 创建目录
# exist_ok=True: 目录已存在时不报错（幂等）


# ============================================================
# Logger 配置
# ============================================================
_logger = logging.getLogger("poyangguard")
# getLogger: 获取/创建指定名字的 Logger
# 名字 "poyangguard" 作为命名空间标识
# 面试考点：为什么不用 logging.getLogger() 不带参数？
#   答：不带参数返回 root logger。项目中多个模块各用各的 logger
#       （如 "poyangguard.agent", "poyangguard.models"），
#       通过名称形成层级关系，方便按模块控制日志级别。

_logger.setLevel(logging.DEBUG)
# setLevel: 设置此 Logger 的最低日志级别
# DEBUG = 10: 所有级别（DEBUG=10, INFO=20, WARNING=30, ERROR=40, CRITICAL=50）都能通过
# 设为 DEBUG = 最宽松，让 Handler 各自再过滤

# ----------------------------------------------------------
# FileHandler — 输出到文件
# ----------------------------------------------------------
fh = logging.FileHandler(
    LOG_DIR / "agent.log",
    encoding="utf-8",
)
# FileHandler: 把日志写入文件
# encoding="utf-8": 中文日志不乱码的重要设置
fh.setLevel(logging.DEBUG)
# 文件记录所有 DEBUG 及以上级别——最详细，用于事后排查

# ----------------------------------------------------------
# StreamHandler — 输出到终端
# ----------------------------------------------------------
ch = logging.StreamHandler(sys.stdout)
# StreamHandler: 把日志输出到指定流
# sys.stdout: 标准输出（终端/控制台）
ch.setLevel(logging.INFO)
# 终端只显示 INFO 及以上——不刷屏，但能看到关键信息

# ----------------------------------------------------------
# Formatter — 日志格式
# ----------------------------------------------------------
fmt = logging.Formatter(
    "%(asctime)s | %(levelname)-7s | %(message)s"
)
# Formatter: 定义每行日志的格式
# %(asctime)s:   时间戳（如 "2026-06-18 15:30:22,123"）
# %(levelname)s: 日志级别（如 "INFO"、"ERROR"）
# -7s: 左对齐占 7 个字符宽度（"INFO   "、"WARNING"、"ERROR  "）
# %(message)s:   日志消息正文
# 输出示例: "2026-06-18 15:30:22,123 | INFO    | Node 1 开始分析图像"

fh.setFormatter(fmt)
ch.setFormatter(fmt)

# ----------------------------------------------------------
# 将 Handler 添加到 Logger
# ----------------------------------------------------------
_logger.addHandler(fh)
_logger.addHandler(ch)
# addHandler: 添加一个输出目标
# 一个 Logger 可以有多个 Handler——
# 这里同时送到文件和终端，且各自有独立的级别过滤


# ============================================================
# 对外接口
# ============================================================
def get_logger(name: str = "poyangguard"):
    """
    获取指定名字的 Logger。

    面试考点：为什么不直接 import _logger？
      答：封装。调用方只需要知道 get_logger()，不需要知道内部
          怎么配置的（有几个 Handler、级别是什么）。
          以后要改日志策略（比如加 ELK、加告警），只改这个文件。
    
    Args:
        name: Logger 名称，默认 "poyangguard"

    Returns:
        logging.Logger: 配置好的日志记录器
    """
    return logging.getLogger(name)


# 面试扩展点（面试官可能追问）：
#   问：生产环境日志写在本地文件里，如果服务器挂了日志就丢了，怎么办？
#   答：可以加：
#       1. SocketHandler/UDPHandler — 实时发送到日志中心（如 ELK、Loki）
#       2. 云厂商的日志服务 — AWS CloudWatch、阿里云 SLS
#       3. 定时轮转 — RotatingFileHandler 按大小切分 + 自动上传
#   这个项目当前是单机原型，本地文件够用，但架构上预留了扩展空间。
