# 🛡️ PoyangGuard — 鄱阳湖防洪风险智能监测Agent

> 面向鄱阳湖流域的多源数据融合大坝安全监测Agent系统

## 项目简介

PoyangGuard 是一个基于 LangGraph 的多智能体防洪预警系统。通过 VLM（视觉语言模型）自动分析无人机/监控图像，提取水位线并检测大坝裂缝、管涌、形变等异常，融合气象API、水文站数据、SAR卫星影像等多源数据，结合 ChromaDB 历史洪灾案例RAG检索，由 LLM 综合推理评估风险等级，实现 Safe → Watch → Warning → Critical 四级预警分流，Critical级自动触发短信/邮件/地图多通道通知闭环。

## 核心亮点

- **五节点 LangGraph Agent流水线**：VLM视觉分析 → 多源数据融合 → RAG历史案例检索 → LLM综合推理 → Conditional Edge分流预警
- **VLM大坝异常检测**：Qwen2.5-VL-7B 本地部署，支持水位线识别、裂缝检测、管涌识别、坝体形变对比
- **多源数据融合**：集成 Open-Meteo 降水API、预留 Sentinel-1 SAR 卫星数据与水文站数据通道，每数据源独立容错
- **Pydantic结构化输出**：ChangeDetectionResult / DamSafetyResult Schema约束VLM输出，解析层优雅降级保证决策链鲁棒
- **ChromaDB RAG**：历史洪灾案例向量检索，LLM类比2020年等相似场景辅助决策
- **四级预警闭环**：Conditional Edge按风险等级分流，低风险直接结束节省API开销，Critical级自动触发多通道通知

## 技术栈

`Python` `LangGraph` `LangChain` `Qwen2.5-VL-7B` `DeepSeek` `FastAPI` `ChromaDB` `Pydantic` `Gradio` `Uvicorn`

## 项目结构

```
PoyangGuard/
├── agent/           # LangGraph Agent 定义（graph/nodes/state）
│   ├── graph.py     # StateGraph + Conditional Edge 流水线
│   ├── nodes.py     # 五节点实现
│   └── state.py     # AgentState 定义 + Pydantic Schema
├── models/          # VLM / LLM 模型封装
│   ├── vlm.py       # Qwen2.5-VL-7B 本地部署与推理
│   └── llm.py       # DeepSeek API 调用封装
├── api/             # FastAPI 后端
│   └── main.py      # RESTful API（图片上传、异步分析）
├── db/              # 数据层
│   └── store.py     # ChromaDB 向量存储
├── ui/              # 前端
│   └── app.py       # Gradio 交互界面
├── utils/           # 工具模块
│   └── log.py       # 日志系统
├── config.py        # 全局配置
└── requirements.txt
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的 DeepSeek API Key

# 启动 FastAPI 后端
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 或启动 Gradio 交互界面
python ui/app.py
```

## 风险等级说明

| 等级 | 条件 | 动作 |
|------|------|------|
| Safe | 水位正常，无异常 | 静默结束 |
| Watch | 水位略高 | 记录日志 |
| Warning | 水位持续上涨 | 通知相关人员 |
| Critical | 高风险溃坝 | 短信+邮件+地图多通道预警 |

## License

MIT
