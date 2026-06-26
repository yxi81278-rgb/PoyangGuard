# -*- coding: utf-8 -*-
"""
PoyangGuard - FastAPI 后端服务 v2.0
=============================================================================

v2.0 新增接口：
  POST /analyze           — 原有：上传无人机图，返回分析结果
  POST /analyze/dam       — 新增：上传大坝图，单独做坝体安全检测(方向A)
  POST /notify/trigger    — 新增：手动触发预警通知(方向C)
  GET  /health            — 健康检查
"""

import shutil
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

from config import DRONE_IMAGES_DIR, API_HOST, API_PORT
from agent.graph import run_analysis


app = FastAPI(
    title="PoyangGuard v2.0",
    description="多源防汛风险监测智能体 — 水位检测+坝体安全+多源融合+预警执行",
    version="2.0.0",
)


# ============================================================
# POST /analyze — 核心分析接口（原有 + v2.0 升级）
# ============================================================
@app.post("/analyze")
async def analyze_images(
    current_image: UploadFile = File(...),
    previous_image: UploadFile = File(...),
):
    """上传两张无人机图像，返回完整防汛分析结果。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cur = DRONE_IMAGES_DIR / f"current_{ts}.jpg"
    prev = DRONE_IMAGES_DIR / f"previous_{ts}.jpg"
    for img, p in [(current_image, cur), (previous_image, prev)]:
        with open(p, "wb") as f:
            shutil.copyfileobj(img.file, f)
    try:
        result = run_analysis(str(cur), str(prev))
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    return {
        "risk_level": result.get("risk_level"),
        "risk_reasoning": result.get("risk_reasoning"),
        "current_water_level": result.get("current_water_level"),
        "water_level_change": result.get("water_level_change"),
        "dam_safety_score": result.get("dam_safety_score"),
        "dam_anomalies": result.get("dam_anomalies", []),
        "dam_risk_contribution": result.get("dam_risk_contribution"),
        "report": result.get("report"),
        "alert_decision": result.get("alert_decision"),
        "alert_executed": result.get("alert_executed", False),
        "notification_statuses": result.get("notification_statuses", []),
        "messages": [
            {"role": m.get("role",""), "content": m.get("content","")}
            for m in result.get("messages", [])
        ],
    }


# ============================================================
# POST /analyze/dam — 单独坝体安全检测（v2.0 新增 — 方向A）
# ============================================================
@app.post("/analyze/dam")
async def analyze_dam(image: UploadFile = File(...)):
    """上传单张大坝图像，返回坝体安全检测结果。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = DRONE_IMAGES_DIR / f"dam_{ts}.jpg"
    with open(path, "wb") as f:
        shutil.copyfileobj(image.file, f)
    try:
        from models.vlm import get_vlm_client
        vlm = get_vlm_client()
        result = vlm.analyze_dam_safety(str(path))
        return {
            "dam_condition": result.dam_condition,
            "anomalies": result.anomalies,
            "confidence": result.confidence,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ============================================================
# POST /notify/trigger — 手动触发预警通知（v2.0 新增 — 方向C）
# ============================================================
@app.post("/notify/trigger")
async def trigger_notification(risk_level: str = "critical"):
    """手动触发预警通知。测试用。"""
    try:
        from agent.state import create_initial_state
        fake_state = create_initial_state("", "")
        fake_state["risk_level"] = risk_level
        fake_state["report"] = f"手动触发: risk={risk_level}"
        from agent.nodes import execute_alert
        res = execute_alert(fake_state)
        return {"alert_executed": res.get("alert_executed"), "statuses": res.get("notification_statuses")}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ============================================================
# GET /health — 健康检查
# ============================================================
@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
