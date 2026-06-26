# -*- coding: utf-8 -*-
"""
PoyangGuard - Gradio 前端界面 v2.0
v2.0 新增：坝体安全检测结果展示、预警执行状态展示
"""
import gradio as gr
from pathlib import Path
from datetime import datetime
from config import DRONE_IMAGES_DIR
from agent.graph import run_analysis


def analyze(current_img, previous_img):
    """运行完整分析，返回报告、警报、推理、坝体、通知。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cur_path = DRONE_IMAGES_DIR / f"current_{ts}.jpg"
    prev_path = DRONE_IMAGES_DIR / f"previous_{ts}.jpg"
    from PIL import Image
    Image.open(current_img).save(cur_path)
    Image.open(previous_img).save(prev_path)
    try:
        result = run_analysis(str(cur_path), str(prev_path))
    except Exception as e:
        return f"失败: {e}", "", "", "", ""
    report = result.get("report", "")
    alert = result.get("alert_decision", "")
    reasoning = result.get("risk_reasoning", "")
    # 坝体安全摘要
    dam_score = result.get("dam_safety_score")
    dam_anomalies = result.get("dam_anomalies", [])
    dam_text = f"评分: {dam_score}/100\n" if dam_score else "未检测\n"
    for a in dam_anomalies:
        dam_text += f"[{a.get("anomaly_type","?")}] conf={a.get("confidence",0):.0%}: {a.get("description","")}\n"
    # 通知状态
    ns = result.get("notification_statuses", [])
    nf_text = ""
    for s in ns:
        nf_text += f"{s.get("channel","?")}: {s.get("status","?")}\n"
    return report, alert, reasoning, dam_text, nf_text or "无通知"


with gr.Blocks(title="PoyangGuard v2.0") as demo:
    gr.Markdown("# PoyangGuard v2.0 — 多源防汛监测")
    with gr.Row():
        current_input = gr.Image(label="当前图像", type="filepath")
        previous_input = gr.Image(label="历史图像(10分钟前)", type="filepath")
    run_btn = gr.Button("开始分析", variant="primary")
    with gr.Tabs():
        with gr.TabItem("报告"):
            report_output = gr.Textbox(label="分析报告", lines=15)
        with gr.TabItem("警报"):
            alert_output = gr.Textbox(label="警报决策", lines=5)
        with gr.TabItem("推理"):
            reasoning_output = gr.Textbox(label="推理过程", lines=10)
        with gr.TabItem("坝体安全"):
            dam_output = gr.Textbox(label="坝体检测结果", lines=10)
        with gr.TabItem("通知"):
            notify_output = gr.Textbox(label="预警执行状态", lines=8)
    run_btn.click(
        fn=analyze,
        inputs=[current_input, previous_input],
        outputs=[report_output, alert_output, reasoning_output, dam_output, notify_output],
    )

if __name__ == "__main__":
    demo.launch()
