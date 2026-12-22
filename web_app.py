"""Day 15 · 把校园助手搬上本地网页（后端）

三块拼起来：
  前端页面 web_ui.html —— 输入框 + 聊天气泡 + 调用轨迹 + 引用资料
  后端 web_app.py      —— Flask 起一个本机服务，提供两个地址：
      GET  /            把 web_ui.html 发给浏览器
      POST /api/chat    {"question": "..."} → 调 campus_agent 的 agent → 返回 JSON
  助手 campus_agent    —— 和命令行版是同一套 agent，一行没改

为什么要有“后端”而不是网页直接调模型：
  API key 在 .env 里，只能留在本机程序里用；网页（浏览器）里放 key 等于公开。
  所以浏览器只跟本机的 127.0.0.1:8000 说话，后端再拿 key 去调模型。

运行：.venv/bin/python web_app.py
然后浏览器打开 http://127.0.0.1:8000
"""

import re
import threading
import traceback
from pathlib import Path

from flask import Flask, jsonify, request

import campus_agent as ca

BASE_DIR = Path(__file__).resolve().parent
UI_PATH = BASE_DIR / "web_ui.html"
CITE_RE = re.compile(r"\[(\d+)\]")

app = Flask(__name__)

# 助手的引用登记表是全局的（每题清空），两个请求同时进来会互相清号。
# 本地单人用，直接一把锁把“提问 + 取引用”整套串起来，简单可靠。
_agent_lock = threading.Lock()


def run_agent(question: str) -> dict:
    """跑一道题，把页面上要显示的三样东西整理成 JSON：回答、调用轨迹、引用资料。"""
    with _agent_lock:
        ca.reset_citations()
        result = ca.agent.invoke({"messages": [{"role": "user", "content": question}]})
        chunks = ca.issued_chunks()

    messages = result["messages"]
    answer = str(messages[-1].content or "")

    # 轨迹：模型每次决定调工具记一条 call，工具返回记一条 result
    trace: list[dict] = []
    for m in messages:
        kind = type(m).__name__
        if kind == "AIMessage" and m.tool_calls:
            for tc in m.tool_calls:
                trace.append({"type": "call", "name": tc["name"], "args": tc.get("args", {})})
        elif kind == "ToolMessage":
            text = str(m.content or "")
            trace.append({
                "type": "result",
                "name": m.name,
                "chars": len(text),
                "preview": text[:240].replace("\n", " "),
            })

    # 回答里真正引用到的编号 → 对应资料原文（按编号排好）
    nums = sorted({int(n) for n in CITE_RE.findall(answer)})
    citations = [{"num": n, "text": chunks[n]} for n in nums if n in chunks]

    return {"answer": answer, "trace": trace, "citations": citations}


@app.get("/")
def index():
    return UI_PATH.read_text(encoding="utf-8")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify({"error": "问题是空的"}), 400
    if len(question) > 500:
        return jsonify({"error": "问题太长啦，500 字以内"}), 400
    try:
        return jsonify(run_agent(question))
    except Exception as e:  # 模型 / 网络出错时把原因回给页面，而不是白屏
        traceback.print_exc()
        return jsonify({"error": f"助手出错了：{e}"}), 500


if __name__ == "__main__":
    print("校园问答助手网页版已启动：http://127.0.0.1:8000  （按 Ctrl+C 停止）")
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)
