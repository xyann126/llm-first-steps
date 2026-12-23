"""Day 16 · RAG 部署第一步：把“个人电脑上的 Demo”改成“能交付的服务”

Day 15 的 web_app.py 只能在自己电脑上打开。按“部署”的要求，缺四样东西：
  1. 配置外置 —— HOST / PORT 从环境变量读，换机器、换端口不用改代码
  2. 健康检查 —— GET /health，部署平台 / 运维靠它判断服务是不是活着
  3. 统一接口 —— 成功统一 {ok: true, data: ...}，失败统一 {ok: false, error: ...}
  4. 可观测   —— 每个请求一行日志（request_id、问题、耗时、调了哪些工具、引用数），
                 并把耗时回传给页面（latency_ms）

接口一览：
  GET  /              聊天页面
  GET  /health        健康检查：知识块数量、模型名
  POST /api/search    {"question": "...", "k": 3} 只检索不生成（调 RAG 用）
  POST /api/chat      {"question": "..."} 调校园助手，返回回答 + 轨迹 + 引用 + 耗时

运行：.venv/bin/python web_app.py
换端口：PORT=9000 .venv/bin/python web_app.py
"""

import logging
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request

import campus_agent as ca
from rag_build import MODEL_NAME

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

UI_PATH = BASE_DIR / "web_ui.html"
LOG_DIR = BASE_DIR / "logs"
CITE_RE = re.compile(r"\[(\d+)\]")

# 部署配置全部走环境变量：代码里不写死，换环境只改环境
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
DEFAULT_TOP_K = 3
MAX_TOP_K = 5

# 日志：同时写到终端和 logs/app.log（部署后出问题就靠它查）
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("campus-agent")

app = Flask(__name__)

# 助手的引用登记表是全局的（每题清空），两个请求同时进来会互相清号。
# 本地单人用，一把锁把“提问 + 取引用”整套串起来，简单可靠。
_agent_lock = threading.Lock()


def ok(data) -> tuple:
    """统一的成功返回。"""
    return jsonify({"ok": True, "data": data}), 200


def fail(message: str, status: int, code: str = "bad_request") -> tuple:
    """统一的失败返回：HTTP 状态码 + 机器能识别的 code + 给人看的 message。"""
    return jsonify({"ok": False, "error": message, "code": code}), status


def read_question(data: dict) -> tuple[str, str | None]:
    """取出并校验问题。返回 (问题, 错误信息)。"""
    question = str(data.get("question", "")).strip()
    if not question:
        return "", "问题是空的"
    if len(question) > MAX_QUESTION_CHARS:
        return "", f"问题太长啦，{MAX_QUESTION_CHARS} 字以内"
    return question, None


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


# ---------- 路由 ----------

@app.get("/")
def index():
    return UI_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health():
    """健康检查：部署平台每隔几秒调一次，不是 200 就会重启 / 报警。"""
    return ok({
        "status": "ok",
        "chunks": len(ca.chunks),
        "embedding_model": MODEL_NAME,
        "llm_model": ca.model_name,
        "top_k": ca.TOP_K,
    })


@app.post("/api/search")
def api_search():
    """只做检索、不调大模型：方便调 RAG 的召回效果，也便宜（不花 token）。"""
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    question, error = read_question(data)
    if error:
        return fail(error, 400)

    try:
        k = int(data.get("k", DEFAULT_TOP_K))
    except (TypeError, ValueError):
        return fail("k 必须是整数", 400)
    k = max(1, min(k, MAX_TOP_K))

    hits = ca.search(ca.embedder.encode(question), ca.vectors, ca.chunks, top_k=k)
    results = [
        {"rank": i, "score": round(float(score), 4), "doc": c["doc"], "section": c["section"], "text": c["text"]}
        for i, (score, c) in enumerate(hits, 1)
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info("rid=%s search q=%r k=%d latency=%.0fms hits=%s",
             rid, question[:40], k, latency_ms, [r["section"] for r in results])
    return ok({"question": question, "k": k, "results": results, "latency_ms": latency_ms})


@app.post("/api/chat")
def api_chat():
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    question, error = read_question(data)
    if error:
        return fail(error, 400)

    try:
        result = run_agent(question)
    except Exception as e:  # 模型 / 网络出错时把原因回给页面，而不是白屏
        traceback.print_exc()
        log.error("rid=%s chat error: %s", rid, e)
        return fail(f"助手出错了：{e}", 500, code="internal_error")

    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    tools = [t["name"] for t in result["trace"] if t["type"] == "call"]
    log.info("rid=%s chat q=%r latency=%.0fms tools=%s citations=%d",
             rid, question[:40], result["latency_ms"], tools, len(result["citations"]))
    return ok(result)


@app.errorhandler(404)
def not_found(_e):
    return fail("接口或页面不存在", 404, code="not_found")


@app.errorhandler(405)
def method_not_allowed(_e):
    return fail("请求方法不对（GET / POST 用错了）", 405, code="method_not_allowed")


if __name__ == "__main__":
    print(f"校园问答助手服务已启动：http://{HOST}:{PORT}  （Ctrl+C 停止）")
    print(f"健康检查：http://{HOST}:{PORT}/health  |  日志：{LOG_DIR / 'app.log'}")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
