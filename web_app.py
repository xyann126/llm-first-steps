"""Day 17 · RAG 部署（二）并发保护与限流：很多人同时用会怎样？

Day 16 的服务还缺一层保护：
  - /api/chat 里的助手是串行的（全局引用登记表），多出来的请求只能排队；
    队伍无限长 → 线程被占满、所有人一起变慢
  - 不加限制 → 谁都能刷接口（或者压测脚本跑飞），CPU 和 API 账单一起起飞

所以这一层做三件事：
  1. 排队上限：1 个在跑 + 最多 MAX_WAITING_CHAT 个在等，再多直接 503（busy）
  2. 排队超时：等超过 CHAT_QUEUE_TIMEOUT 秒还没轮到，也回 503（timeout），不让请求无限等
  3. 限流：每个 IP 每分钟最多 RATE_LIMIT_PER_MIN 次（/api/chat 和 /api/search 分开算），
     超了回 429 + Retry-After，告诉对方多久后再试

配置（环境变量，不写死在代码里）：
  RATE_LIMIT_PER_MIN   每分钟每 IP 请求上限（默认 60；设为 0 关闭限流）
  MAX_WAITING_CHAT     /api/chat 最多允许几个请求排队（默认 2）
  CHAT_QUEUE_TIMEOUT   排队最多等几秒（默认 15）

接口和 Day 16 相同，另加：
  GET  /health
  POST /api/search
  POST /api/chat
压测：.venv/bin/python bench.py --help
"""

import logging
import os
import re
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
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

# ---------- 配置：部署环境不同，只改环境变量 ----------
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
DEFAULT_TOP_K = 3
MAX_TOP_K = 5
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))   # 0 = 关闭限流
MAX_WAITING_CHAT = int(os.getenv("MAX_WAITING_CHAT", "2"))
CHAT_QUEUE_TIMEOUT = float(os.getenv("CHAT_QUEUE_TIMEOUT", "15"))

# 日志：同时写到终端和 logs/app.log
if not LOG_DIR.exists():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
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


# ---------- 统一返回 ----------

def ok(data) -> tuple:
    return jsonify({"ok": True, "data": data}), 200


def fail(message: str, status: int, code: str = "bad_request") -> tuple:
    return jsonify({"ok": False, "error": message, "code": code}), status


def rate_limited(retry_after: int) -> tuple:
    resp, status = fail(f"请求太频繁，请 {retry_after} 秒后再试", 429, code="rate_limited")
    resp.headers["Retry-After"] = str(retry_after)  # 告诉客户端多久后可以重试
    return resp, status


def read_question(data: dict) -> tuple[str, str | None]:
    question = str(data.get("question", "")).strip()
    if not question:
        return "", "问题是空的"
    if len(question) > MAX_QUESTION_CHARS:
        return "", f"问题太长啦，{MAX_QUESTION_CHARS} 字以内"
    return question, None


# ---------- 限流：固定窗口，按 (IP, 接口) 计数 ----------
_rate_lock = threading.Lock()
_rate_buckets: dict[tuple[str, str], list] = {}  # (ip, 接口) -> [所在分钟, 已用次数]


def check_rate_limit(endpoint: str) -> tuple[bool, int, int]:
    """放行返回 (True, 剩余次数, 0)；超限返回 (False, 0, 建议重试秒数)。"""
    if RATE_LIMIT_PER_MIN <= 0:
        return True, -1, 0
    now = time.time()
    bucket = int(now // 60)
    key = (request.remote_addr or "unknown", endpoint)
    with _rate_lock:
        window, used = _rate_buckets.get(key, (bucket, 0))
        if window != bucket:  # 进入新的一分钟，重新计数
            window, used = bucket, 0
        if used >= RATE_LIMIT_PER_MIN:
            _rate_buckets[key] = [window, used]
            return False, 0, max(1, int(60 - now % 60))
        used += 1
        _rate_buckets[key] = [window, used]
        if len(_rate_buckets) > 1000:  # 防止字典无限增长：清掉上一分钟的键
            for k in [k for k, v in _rate_buckets.items() if v[0] != bucket]:
                _rate_buckets.pop(k, None)
        return True, RATE_LIMIT_PER_MIN - used, 0


# ---------- 排队：/api/chat 串行执行 + 排队上限 ----------
_agent_lock = threading.Lock()  # 助手全局引用表要求一次只跑一道题
_waiting_chats = 0
_waiting_lock = threading.Lock()


class ChatBusy(Exception):
    """排队没排上：reason = 'busy'（队伍满）或 'timeout'（等太久）。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@contextmanager
def chat_slot():
    """拿一个 /api/chat 的执行名额。拿不到抛 ChatBusy；退出时自动释放。"""
    global _waiting_chats
    with _waiting_lock:
        if _waiting_chats >= MAX_WAITING_CHAT:
            raise ChatBusy("busy")
        _waiting_chats += 1
    acquired = _agent_lock.acquire(timeout=CHAT_QUEUE_TIMEOUT)
    with _waiting_lock:
        _waiting_chats -= 1
    if not acquired:
        raise ChatBusy("timeout")
    try:
        yield
    finally:
        _agent_lock.release()


# ---------- 助手调用 ----------

def run_agent(question: str) -> dict:
    """跑一道题（调用方必须已通过 chat_slot() 拿到名额）。"""
    ca.reset_citations()
    result = ca.agent.invoke({"messages": [{"role": "user", "content": question}]})
    chunks = ca.issued_chunks()

    messages = result["messages"]
    answer = str(messages[-1].content or "")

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

    nums = sorted({int(n) for n in CITE_RE.findall(answer)})
    citations = [{"num": n, "text": chunks[n]} for n in nums if n in chunks]
    return {"answer": answer, "trace": trace, "citations": citations}


# ---------- 路由 ----------

@app.get("/")
def index():
    return UI_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health():
    """健康检查：部署平台每隔几秒调一次，不是 200 就重启 / 报警。"""
    return ok({
        "status": "ok",
        "chunks": len(ca.chunks),
        "embedding_model": MODEL_NAME,
        "llm_model": ca.model_name,
        "top_k": ca.TOP_K,
        "limits": {
            "rate_limit_per_min": RATE_LIMIT_PER_MIN,
            "max_waiting_chat": MAX_WAITING_CHAT,
            "chat_queue_timeout_s": CHAT_QUEUE_TIMEOUT,
        },
    })


@app.post("/api/search")
def api_search():
    """只检索、不调大模型：调 RAG 召回用，不花 token。"""
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    allowed, _remaining, retry = check_rate_limit("search")
    if not allowed:
        log.warning("rid=%s search rate_limited retry_after=%ds", rid, retry)
        return rate_limited(retry)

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
    allowed, _remaining, retry = check_rate_limit("chat")
    if not allowed:
        log.warning("rid=%s chat rate_limited retry_after=%ds", rid, retry)
        return rate_limited(retry)

    data = request.get_json(silent=True) or {}
    question, error = read_question(data)
    if error:
        return fail(error, 400)

    try:
        with chat_slot():
            t_run = time.perf_counter()  # 拿到名额、真正开始跑的时刻（t_run - t0 = 排队等的时间）
            result = run_agent(question)
    except ChatBusy as e:
        message = "现在排队的请求太多，请稍后再试" if e.reason == "busy" else "排队等太久了，请稍后再试"
        log.warning("rid=%s chat rejected reason=%s q=%r", rid, e.reason, question[:40])
        return fail(message, 503, code=e.reason)
    except Exception as e:  # 模型 / 网络出错时把原因回给页面，而不是白屏
        traceback.print_exc()
        log.error("rid=%s chat error: %s", rid, e)
        return fail(f"助手出错了：{e}", 500, code="internal_error")

    result["queued_ms"] = round((t_run - t0) * 1000, 1)        # 排队等了多久
    result["latency_ms"] = round((time.perf_counter() - t_run) * 1000, 1)  # 助手真正跑了多久（不含排队）
    tools = [t["name"] for t in result["trace"] if t["type"] == "call"]
    log.info("rid=%s chat q=%r queued=%.0fms latency=%.0fms tools=%s citations=%d",
             rid, question[:40], result["queued_ms"], result["latency_ms"], tools, len(result["citations"]))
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
    print(f"限流：{RATE_LIMIT_PER_MIN} 次/分钟/IP  |  /api/chat 排队上限：{MAX_WAITING_CHAT} 个，最多等 {CHAT_QUEUE_TIMEOUT:g} 秒")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
