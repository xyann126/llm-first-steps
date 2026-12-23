"""Day 17 · 压测脚本：量一量服务一次能扛几个请求、排队有多久

用法（先启动 web_app.py）：
  .venv/bin/python bench.py                                  # /api/chat：并发 3、共 6 次
  .venv/bin/python bench.py --concurrency 1 --total 6        # 串行，和并发 3 对比
  .venv/bin/python bench.py --mode search --concurrency 8 --total 24
  .venv/bin/python bench.py --mode chat --concurrency 5 --total 10   # 看“排队满”的 503

看什么：
  成功 / 429 被限流 / 503 排队满或被拒 / 其他失败，各多少个
  客户端耗时（含排队）的 平均、P50、P90、P95、最大
  服务内部耗时 latency_ms（不含排队）—— 和客户端耗时的差 ≈ 排队时间
  吞吐：总请求数 / 总用时（次/秒）
"""

import argparse
import json
import math
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EVAL_PATH = BASE_DIR / "eval_set.json"


def load_questions() -> list[str]:
    """从评测集里挑 6 道有代表性的题循环用：单跳、多跳、长答案都有。"""
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    qs = [x["question"] for x in items if x.get("source") is not None]
    picks = [qs[i] for i in (0, 7, 18, 20, 4, 27) if i < len(qs)]
    return picks or ["借书逾期怎么罚？"]


def post_json(url: str, payload: dict, timeout: float) -> tuple[int, dict, float]:
    """POST 一个 JSON，返回 (HTTP 状态码, 响应体, 客户端耗时 ms)。0 表示连接失败。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, (time.perf_counter() - t0) * 1000
    except urllib.error.HTTPError as e:  # 429 / 503 / 400 都走这里
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        return e.code, body, (time.perf_counter() - t0) * 1000
    except Exception as e:  # 超时、连不上
        return 0, {"error": repr(e)}, (time.perf_counter() - t0) * 1000


def pct(sorted_vals: list[float], p: float) -> float:
    """最近秩法算分位数：P50 就是中位数，P95 是 95% 请求都快于这个值。"""
    if not sorted_vals:
        return 0.0
    idx = max(0, math.ceil(p / 100 * len(sorted_vals)) - 1)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description="校园问答服务压测脚本")
    ap.add_argument("--mode", choices=["chat", "search"], default="chat", help="压哪个接口（默认 chat）")
    ap.add_argument("--concurrency", type=int, default=3, help="同时发几个请求（默认 3）")
    ap.add_argument("--total", type=int, default=6, help="总共发几个请求（默认 6）")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="服务地址")
    ap.add_argument("--k", type=int, default=3, help="search 模式的 top_k")
    ap.add_argument("--timeout", type=float, default=60.0, help="单个请求超时（秒）")
    args = ap.parse_args()

    questions = load_questions()
    path = "/api/chat" if args.mode == "chat" else "/api/search"
    url = args.base_url.rstrip("/") + path

    def make_payload(i: int) -> dict:
        payload = {"question": questions[i % len(questions)]}
        if args.mode == "search":
            payload["k"] = args.k
        return payload

    # 预热 1 次（不计入统计）：排除首次调用 / 首次编码的偶然慢
    st, body, ms = post_json(url, make_payload(0), args.timeout)
    print(f"预热 1 次：{path} -> HTTP {st}, {ms:.0f} ms" + ("" if st == 200 else f"  ({body.get('error')})"))
    if st != 200:
        print("预热失败：确认 web_app.py 已启动、--base-url 没写错。")
        return

    results: list[tuple[int, dict, float]] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        res = post_json(url, make_payload(i), args.timeout)
        with lock:
            results.append(res)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(one, range(args.total)))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r[0] == 200 and r[1].get("ok")]
    r429 = [r for r in results if r[0] == 429]
    r503 = [r for r in results if r[0] == 503]
    bad = [r for r in results if r[0] not in (200, 429, 503)]

    def stats(vals: list[float]) -> str:
        if not vals:
            return "（无）"
        v = sorted(vals)
        return (f"平均 {sum(v) / len(v):.0f} | P50 {pct(v, 50):.0f} | P90 {pct(v, 90):.0f} | "
                f"P95 {pct(v, 95):.0f} | 最大 {v[-1]:.0f}")

    print(f"\n===== 压测结果：{path}  并发 {args.concurrency}  共 {args.total} 次 =====")
    print(f"成功 {len(ok)}  |  429 限流 {len(r429)}  |  503 排队满/超时 {len(r503)}  |  其他失败 {len(bad)}")
    print(f"总耗时 {wall:.2f} s   吞吐 {len(results) / wall:.2f} 次/秒")

    if ok:
        client = [r[2] for r in ok]
        inner = [float(r[1]["data"].get("latency_ms", 0)) for r in ok]
        queued = [float(r[1]["data"].get("queued_ms", 0)) for r in ok]
        print(f"客户端耗时(含排队) ms：{stats(client)}")
        print(f"服务内部耗时(不含排队) ms：{stats(inner)}")
        print(f"排队耗时(queued_ms) ms：{stats(queued)}   平均排队等待 ≈ {sum(queued) / len(queued):.0f} ms")
    if r429:
        codes = {r[1].get("code") for r in r429}
        print(f"429 原因：{', '.join(str(c) for c in codes)}（限流：每分钟每 IP 次数到上限）")
    if r503:
        codes = sorted({str(r[1].get("code")) for r in r503})
        print(f"503 原因：{', '.join(codes)}（busy=排队已满，timeout=等太久）")
    if bad:
        print("其他失败样例：", bad[0][0], str(bad[0][1])[:120])


if __name__ == "__main__":
    main()
