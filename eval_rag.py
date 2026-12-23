"""Day 9 · RAG 评测：拿 135 道固定题目（可答 110 + 无答案 25），量一量检索和回答的质量

运行：.venv/bin/python eval_rag.py
前提：先跑过 rag_build.py；.env 里有 DeepSeek key（每题调一次模型）

每道可回答的题看三件事：
  检索 —— 该命中的块有没有出现在 top 3 里
  要点 —— 标准答案里的关键词组（expect）有没有都出现在回答里
  引用 —— 回答有没有标 [n]，且编号在 1~3 范围内
每道“资料里没有”的题看一件事：
  拒答 —— 模型有没有说“资料中没有找到相关信息”，而不是瞎编
"""

import json
import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from rag import TOP_K, build_messages
from rag_build import INDEX_JSON, INDEX_NPZ, load_embedder, search

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
llm_model = os.getenv("LLM_MODEL", "deepseek-flash").strip()
EVAL_PATH = BASE_DIR / "eval_set.json"

# 模型表示“资料里没有”时可能用到的说法
REFUSAL_WORDS = [
    "没有找到", "未找到", "没有提及", "未提及", "没有提到", "未提到",
    "没有相关信息", "没有相关", "无法回答", "没有说明", "未说明", "没有说",
]
CITE_RE = re.compile(r"\[(\d+)\]")


def norm(text: str) -> str:
    """去掉空白并转小写，避免“2 万元”和“2万元”这类空格差异影响判断。"""
    return re.sub(r"\s+", "", text).lower()


def main() -> None:
    eval_set = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    chunks = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    with np.load(INDEX_NPZ) as data:
        vectors = data["vectors"]

    embedder = load_embedder()
    client = OpenAI(api_key=api_key, base_url=base_url)

    # 统计用的计数器
    stats = {
        "a_total": 0, "hit": 0, "answer_ok": 0, "cited": 0, "kw_all": 0, "kw_hit": 0,
        "n_total": 0, "refused": 0,
    }
    failures: list[tuple[str, str, str]] = []

    print(f"开始评测：共 {len(eval_set)} 道题，每题调一次模型……\n")

    for idx, item in enumerate(eval_set, 1):
        question = item["question"]

        # ① 检索：和 rag.py 走完全一样的路
        qv = embedder.encode(question)
        hits = search(qv, vectors, chunks, top_k=TOP_K)
        top_sections = [c["section"] for _, c in hits]

        # ② 生成：也和 rag.py 用同一个 build_messages，只是不要流式，方便取完整答案
        messages = build_messages(question, [c for _, c in hits])
        resp = client.chat.completions.create(
            model=llm_model,
            messages=messages,
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        answer = resp.choices[0].message.content or ""
        answer_norm = norm(answer)

        if item["source"] is None:
            # 资料里没有答案的题：应该在拒答
            refused = any(w in answer for w in REFUSAL_WORDS)
            stats["n_total"] += 1
            stats["refused"] += int(refused)
            print(f"[{idx:02d}] 无答案题  拒答 {'✓' if refused else '✗'}  {question}")
            if not refused:
                failures.append((question, "没有拒答，可能编了", answer[:70]))
        else:
            # 资料里有答案的题：查检索、要点、引用
            expected = item["source"] if isinstance(item["source"], list) else [item["source"]]
            hit = all(s in top_sections for s in expected)

            ok_groups = [any(alt in answer_norm for alt in group) for group in item["expect"]]
            answer_ok = all(ok_groups)

            cited = [int(n) for n in CITE_RE.findall(answer)]
            cited_ok = bool(cited) and all(1 <= n <= len(hits) for n in cited)

            stats["a_total"] += 1
            stats["hit"] += int(hit)
            stats["answer_ok"] += int(answer_ok)
            stats["cited"] += int(cited_ok)
            stats["kw_all"] += len(ok_groups)
            stats["kw_hit"] += sum(ok_groups)

            marks = f"检索 {'✓' if hit else '✗'}  要点 {'✓' if answer_ok else '✗'}  引用 {'✓' if cited_ok else '✗'}"
            print(f"[{idx:02d}] 可答题  {marks}  {question}")

            if not (hit and answer_ok and cited_ok):
                reasons = []
                if not hit:
                    reasons.append(f"期望 {expected}，实际 top3 是 {top_sections}")
                if not answer_ok:
                    missed = [g for g, ok in zip(item["expect"], ok_groups) if not ok]
                    reasons.append(f"漏了要点 {missed}")
                if not cited_ok:
                    reasons.append("没标引用或编号超出 1~3")
                failures.append((question, "；".join(reasons), answer[:80]))

    # ---------- 汇总 ----------
    a, n = stats["a_total"], stats["n_total"]
    print("\n================ 汇总 ================")
    print(f"答案在资料里的题：{a} 道")
    print(f"  检索命中率（要找的块出现在前 {TOP_K}）：{stats['hit']}/{a} = {stats['hit'] / a:.0%}")
    print(f"  要点全覆盖：{stats['answer_ok']}/{a} = {stats['answer_ok'] / a:.0%}")
    print(f"  要点命中比例（按小点算）：{stats['kw_hit']}/{stats['kw_all']} = {stats['kw_hit'] / stats['kw_all']:.0%}")
    print(f"  引用标注正确：{stats['cited']}/{a} = {stats['cited'] / a:.0%}")
    print(f"答案不在资料里的题：{n} 道")
    print(f"  正确拒答：{stats['refused']}/{n} = {stats['refused'] / n:.0%}")

    if failures:
        print(f"\n没拿满分的题（{len(failures)} 道）：")
        for q, why, ans in failures:
            print(f"  - {q}\n      原因：{why}\n      回答：{ans}…")
    else:
        print("\n全部通过。")


if __name__ == "__main__":
    main()
