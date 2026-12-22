"""Day 8 · 手写 RAG 第二步：问答

问题 → 变成向量 → 检索最像的 3 块 → 拼进 prompt → DeepSeek 只依据资料回答，并标引用 [1][2][3]

运行：.venv/bin/python rag.py
（前提：先跑过 rag_build.py，生成 rag_index.json 和 rag_index.npz）
"""

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from rag_build import INDEX_JSON, INDEX_NPZ, search, load_embedder  # 复用建库脚本里的路径、检索函数和模型加载

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
llm_model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

TOP_K = 3  # 每次取最相关的 3 块给大模型看

SYSTEM_PROMPT = """你是一个只依据给定资料回答问题的助手，请遵守以下规则：
1. 只使用【资料】里的内容回答，不要使用资料之外的知识；
2. 回答中每一个关键结论后面都用 [编号] 标注出处，例如：图书馆晚上 10 点闭馆 [1]；
3. 如果【资料】里找不到能回答问题的内容，就直接回答“提供的资料中没有找到相关信息”，不要猜测；
4. 用简洁的中文回答。"""


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """把检索到的几块资料按 [1][2][3] 编号，和问题一起拼成一条 user 消息。"""
    material = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【资料】\n{material}\n\n【问题】\n{question}"},
    ]


def main() -> None:
    if not (INDEX_JSON.exists() and INDEX_NPZ.exists()):
        print("找不到索引文件，请先运行：.venv/bin/python rag_build.py")
        return

    chunks = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    with np.load(INDEX_NPZ) as data:
        vectors = data["vectors"]

    print(f"已载入 {len(chunks)} 块资料。输入问题提问；/exit 退出。\n")
    embedder = load_embedder()  # 只用来把“问题”变成向量
    client = OpenAI(api_key=api_key, base_url=base_url)

    while True:
        try:
            question = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question == "/exit":
            break

        # 第 1 步 · 检索：问题 → 向量 → 和 25 块比相似度 → 取最像的 3 块
        qv = embedder.encode(question)
        hits = search(qv, vectors, chunks, top_k=TOP_K)
        print("\n【检索到 top 3】")
        for rank, (score, c) in enumerate(hits, 1):
            print(f"  [{rank}] {score:.3f}  {c['doc']} / {c['section']}")

        # 第 2 步 · 生成：把 3 块资料和问题拼成 prompt，交给 DeepSeek 流式回答
        messages = build_messages(question, [c for _, c in hits])
        print("\nAI: ", end="", flush=True)

        stream = client.chat.completions.create(
            model=llm_model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"thinking": {"type": "disabled"}},
        )

        usage = None
        for piece in stream:
            if piece.usage:
                usage = piece.usage
            if not piece.choices:
                continue
            delta = piece.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)

        print("\n")
        if usage:
            print(f"（输入 {usage.prompt_tokens} + 输出 {usage.completion_tokens} = {usage.total_tokens} token）\n")


if __name__ == "__main__":
    main()
