"""Day 11 · LangGraph：把 RAG 从“一条直线”改成“一张图”

LCEL 链只能一路向前（retrieve → prompt → model）；LangGraph 能分支、能绕回去：
  起点 → retrieve（检索 top3）→ grade（资料够不够）
                              ├─ 够 ──────→ generate（拼 prompt 出答案）→ 终点
                              └─ 不够 → rewrite（改写问题）→ 回到 retrieve

规则：改写最多 1 次；改写完还不够就照样去 generate，
由 SYSTEM_PROMPT 里“资料找不到就说没有找到”那句兜底。

运行：.venv/bin/python langgraph_rag.py
（先跑过 rag_build.py；检索直接复用你手写的 search）
"""

import json
import os
from pathlib import Path
from typing import TypedDict

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from rag import TOP_K, build_messages  # 复用 SYSTEM_PROMPT 和拼 prompt 的 build_messages
from rag_build import INDEX_JSON, INDEX_NPZ, load_embedder, search  # 复用手写的检索

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
llm_model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

MAX_REWRITES = 1  # 最多改写几次，防止无限循环

llm = ChatOpenAI(
    model=llm_model,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)

chunks = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
with np.load(INDEX_NPZ) as data:
    vectors = data["vectors"]
embedder = load_embedder()


# ---------- 图的“状态”：所有节点共享的一小块数据，读它、回填它 ----------
class State(TypedDict):
    question: str   # 用户原始问题（始终不改）
    query: str      # 这次实际拿去检索的话（可能被改写）
    hits: list      # 检索到的 top3（分数 + 块）
    enough: bool    # 资料够不够回答问题
    rounds: int     # 已经改写了几次
    answer: str     # 最终回答


# ---------- 节点：每个节点就是一个普通函数：读 state → 返回要更新的字段 ----------

def retrieve(state: State) -> dict:
    query = state.get("query") or state["question"]
    hits = search(embedder.encode(query), vectors, chunks, top_k=TOP_K)
    print(f"  [retrieve] 用「{query}」检索 → 最高分 {hits[0][0]:.3f}（{hits[0][1]['section']}）")
    return {"query": query, "hits": hits}


GRADE_TEMPLATE = """下面给出若干段资料和一个问题。请判断这些资料里是否包含能回答该问题的信息。
只回答 YES 或 NO，不要解释。

问题：{question}

资料：
{docs}
"""


def grade(state: State) -> dict:
    """让模型当裁判：检索回来的资料到底能不能回答问题。"""
    docs = "\n\n".join(f"[{i}] {c['text']}" for i, (_, c) in enumerate(state["hits"], 1))
    reply = llm.invoke([HumanMessage(GRADE_TEMPLATE.format(question=state["question"], docs=docs))])
    enough = "YES" in reply.content.upper()
    print(f"  [grade] 资料够不够：{'够' if enough else '不够'}")
    return {"enough": enough}


REWRITE_TEMPLATE = """把下面的问题改写成一句更适合在文档库里检索的问句。
要求：保留关键名词，去掉口语和疑问语气，不要照抄原问题，也不要编造原问题里没有的信息。
例子：晚上十点以后还能进教三吗 → 教三教学楼几点锁门
只输出改写后的句子，不要解释。

问题：{q}"""


def rewrite(state: State) -> dict:
    """把口语问题改成更适合检索的问句（保留名词、去掉疑问语气）。"""
    old = state.get("query") or state["question"]
    reply = llm.invoke([HumanMessage(REWRITE_TEMPLATE.format(q=old))])
    new_query = reply.content.strip().splitlines()[0].strip()
    print(f"  [rewrite] 「{old}」→「{new_query}」")
    return {"query": new_query, "rounds": state.get("rounds", 0) + 1}


def generate(state: State) -> dict:
    """复用 rag.py 的 build_messages：SYSTEM_PROMPT 规矩 + [1][2][3] 资料 + 问题。"""
    print("  [generate] 拼 prompt 调模型生成回答")
    messages = build_messages(state["question"], [c for _, c in state["hits"]])
    reply = llm.invoke(messages)
    return {"answer": reply.content.strip()}


# ---------- 条件边：grade 之后往哪走（返回节点名） ----------
def after_grade(state: State) -> str:
    if state.get("enough"):
        return "generate"
    if state.get("rounds", 0) < MAX_REWRITES:
        return "rewrite"
    return "generate"  # 改写过了还不够：去 generate，靠 SYSTEM_PROMPT 的拒答规矩兜底


# ---------- 把节点和边拼成图，再编译 ----------
builder = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade)
builder.add_node("rewrite", rewrite)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", after_grade, {"rewrite": "rewrite", "generate": "generate"})
builder.add_edge("rewrite", "retrieve")  # 绕回去：改写完再检索一遍
builder.add_edge("generate", END)

graph = builder.compile()


def main() -> None:
    print(graph.get_graph().draw_ascii())  # 把图的样子打印出来
    print("输入问题开始问；/exit 退出。\n")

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

        print()
        result = graph.invoke({"question": question})  # 从 START 开始，按图一路跑
        print(f"\nAI: {result['answer']}\n")


if __name__ == "__main__":
    main()
