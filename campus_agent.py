"""Day 12 · 综合小项目：校园问答助手（工具调用 + RAG 合体）

把前面学过的四块拼成一个小应用：
  RAG 检索（复用 rag_build 的 search + rag_index）→ 包成一个工具 handbook_search
  其它工具（get_time / get_weather / calc，复用 tool_demo 里的函数）
  Agent 循环（create_agent：模型自己决定调哪个工具、调几次）
  规则（SYSTEM_PROMPT：手册问题必须先查手册、标引用；手册里没有就说没有）

和 rag.py 的区别：以前每次提问都强制走检索；现在由模型判断要不要查手册。

运行：.venv/bin/python campus_agent.py
"""

import json
import os
import threading
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from rag_build import INDEX_JSON, INDEX_NPZ, load_embedder, search
from tool_demo import calc as _calc
from tool_demo import get_time as _get_time
from tool_demo import get_weather as _get_weather

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model_name = os.getenv("LLM_MODEL", "deepseek-flash").strip()

TOP_K = 3

# 启动时把手册块和向量载入内存，给 handbook_search 工具用
chunks = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
with np.load(INDEX_NPZ) as data:
    vectors = data["vectors"]
embedder = load_embedder()

model = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)


# ---------- 1. 工具：整个 RAG 的“检索 + 带来源返回”包成一个函数 ----------
# 引用登记表：同一块资料不管被检索到几次，只占一个编号（每道问题开始时清空）。
# 修的就是上次发现的毛病：模型连调两次 handbook_search，两边编号都从 [1] 开始、引用会撞号。
cited: dict[str, int] = {}
_cite_lock = threading.Lock()  # 模型可能并行调多次 handbook_search，加锁防止编号撞车


def reset_citations() -> None:
    """每道新问题开始前清空登记表，编号从 [1] 重新开始。"""
    cited.clear()


def issued_chunks() -> dict[int, str]:
    """本题已发出的“编号 → 资料块全文”。评测和引用核查要用：光知道编号不够，还得知道 [n] 指的是哪段话。"""
    with _cite_lock:
        return {num: text for text, num in cited.items()}


@tool
def handbook_search(query: str) -> str:
    """在校园手册知识库里检索资料。凡是涉及学校政策、图书馆、奖助学金、宿舍、食堂、校园网、
    体育设施、信息化、实验室、新生报到等问题，都必须先用这个工具查手册。query 传要查的问题。"""
    hits = search(embedder.encode(query), vectors, chunks, top_k=TOP_K)
    blocks: list[str] = []
    for _, c in hits:
        # 用“块全文”当身份：以前出现过就沿用旧编号，否则发一个新编号
        with _cite_lock:
            if c["text"] not in cited:
                cited[c["text"]] = len(cited) + 1
            num = cited[c["text"]]
        blocks.append(f"[{num}] {c['text']}")
    return "\n\n".join(blocks)


@tool
def get_time(city: str) -> str:
    """查询某个城市的当前时间。city 传城市名，例如 北京、上海、纽约、伦敦、东京。"""
    return _get_time(city)


@tool
def get_weather(city: str) -> str:
    """查询某个城市现在的天气和明天的天气预报（实时数据）。city 传城市名，例如 北京、上海、纽约、伦敦、东京。"""
    return _get_weather(city)


@tool
def calc(expression: str) -> str:
    """计算只含数字和 + - * / ( ) 的算式，例如 37*19。"""
    return _calc(expression)


# ---------- 2. 规则：模型按这份说明决定“查手册 / 调别的工具 / 直接答” ----------
SYSTEM_PROMPT = """你是一个简洁的中文校园问答助手。你的能力分三类：
1. 校园手册类问题（政策、图书馆、奖助学金、宿舍、食堂、校园网、体育设施、信息化、实验室、新生报到等）：
   必须先调用 handbook_search 查手册，然后只根据查到的资料回答，并用 [编号] 标注引用；
2. 时间、天气、算术：调用对应工具；
3. 其它闲聊：直接简洁回答，但不要编造学校的任何规定。

如果 handbook_search 返回的资料与问题无关、或者里面没有答案，就回答“手册里没有找到相关信息”，不要猜测。
引用编号以工具返回的 [n] 为准：多次检索的编号是全局统一的（可能接着上次往下编），不要自己改号。
引用要贴着结论：一句话只讲一件事，把 [n] 紧跟在支持这句话的那半句后面；不要把几份资料的内容并成一句只标一个号，也不要把 [n] 丢在句号后面。
非手册来源的信息（时间、天气、算出来的数）不需要标 [编号]。"""

# ---------- 3. create_agent：模型 + 四个工具 + 规则，组成一个会自己调工具的助手 ----------
agent = create_agent(
    model=model,
    tools=[handbook_search, get_time, get_weather, calc],
    system_prompt=SYSTEM_PROMPT,
)


def show_trace(messages: list) -> None:
    """把 agent 自己跑出来的轨迹打出来：调了哪个工具、工具返回了什么、最后怎么答。"""
    for m in messages:
        kind = type(m).__name__
        if kind == "AIMessage":
            if m.tool_calls:
                for tc in m.tool_calls:
                    print(f"  [模型决定调工具] {tc['name']}({tc['args']})")
            elif m.content:
                print(f"  [最终回答] {m.content}")
        elif kind == "ToolMessage":
            text = str(m.content).replace("\n", " ")
            preview = text[:46] + "…" if len(text) > 46 else text
            print(f"  [工具 {m.name} 返回] {preview}")


def main() -> None:
    print("校园问答助手已就绪。试试：北京明天天气怎么样？ / 借书逾期怎么罚？ / 学校校长是谁？ / 15*8 等于几")
    print("输入 /exit 退出。\n")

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

        reset_citations()  # 每道新问题，引用编号从 [1] 重新开始
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print()
        show_trace(result["messages"])
        print()


if __name__ == "__main__":
    main()
