"""Day 10 · LangChain 第一步：用框架再调一次模型

对照 hello_llm.py 和 chat.py：
  手写：OpenAI(api_key=..., base_url=...) → client.chat.completions.create(model=, messages=[{...}])
  框架：ChatOpenAI(model=..., api_key=..., base_url=...) → model.invoke([SystemMessage(...), HumanMessage(...)])

变化只有一个：messages 从普通 dict 变成了消息对象；返回值从一整个 response
变成了一条 AIMessage，回答直接在 .content 里。

运行：.venv/bin/python langchain_demo.py
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model_name = os.getenv("LLM_MODEL", "deepseek-flash").strip()

# 手写时“客户端”和“模型名”是分开的，这里合成一个 ChatOpenAI 对象
model = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},  # 和手写时一样：关掉思考模式
)

messages = [
    SystemMessage("你是一个说话简洁的中文助手。"),
    HumanMessage("用一句话解释：RAG 是什么？"),
]

print("=== 1) invoke：一次拿回整段回答（对应 hello_llm.py）===")
resp = model.invoke(messages)
print("返回类型：", type(resp).__name__)
print("回答：", resp.content)
print("用量：", resp.usage_metadata)

print("\n=== 2) stream：流式输出（对应 chat.py）===")
for chunk in model.stream(messages):
    print(chunk.content, end="", flush=True)
print()
