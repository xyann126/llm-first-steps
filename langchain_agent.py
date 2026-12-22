"""Day 10 · LangChain 第二步：用 @tool + create_agent 重写工具调用

对照 tool_demo.py / agent_cli.py 的手写版：
  手写：手写 TOOLS（JSON Schema 说明书）+ TOOL_FUNCS 字典 + while 循环 + 手动拼 tool 消息
  框架：普通函数套个 @tool → create_agent(model, tools=[...], system_prompt=...) →
        agent.invoke({"messages": [...]})，循环和消息拼接它都替你做了

运行：.venv/bin/python langchain_agent.py
"""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from tool_demo import calc as _calc
from tool_demo import get_time as _get_time
from tool_demo import get_weather as _get_weather

load_dotenv()

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model_name = os.getenv("LLM_MODEL", "deepseek-flash").strip()

model = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},  # 和手写版一样：关思考
)

# ---------- 1. 同一个本地函数，套一层 @tool ----------
# 函数名 → 工具名；docstring → description（模型靠它决定什么时候用这个工具）；
# 参数名和类型标注 → 自动生成给模型看的参数说明，不用再手写 JSON Schema


@tool
def get_time(city: str) -> str:
    """查询某个城市的当前时间。city 传城市名，例如 北京、上海、纽约、伦敦、东京。"""
    return _get_time(city)


@tool
def get_weather(city: str) -> str:
    """查询某个城市明天的天气。city 传城市名，例如 北京、上海、纽约、伦敦、东京。"""
    return _get_weather(city)


@tool
def calc(expression: str) -> str:
    """计算只含数字和 + - * / ( ) 的算式，例如 37*19。"""
    return _calc(expression)


# ---------- 2. create_agent：把“模型 + 工具 + 提示词”绑成一个 agent ----------
agent = create_agent(
    model=model,
    tools=[get_time, get_weather, calc],
    system_prompt="你是一个简洁的中文助手。涉及时间、天气、算术时请调用工具。",
)

question = "北京现在几点？北京明天天气怎么样？顺便算一下 37*19"
print(f"用户：{question}\n")

# 手写版里那个 while 循环、解析 tool_calls、拼 tool 消息……全在 invoke 里面自动跑
result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print("agent 自己跑完的完整轨迹（这就是手写循环做的事）：")
for m in result["messages"]:
    kind = type(m).__name__
    if kind == "HumanMessage":
        print(f"  [HumanMessage] 用户：{m.content}")
    elif kind == "AIMessage":
        if m.tool_calls:
            for tc in m.tool_calls:
                print(f"  [AIMessage] 模型要求调工具：{tc['name']}({tc['args']})")
        else:
            print(f"  [AIMessage] 最终回答：{m.content}")
    elif kind == "ToolMessage":
        print(f"  [ToolMessage] 工具 {m.name} 返回：{m.content}")

print(f"\n最终回答：{result['messages'][-1].content}")
