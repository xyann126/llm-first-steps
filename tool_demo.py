"""工具调用（function calling）最小示例：模型决定调什么，你的代码真的执行。

运行：.venv/bin/python tool_demo.py
"""

import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY", "").strip(),
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
)
MODEL = os.getenv("LLM_MODEL", "deepseek-flash").strip()

# ---------- 1. 本地真正干活的函数 ----------

CITY_TZ = {
    "北京": "Asia/Shanghai",
    "上海": "Asia/Shanghai",
    "纽约": "America/New_York",
    "伦敦": "Europe/London",
    "东京": "Asia/Tokyo",
}


def get_time(city: str) -> str:
    """查询某个城市的当前时间。"""
    tz = CITY_TZ.get(city.strip())
    if tz is None:
        return f"不支持的城市：{city}（支持：{'、'.join(CITY_TZ)}）"
    return datetime.now(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M:%S")


def calc(expression: str) -> str:
    """计算只含数字和 + - * / ( ) 的算式。"""
    expr = expression.strip().replace("×", "*").replace("÷", "/")
    if not re.fullmatch(r"[\d\s+\-*/().]+", expr):
        return f"算式里有不支持的字符：{expression}"
    try:
        value = eval(expr, {"__builtins__": {}}, {})  # 仅限练习：先用正则限制了字符
        return f"{expression} = {value}"
    except Exception as exc:
        return f"算不出来：{exc}"


FAKE_WEATHER = {
    "北京": ("暴雨", "0~2℃"),
    "上海": ("多云", "8~15℃"),
    "纽约": ("小雨", "2~7℃"),
    "伦敦": ("阴", "4~9℃"),
    "东京": ("晴", "7~14℃"),
}


def get_weather(city: str) -> str:
    """查询某个城市明天的天气（练习用模拟数据，真实项目里换成天气 API）。"""
    data = FAKE_WEATHER.get(city.strip())
    if data is None:
        return f"暂无 {city} 的天气数据（支持：{'、'.join(FAKE_WEATHER)}）"
    condition, temp = data
    return f"{city}明天{condition}，气温 {temp}"


# 函数名 -> 函数对象：模型只给名字，我们照名字找函数
TOOL_FUNCS = {"get_time": get_time, "calc": calc, "get_weather": get_weather}

# ---------- 2. 给模型看的「工具说明书」 ----------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询某个城市的当前时间。用户问几点、现在时间时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，例如：北京、纽约、伦敦、东京"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "计算一个算术表达式，例如 37*19 或 (100-12)/4。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "只含数字和 + - * / ( ) 的算式"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市明天的天气（天气状况和气温）。用户问天气、下雨、冷不冷时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，例如：北京、上海、纽约"},
                },
                "required": ["city"],
            },
        },
    },
]


# ---------- 3. 主循环：模型要调工具就执行，再喂回去，直到它给出最终回答 ----------

def answer(question: str, max_steps: int = 5) -> str:
    messages = [
        {"role": "system", "content": "你是一个会使用工具的简洁助手。需要时间或算数时必须调工具，不要自己猜。"},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            extra_body={"thinking": {"type": "disabled"}},
        )
        msg = resp.choices[0].message
        print(f"[第 {step} 轮] finish_reason={resp.choices[0].finish_reason}")

        if not msg.tool_calls:
            print("[模型给出最终回答]")
            return msg.content or ""

        # 把「模型要调工具」这条 assistant 消息记进历史
        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # 逐个执行模型要求的工具
        for tc in msg.tool_calls:
            name = tc.function.name
            print(f"  模型请求调用 {name}，原始参数：{tc.function.arguments}")
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                result = "参数不是合法 JSON"
            else:
                func = TOOL_FUNCS.get(name)
                if func is None:
                    result = f"没有这个工具：{name}"
                else:
                    try:
                        result = func(**args)
                    except Exception as exc:
                        result = f"工具执行出错：{exc}"
            print(f"  本地执行结果：{result}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
            )

    return "超过最大轮数，模型还在调工具。"


if __name__ == "__main__":
    q = "现在北京和纽约各是几点？北京明天天气怎么样？广州明天天气怎么样？顺便算一下 37*19+5 等于多少。"
    print("用户：", q)
    print("最终回答：", answer(q))
