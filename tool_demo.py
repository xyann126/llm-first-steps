"""工具调用（function calling）最小示例：模型决定调什么，你的代码真的执行。

运行：.venv/bin/python tool_demo.py
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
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

# Open-Meteo 的 WMO 天气代码 → 中文
WEATHER_CN = {
    0: "晴", 1: "晴间多云", 2: "多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "米雪",
    80: "阵雨", 81: "中阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "雷阵雨伴冰雹",
}

# 外国城市用英文名去查（Open-Meteo 的地名库对中文译名识别不好）；中文城市名直接查
CITY_QUERY = {
    "纽约": "New York", "伦敦": "London", "东京": "Tokyo", "巴黎": "Paris",
    "首尔": "Seoul", "新加坡": "Singapore", "洛杉矶": "Los Angeles",
    "旧金山": "San Francisco", "悉尼": "Sydney", "柏林": "Berlin", "莫斯科": "Moscow",
}

_weather_cache: dict[str, tuple[float, str]] = {}
_WEATHER_TTL = 600  # 同一个城市 10 分钟内不重复请求，省得被接口限流


def _get_json(url: str, timeout: float = 8):
    req = urllib.request.Request(url, headers={"User-Agent": "campus-agent/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_weather(city: str) -> str:
    """真去查：先城市名→经纬度（geocoding），再用经纬度取当前天气 + 今明两天预报（forecast）。"""
    query = CITY_QUERY.get(city, city)
    geo = _get_json("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
        {"name": query, "count": 1, "language": "zh", "format": "json"}))
    places = geo.get("results") or []
    if not places:
        raise ValueError(f"找不到城市「{city}」")
    place = places[0]

    fc = _get_json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,weather_code",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min",
        "timezone": "auto",
        "forecast_days": 2,
    }))

    cur_t = round(fc["current"]["temperature_2m"])
    cur_desc = WEATHER_CN.get(int(fc["current"]["weather_code"]), "未知")
    i = 1 if len(fc["daily"]["time"]) > 1 else 0  # daily[0] 是今天，daily[1] 是明天
    tom_desc = WEATHER_CN.get(int(fc["daily"]["weather_code"][i]), "未知")
    lo = round(fc["daily"]["temperature_2m_min"][i])
    hi = round(fc["daily"]["temperature_2m_max"][i])
    return (f"{city}：现在 {cur_t}℃，{cur_desc}；"
            f"明天（{fc['daily']['time'][i]}）{tom_desc}，气温 {lo}~{hi}℃")


def get_weather(city: str) -> str:
    """查询某个城市现在的天气和明天的天气预报（Open-Meteo 实时接口，免费无需 key）。

    查不到或网络不通时退回 FAKE_WEATHER 的示例数据，保证离线也能演示。
    """
    city = (city or "").strip()
    if not city:
        return "请告诉我城市名，例如：北京"
    cached = _weather_cache.get(city)
    if cached and time.time() - cached[0] < _WEATHER_TTL:
        return cached[1]
    try:
        text = _fetch_weather(city)
        _weather_cache[city] = (time.time(), text)
        return text
    except Exception as exc:
        data = FAKE_WEATHER.get(city)
        if data is None:
            return f"暂时查不到 {city} 的天气（{exc}）"
        condition, temp = data
        return f"{city}明天{condition}，气温 {temp}（实时接口暂时不可用，以上为示例数据）"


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
            "description": "查询某个城市现在的天气和明天的天气预报（实时数据：天气状况、气温）。用户问天气、下雨、冷不冷时使用。",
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
