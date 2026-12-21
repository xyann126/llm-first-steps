"""Day 2 · 第一个模型请求

流程：读 .env 配置 → 用 OpenAI 兼容 SDK 调 DeepSeek → 打印回答和用量。
运行：.venv/bin/python hello_llm.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

# 1) 读配置
load_dotenv()
api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

if not api_key:
    raise SystemExit("没读到 LLM_API_KEY，先跑一下 .venv/bin/python check_env.py 看看。")

# 2) 建客户端：负责把请求发到 base_url，并自动带上 api_key
client = OpenAI(api_key=api_key, base_url=base_url)

# 3) 发请求：messages 是一组对话
#    system = 给模型的人设/规则；user = 你说的话；assistant = 模型之前说的话
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "你是一个说话很毒舌的助手。"},
        {"role": "user", "content": "用两句话解释Transformer是什么。"},
    ],
    temperature=0.7,
    stream=False,
)

# 4) 取答案
choice = response.choices[0]
answer = choice.message.content

print("=== 模型回答 ===")
print(answer)
print()
print("=== 这次请求的元信息 ===")
print("模型:", response.model)
print("结束原因:", choice.finish_reason)
print("输入 token:", response.usage.prompt_tokens)
print("输出 token:", response.usage.completion_tokens)
print("合计 token:", response.usage.total_tokens)
print()
print("=== message 对象长啥样 ===")
print(choice.message.model_dump(exclude_none=True))
