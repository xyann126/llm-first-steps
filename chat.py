"""Day 3 · 多轮对话 + 流式输出

运行：.venv/bin/python chat.py
命令：/reset 清空对话历史   /exit 退出
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

SYSTEM_PROMPT = "你是一个说话简洁的中文助手。"
MAX_TURNS = 5  # 历史里最多保留最近 5 轮（1 轮 = 用户 1 句 + 助手 1 句）

client = OpenAI(api_key=api_key, base_url=base_url)


def trim_history(messages: list[dict]) -> list[dict]:
    """只保留 system 提示 + 最近 MAX_TURNS 轮对话。"""
    system = messages[:1]
    dialog = messages[1:]
    keep = MAX_TURNS * 2  # 每轮 2 条：user + assistant
    if len(dialog) > keep:
        dialog = dialog[-keep:]
        # 裁剪后第一条必须是 user，否则历史会以 assistant 开头
        while dialog and dialog[0]["role"] != "user":
            dialog = dialog[1:]
    return system + dialog


def main() -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_in = total_out = 0  # 本次会话累计 token

    print(f"已连接 {model}。输入你的问题；/reset 清空历史，/exit 退出。\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("（已清空对话历史）\n")
            continue

        messages.append({"role": "user", "content": user_input})
        messages = trim_history(messages)

        print("AI: ", end="", flush=True)

        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"thinking": {"type": "disabled"}},  # 练习先关掉「思考」模式，更快更省
        )

        answer_parts: list[str] = []
        usage = None
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                answer_parts.append(delta.content)
                print(delta.content, end="", flush=True)

        print("\n")
        messages.append({"role": "assistant", "content": "".join(answer_parts)})

        if usage:
            total_in += usage.prompt_tokens or 0
            total_out += usage.completion_tokens or 0
            print(f"（本轮：输入 {usage.prompt_tokens} + 输出 {usage.completion_tokens} = {usage.total_tokens} token｜累计 {total_in + total_out}）")
            print(f"（当前历史 {len(messages) - 1} 条消息，最多保留 {MAX_TURNS} 轮）\n")

    print(f"再见！本次会话共用了 输入 {total_in} + 输出 {total_out} token。")


if __name__ == "__main__":
    main()
