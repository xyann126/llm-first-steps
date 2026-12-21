"""把 chat.py 的「多轮对话 + 流式输出」和 tool_demo.py 的「工具调用循环」合体。

运行：.venv/bin/python agent_cli.py
命令：/reset 清空历史   /exit 退出
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tool_demo import TOOLS, TOOL_FUNCS

load_dotenv()
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY", "").strip(),
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
)
MODEL = os.getenv("LLM_MODEL", "deepseek-flash").strip()

SYSTEM_PROMPT = "你是一个说话简洁的中文助手。需要查时间、查天气或算数时必须调工具，不要自己编。"
MAX_TURNS = 5         # 对话历史最多留最近 5 轮（1 轮 = 用户 1 句到最终回答）
MAX_TOOL_ROUNDS = 5   # 一句话最多允许模型连续调 5 轮工具


def trim_history(messages: list[dict]) -> list[dict]:
    """保留 system + 最近 MAX_TURNS 个完整回合。

    注意：带工具后不能简单按条数切，必须从某条 user 消息开始切，
    否则会把 assistant(tool_calls) 和它的 tool 结果切散，接口会报错。
    """
    system, dialog = messages[:1], messages[1:]
    user_positions = [i for i, m in enumerate(dialog) if m["role"] == "user"]
    if len(user_positions) > MAX_TURNS:
        dialog = dialog[user_positions[-MAX_TURNS]:]
    return system + dialog


def stream_once(messages: list[dict]):
    """发一次请求：边收边打印文字；同时把流式返回的 tool_calls 碎片拼起来。"""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"thinking": {"type": "disabled"}},
    )

    text_parts: list[str] = []
    calls: dict[int, dict] = {}   # index -> {"id", "name", "arguments"}
    usage = None
    printed_prefix = False

    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        if delta.content:
            if not printed_prefix:
                print("AI: ", end="", flush=True)
                printed_prefix = True
            text_parts.append(delta.content)
            print(delta.content, end="", flush=True)

        # 流式下 tool_calls 是按小块陆续来的：
        # 可能先来 id + name，后面的块只带 arguments 的一部分，要按 index 拼
        for tc in (delta.tool_calls or []):
            slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments

    if printed_prefix:
        print("\n")

    ordered = [calls[i] for i in sorted(calls)]
    return "".join(text_parts), ordered, usage


def run_one_question(messages: list[dict]) -> tuple[int, int]:
    """处理一句用户输入：可能要来回调几轮工具，直到模型给出最终文字。"""
    used_in = used_out = 0

    for _ in range(MAX_TOOL_ROUNDS):
        text, calls, usage = stream_once(messages)
        if usage:
            used_in += usage.prompt_tokens or 0
            used_out += usage.completion_tokens or 0

        # 没有工具请求了：这就是最终回答
        if not calls:
            messages.append({"role": "assistant", "content": text})
            return used_in, used_out

        # 模型要调工具：先把这条 assistant(tool_calls) 记进历史
        messages.append(
            {
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in calls
                ],
            }
        )

        # 逐个执行，把每个结果以 role=tool + tool_call_id 挂回去
        for c in calls:
            name = c["name"]
            print(f"  [工具] {name}({c['arguments']})")
            try:
                args = json.loads(c["arguments"] or "{}")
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
            print(f"  [结果] {result}")
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": str(result)})

    print("（这句话已经连着调了太多轮工具，先停住）")
    return used_in, used_out


def main() -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    total_in = total_out = 0

    print(f"已连接 {MODEL}，可用工具：{', '.join(TOOL_FUNCS)}")
    print("直接提问即可；/reset 清空历史，/exit 退出。\n")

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

        used_in, used_out = run_one_question(messages)
        total_in += used_in
        total_out += used_out
        print(f"（这次输入 {used_in} + 输出 {used_out} token｜累计 {total_in + total_out}）\n")

    print(f"再见！本次会话共用了 输入 {total_in} + 输出 {total_out} token。")


if __name__ == "__main__":
    main()
