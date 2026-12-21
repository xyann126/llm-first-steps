"""Day 0 检查：确认 .env 里的 DeepSeek API key 是否配置好。

用法：python check_env.py
"""

import os
import sys

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()  # 读取同目录下的 .env 文件

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
    model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

    if not api_key:
        print("没找到 LLM_API_KEY。检查两件事：")
        print("  1) 项目目录里有没有 .env 文件（从 .env.example 复制一份）")
        print("  2) .env 里有没有写 LLM_API_KEY=sk-...")
        sys.exit(1)

    if "在这里" in api_key or not api_key.startswith("sk-"):
        print("LLM_API_KEY 还是占位符或者格式不对：应该是 sk- 开头的一长串。")
        sys.exit(1)

    print(f"OK  API key 已配置：长度 {len(api_key)}，末 4 位 {api_key[-4:]}")
    print(f"OK  接口地址：{base_url}")
    print(f"OK  模型：{model}")
    print("Day 0 准备完成。")


if __name__ == "__main__":
    main()
