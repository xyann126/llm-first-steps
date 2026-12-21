# llm-first-steps

我的大模型应用学习练习仓库（第 1~2 周）。

## 环境要求

- Python 3.10+
- 依赖：`openai`、`python-dotenv`

## 怎么运行

1. 复制 `.env.example` 为 `.env`，把 `LLM_API_KEY` 换成自己的 DeepSeek key
2. 激活虚拟环境并安装依赖：

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

3. 检查环境是否就绪：

```bash
python check_env.py
```

期望看到：`OK  API key 已配置：长度 xx，末 4 位 xxxx`
## 进度
- [x] Day 0：环境和 API key
