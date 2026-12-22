# llm-first-steps

我的大模型应用学习练习仓库：从调通一次 API 开始，一步步手写多轮对话、工具调用、embedding 检索和 RAG。

## 环境要求

- Python 3.10+
- 依赖见 `requirements.txt`：`openai`、`python-dotenv`、`torch`、`sentence-transformers`

## 怎么运行

1. 复制 `.env.example` 为 `.env`，把 `LLM_API_KEY` 换成自己的 DeepSeek key
2. 建虚拟环境并安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

3. 检查环境是否就绪：

```bash
python check_env.py
```

期望看到：`OK  API key 已配置：长度 xx，末 4 位 xxxx`

## 各脚本说明

| 文件 | 内容 |
|---|---|
| `hello_llm.py` | 第一个模型请求：回复、model、finish_reason、usage |
| `chat.py` | 多轮对话 + 流式输出 + 历史裁剪 |
| `tool_demo.py` | 手写 function calling：get_time / calc / get_weather |
| `agent_cli.py` | 多轮对话 + 流式 + 工具调用合体 |
| `embedding_demo.py` | embedding 初体验：句子向量与余弦相似度 |
| `rag_docs/` | RAG 示例知识库（6 篇虚构文档，仅作练习） |
| `rag_build.py` | RAG 建库：切块 → 向量化 → 存索引 |
| `rag.py` | RAG 问答：检索 top 3 → 拼 prompt → DeepSeek 带引用回答 |
| `eval_set.json` | RAG 评测集：42 题（34 道可回答 + 8 道无答案） |
| `eval_rag.py` | RAG 自动评测：检索 / 要点 / 引用 / 拒答 |

RAG 运行顺序：

```bash
python rag_build.py   # 建库（文档变了才需要重跑）
python rag.py         # 问答
python eval_rag.py    # 评测
```

> embedding 模型为 `BAAI/bge-small-zh-v1.5`（约 96MB），脚本已配置 hf-mirror 镜像，本机有缓存后不再联网。

## 手写 RAG 评测结果

`eval_rag.py` 在 42 道题上的结果（`temperature=0`）：

| 指标 | 结果 |
|---|---|
| 检索命中率（期望块出现在 top 3） | 34/34 = 100% |
| 要点全覆盖 | 34/34 = 100% |
| 引用标注正确 | 34/34 = 100% |
| 无答案题正确拒答 | 8/8 = 100% |

说明：知识库只有 6 篇、25 块且为自建虚构文档，题目与文档对应比较直接，分数会偏乐观。

## 进度

- [x] Day 0：环境和 API key
- [x] Day 1：Git 流程，推送到 GitHub
- [x] Day 2：第一个模型请求 `hello_llm.py`
- [x] Day 3：多轮对话 + 流式输出 `chat.py`
- [x] Day 4：工具调用 `tool_demo.py`、`agent_cli.py`
- [x] Day 7：embedding 初体验 `embedding_demo.py`
- [x] Day 8：手写 RAG：建库 `rag_build.py` + 问答 `rag.py`
- [x] Day 9：RAG 评测 `eval_set.json` + `eval_rag.py`（42 题全部通过）
