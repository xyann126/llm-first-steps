# llm-first-steps

我的大模型应用学习练习仓库：从调通一次 API 开始，一步步手写多轮对话、工具调用、embedding 检索和 RAG。

## 环境要求

- Python 3.10+
- 依赖见 `requirements.txt`：`openai`、`python-dotenv`、`torch`、`sentence-transformers`、LangChain 系列、`langgraph`、`grandalf`（画图用）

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
| `tool_demo.py` | 手写 function calling：get_time / calc / get_weather（Open-Meteo 实时天气，失败回退示例数据） |
| `agent_cli.py` | 多轮对话 + 流式 + 工具调用合体 |
| `embedding_demo.py` | embedding 初体验：句子向量与余弦相似度 |
| `rag_docs/` | RAG 示例知识库（14 篇虚构文档、83 块，仅作练习） |
| `rag_build.py` | RAG 建库：切块 → 向量化 → 存索引 |
| `rag.py` | RAG 问答：检索 top 3 → 拼 prompt → DeepSeek 带引用回答 |
| `eval_set.json` | RAG 评测集：135 题（110 道可回答 + 25 道无答案） |
| `eval_rag.py` | RAG 自动评测：检索 / 要点 / 引用 / 拒答 |
| `langchain_demo.py` | LangChain 入门：ChatOpenAI 的 invoke / stream |
| `langchain_agent.py` | 用 `@tool` + `create_agent` 重写工具调用 |
| `langchain_rag.py` | 用 LangChain 组件重写 RAG（切块 / 向量库 / 检索 / 链） |
| `langgraph_rag.py` | LangGraph 状态图版 RAG：检索 → 评分 → 改写 → 再检索 |
| `campus_agent.py` | 综合项目：校园问答助手（agent 自己决定查手册 / 调工具） |
| `agent_eval_extra.json` | 助手的 15 道扩展评测题（天气 / 时间 / 算术 / 闲聊 / 混合 / 手册混合） |
| `eval_agent.py` | 助手自动评测（150 题，含 `--quick` 抽样） |
| `cite_audit.py` | 引用内容核查：`[n]` 那处资料到底支不支持这句话（数字核对 + 模型裁判） |
| `web_app.py` | 网页版后端（Flask）：`/` 发页面、`/api/chat` 调助手返回回答 + 轨迹 + 引用 |
| `web_ui.html` | 网页版前端：聊天气泡、调用轨迹折叠面板、引用资料卡片 |
| `bench.py` | 压测脚本：并发压 `/api/chat` 或 `/api/search`，统计成功率、P50/P95、吞吐与排队耗时 |

RAG 运行顺序：

```bash
python rag_build.py   # 建库（文档变了才需要重跑）
python rag.py         # 问答
python eval_rag.py    # 评测
python langchain_rag.py
python langgraph_rag.py
python campus_agent.py      # 交互式校园助手
python eval_agent.py --quick  # 助手评测抽样（全量约 3 分钟；--quick 约 1 分钟）
python cite_audit.py        # 引用内容核查（--quick 抽样，约 25 秒）
python web_app.py           # 网页版：浏览器打开 http://127.0.0.1:8000
```

> embedding 模型为 `BAAI/bge-small-zh-v1.5`（约 96MB），脚本已配置 hf-mirror 镜像，本机有缓存后不再联网。

## 手写 RAG 评测结果

`eval_rag.py` 在 135 道题上的结果（可答 110 + 无答案 25，`temperature=0`）：

| 指标 | 结果 |
|---|---|
| 检索命中率（期望块出现在 top 3） | 110/110 = 100% |
| 要点全覆盖 | 110/110 = 100% |
| 要点命中比例（按小点算） | 150/150 = 100% |
| 引用标注正确 | 110/110 = 100% |
| 无答案题正确拒答 | 25/25 = 100% |

说明：知识库 14 篇、83 块，均为自建虚构文档，题目与文档对应比较直接，分数会偏乐观（真实场景要难得多）。

扩容记录：知识库从 6 篇 / 25 块 → **14 篇 / 83 块**（新增选课与教务、校园交通与出入、学生组织与社团、学术活动与实践、生活服务与设施、就业与职业发展、资助与心理健康、校园安全与应急 8 篇）；评测集从 42 题 → **135 题**（可答 110 + 无答案 25）。原来 8 道无答案题里“校车几点发车 / 有哪些社团 / 研究生可以转专业吗”3 道被新文档覆盖，改成了可答题，另外补了 20 道新无答案题。

`langchain_rag.py` 的检索结果与手写版一致（改用 `MarkdownHeaderTextSplitter` 按标题切块后）；`langgraph_rag.py` 演示了检索分数不够 → 改写问题 → 再检索的循环。

## 校园问答助手评测结果

`campus_agent.py` 在 150 道题上的结果（`temperature=0`，`eval_agent.py`）：

| 类别 | 指标 | 结果 |
|---|---|---|
| 手册可答题 110 道 | 调了 handbook_search | 110/110 = 100% |
| | 要点覆盖 | 110/110 = 100% |
| | 引用编号合法 | 110/110 = 100% |
| 手册无答案题 25 道 | 先查手册且正确拒答 | 25/25 = 100% |
| 新增题 15 道 | 工具选择正确 | 15/15 = 100% |
| | 结果正确（要点 / 正则 / 引用） | 15/15 = 100% |

天气工具 `get_weather` 接的是 Open-Meteo 实时接口（当前气温 + 明天预报，同一城市 10 分钟内缓存，接口不通时退回示例数据）。评测里天气题只查“有没有调 `get_weather`、回答里有没有气温、城市对不对”，不写死具体温度。

引用去重：多次调 `handbook_search` 时，同一块资料共用一个编号（全局登记表 `cited`，每题 `reset_citations()` 清空），避免两次检索各自从 `[1]` 编号导致引用撞号。

## 引用内容核查（`cite_audit.py`）

`eval_agent.py` 只查了“`[n]` 是工具发过的编号”，编号合法不等于引对了。`cite_audit.py` 在 113 道会带引用的题上进一步核对“这句结论是否真被 `[n]` 那段资料支持”：

- **切引句**：一个 `[n]` 负责它前面、上一个 `[n]` 之后的文字；`[1][2]` 连着标或整句只有一个引用时退回整句；列表项、领起句（“材料如下”）会带上上下文
- **数字核对**（规则）：引句里的阿拉伯数字要能在被引资料里找到，如 `800`、`22:00`、`1.2`
- **内容核对**（模型裁判）：把（引句, 资料原文）交给模型判 `SUPPORTED / PARTIAL / UNSUPPORTED`

结果：113 题共 **221 处引用**，编号是工具发过的 221/221 = 100%，数字核对 138/139 = 99%，内容支持 217/221 = 98%（PARTIAL 2、UNSUPPORTED 2）。被标出的 4 条人工看过：

- 1 条是模型把两段资料并成一句、只标了前一个号（老毛病偶发，早先在 42 题版也出现过一次）
- 1 条是题目自己多写了“校外车辆”，资料只写“临时停车每小时 5 元”——题目措辞比资料更具体
- 2 条回答本身逐条标了 `[1]` 没有问题，是核查脚本把“需要办理以下手续：”这类领起句连同后面的列表当成一整句来核对，属于切句的边界情况

`SYSTEM_PROMPT` 里保留了那条“引用要贴着结论，一句话只讲一件事，不要把几份资料并成一句只标一个号”。（模型回答每次措辞略有不同，数字会小幅波动；全量约 3 分钟，`--quick` 约 1 分钟。）

## 网页版（本地）

```bash
python web_app.py    # 终端显示“已启动”，浏览器打开 http://127.0.0.1:8000
```

- 浏览器只跟本机 `127.0.0.1:8000` 通信；`web_app.py` 在后端拿 `.env` 里的 key 调模型，key 不会出现在网页里。
- 每次回答下面可以展开**调用轨迹**（调了哪个工具、返回多少字）和**引用资料**（`[n]` 对应的手册原文，点回答里的 `[n]` 可跳到对应卡片）。
- 服务是阻塞式一问一答：助手回答完才显示整条消息（没有做逐字流式）；引用登记表是全局的，所以后端加锁把请求串行。
- 目前只监听本机 `127.0.0.1`，别人访问不到；要分享链接需要另做后端部署。

### 接口（Day 16 服务化改造）

返回值统一为 `{"ok": true, "data": ...}` 或 `{"ok": false, "error": "...", "code": "..."}`。

| 接口 | 作用 |
|---|---|
| `GET /` | 聊天页面 |
| `GET /health` | 健康检查：知识块数、embedding / LLM 模型名、top_k |
| `POST /api/search` | `{"question": "...", "k": 3}` 只检索不生成，返回相似度、小节、原文（不花 token，调 RAG 用） |
| `POST /api/chat` | `{"question": "..."}` 调校园助手，返回回答、调用轨迹、引用资料、`latency_ms` |

- 配置走环境变量：`HOST`（默认 `127.0.0.1`）、`PORT`（默认 `8000`）、`MAX_QUESTION_CHARS`（默认 500）；例如 `PORT=9000 python web_app.py`
- 每个请求写一行日志到 `logs/app.log`：`rid`、问题、耗时(ms)、调用的工具、引用数；页面回复下方显示“耗时 x.xx s”

### 并发保护与限流（Day 17）

`/api/chat` 的助手是串行的（全局引用登记表），所以做了排队上限和超时；两个接口都按 IP 限流。

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `RATE_LIMIT_PER_MIN` | 60 | 每个 IP 每分钟最多请求数（`/api/chat`、`/api/search` 分别计数；0 = 关闭） |
| `MAX_WAITING_CHAT` | 2 | `/api/chat` 最多几个请求在排队（1 个在跑 + 2 个等） |
| `CHAT_QUEUE_TIMEOUT` | 15 | 排队最多等多少秒 |

返回码：`429 rate_limited`（限流，带 `Retry-After` 头）｜`503 busy`（排队已满）｜`503 timeout`（排队超时）｜`400 bad_request`｜`500 internal_error`。
`/api/chat` 的返回里新增 `queued_ms`（排队等了多久）和 `latency_ms`（助手真正跑了多久，不含排队）。

压测：

```bash
python bench.py                                              # /api/chat：并发 3、共 6 次
python bench.py --mode search --concurrency 8 --total 16     # 检索接口
python bench.py --mode chat --concurrency 5 --total 5        # 5 个并发同时打，能看到 503 busy
```

实测（M1 / 8G，`RATE_LIMIT_PER_MIN=60`）：

| 场景 | 成功 | 总耗时 | 吞吐 | 客户端 P95 | 服务内部 P95 | 平均排队 |
|---|---|---|---|---|---|---|
| `/api/chat` 串行 6 题 | 6/6 | 7.49 s | 0.80 次/秒 | 1549 ms | 1546 ms | 0 ms |
| `/api/chat` 并发 3，同 6 题 | 6/6 | 7.48 s | 0.80 次/秒 | 4654 ms | 1636 ms | 1676 ms |
| `/api/chat` 并发 5 | 3/5（2 个 503 busy） | 3.55 s | — | — | 1483 ms | 1155 ms |
| `/api/search` 并发 8，16 次 | 16/16 | 0.07 s | 216 次/秒 | 43 ms | 38 ms | 0 ms |

结论：助手串行时，加并发不会提高吞吐（0.80 次/秒不变），只会把时间花在排队上；所以并发上限 + 限流是保护，而不是加速。

### 容器化（Day 18）

三个文件：`Dockerfile`（怎么造镜像）｜`.dockerignore`（哪些东西不进镜像）｜`docker-compose.yml`（一条命令起服务）。

```bash
docker build -t campus-agent:day18 .                 # 造镜像（首次约 6 分钟，主要是下 torch）
docker run -d --name campus-agent -p 8000:8000 --env-file .env campus-agent:day18
docker ps                                            # STATUS 里出现 (healthy)
docker logs campus-agent                             # 服务日志
docker stop campus-agent && docker rm campus-agent   # 停掉并删除容器
# 或者用 compose：docker compose up -d --build
```

要点：

- `.env` 不进镜像（被 `.dockerignore` 挡掉），运行时用 `--env-file .env` 传；换台机器只换 key
- 镜像里没有 `.venv` 和本地索引：`RUN python rag_build.py` 在构建时下载 embedding 模型并重建索引（83 块 × 512 维）
- 容器里 `HOST` 必须是 `0.0.0.0`（`127.0.0.1` 只有容器自己能访问），Dockerfile 里已设好
- torch 装 CPU 版（`--index-url https://download.pytorch.org/whl/cpu`）：PyPI 默认的 Linux 版会拖来 2 GB 多的 CUDA 包
- 国内网络：OrbStack 的 Docker daemon 配了镜像加速（`~/.orbstack/config/docker.json`），pip 用清华源，模型用 hf-mirror

实测（macOS / OrbStack / arm64）：

| 项 | 结果 |
|---|---|
| 镜像 `campus-agent:day18` | 磁盘占用 2.23 GB（压缩内容 495 MB） |
| 分层 | torch(CPU) 867 MB + 其它依赖 611 MB + 模型与索引 98 MB + 代码 0.2 MB |
| 构建耗时 | 约 6 分钟（主要是下载） |
| 容器启动 | 约 5 秒（模型在镜像里，不用联网） |
| `/health` | `200`，`chunks: 83`，Docker 体检 `(healthy)` |
| `/api/search` | `200`，298 ms |
| `/api/chat`「国家奖学金多少钱？」 | `200`，0.91 s，调 `handbook_search`，引用 1 条 |

### 临时公网演示（Day 19 · 第一步，localhost.run）

没有云服务器时，先用 SSH 反向隧道让别人也能打开：链接是公网 https，后端还是你本机的容器。

```bash
# Mac 终端执行（保持这个窗口开着；Ctrl+C 停止）
ssh -o StrictHostKeyChecking=no -R 80:localhost:8000 nokey@localhost.run
# 输出里会有一行：xxxxx.app.lhr.life tunneled with tls termination, https://xxxxx.app.lhr.life
```

- 原理：你的 Mac 主动连到 localhost.run，公网请求从对方服务器经这条 SSH 连接转回本机 8000 —— 不需要公网 IP，也不用买服务器
- 实测（容器在跑时）：公网 `/health` 200（`chunks: 83`）、首页 200、`/api/chat`「图书馆几点关门？」200，往返 4.8 s（服务内部 2.1 s，隧道往返加约 2.7 s）
- 限制：Mac 睡眠/断网/关终端就断；免费版每次重连地址会变；只适合演示，不算正式上线
- 注意：链接谁拿到都能调 `/api/chat` 花 token；后端已有限流（60 次/分钟/IP）和排队保护，别长时贴到公开群
- 备选 `cloudflared tunnel --url http://127.0.0.1:8000`（Cloudflare）：本机试时申请地址返回 `429`，所以换成了 localhost.run

### LoRA 微调（路线二 · L1、L2 已跑通）

路线顺序：RAG 工程深化（Day 16~19）→ **LoRA 微调** → RAG 与微调结合。本机 M1 / 8GB，跑 `Qwen2.5-0.5B-Instruct`（494M 参数，fp16 约 1.0 GB）。

| 步骤 | 做什么 | 实测结果 |
|---|---|---|
| L1 环境 + 基线 | 装 `peft`/`accelerate`，下 `Qwen2.5-0.5B-Instruct`（hf-mirror，1.00 GB） | 加载 4.2 s，MPS 占 1.01 GB，生成 ~35 tok/s；问「图书馆几点关门」答"无法提供" |
| L2 玩具数据 | `lora_data_toy.jsonl` 45 条「意图分类」数据（教务/生活/其他，只输出 JSON）；`lora_train.py` r=8、alpha=16、挂 `q/k/v/o` 四个投影，6 epoch | 可训练 **1,081,344** / 总 495,114,112 = **0.22%**；loss 0.1634 → 0.0003；每 epoch 16 s，共 1 分 45 秒；适配器 `adapter_model.safetensors` **4.35 MB** |
| 训前 vs 训后（6 道训练集外的题） | `lora_infer.py` 不带适配器 / `--adapter lora_adapter` | 原模型全猜「生活」→ **1/6**；挂 LoRA 后 → **6/6**（转专业=教务、宿舍=生活、推荐歌=其他、缓考=教务、校车=生活、天气=其他） |

```bash
# 运行（先装依赖：peft accelerate）
.venv/bin/python lora_train.py                          # 训练，约 2 分钟
.venv/bin/python lora_infer.py                          # 训前基线
.venv/bin/python lora_infer.py --adapter lora_adapter   # 训后对比
```

下一步：L3 换校园问答正式数据（拒答/路由判断），L4 评测对比，L5 合并适配器 + 写简历。

## 进度

- [x] Day 0：环境和 API key
- [x] Day 1：Git 流程，推送到 GitHub
- [x] Day 2：第一个模型请求 `hello_llm.py`
- [x] Day 3：多轮对话 + 流式输出 `chat.py`
- [x] Day 4：工具调用 `tool_demo.py`、`agent_cli.py`
- [x] Day 7：embedding 初体验 `embedding_demo.py`
- [x] Day 8：手写 RAG：建库 `rag_build.py` + 问答 `rag.py`
- [x] Day 9：RAG 评测 `eval_set.json` + `eval_rag.py`（42 题全部通过）
- [x] Day 10：LangChain 组件重写 RAG `langchain_rag.py`
- [x] Day 11：LangGraph 分支循环 RAG `langgraph_rag.py`
- [x] Day 12：综合项目校园问答助手 `campus_agent.py`
- [x] Day 13：引用去重 + 评测集扩展 `agent_eval_extra.json` + `eval_agent.py`（54 题全部通过）
- [x] Day 14：引用内容核查 `cite_audit.py`（67 处引用支持率 99%）
- [x] Day 15：本地网页版 `web_app.py` + `web_ui.html`（Flask 后端 + 聊天页面）
- [x] Day 16：RAG 部署（一）服务化：配置外置、`/health`、`/api/search`、统一返回格式、请求日志与耗时
- [x] Day 17：RAG 部署（二）并发与限流：排队上限/超时（503）、IP 限流（429）、压测脚本 `bench.py`（P50/P95/吞吐）
- [x] Day 18：RAG 部署（三）容器化：`Dockerfile` + `.dockerignore` + `docker-compose.yml`，镜像 2.23 GB，容器内 `/health` `/api/search` `/api/chat` 验证通过
- [x] 知识库与评测扩容：知识库 14 篇 / 83 块；评测集 135 题 + 助手 150 题全部通过；`get_weather` 接 Open-Meteo 实时天气（失败回退示例数据）
- [ ] Day 19：公网部署 —— 临时公网演示已完成（localhost.run SSH 反向隧道，https 实测可用）；正式部署（云服务器 + 域名/HTTPS）待做
- [x] LoRA L1：环境（`peft 0.22` / `accelerate 1.16`）+ 下载 Qwen2.5-0.5B-Instruct + MPS 基线（加载 4.2s、1.01GB、35 tok/s）
- [x] LoRA L2：45 条玩具数据跑通 LoRA（r=8，可训 0.22%，loss 0.163→0.0003，适配器 4.35MB，6 道留出题 1/6 → 6/6）
- [ ] LoRA L3：校园问答正式数据（拒答/路由判断）
- [ ] LoRA L4：评测对比（训前/训后、r=8 vs 16）
- [ ] LoRA L5：合并适配器 + 推理一致性验证 + 文档/简历
