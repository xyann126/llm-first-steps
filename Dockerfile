# Day 18 · 把校园问答助手装进一个“集装箱”
# 构建：docker build -t campus-agent:day18 .
# 运行：docker run -d --name campus-agent -p 8000:8000 --env-file .env campus-agent:day18
FROM python:3.13-slim

# PYTHONUNBUFFERED：日志不攒着，docker logs 能立刻看到
# PIP_INDEX_URL / HF_ENDPOINT：国内镜像源，构建快
# HOST=0.0.0.0：容器里的 127.0.0.1 只有容器自己能访问，必须监听所有网卡
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_DISABLE_XET=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# 1) 先只拷依赖清单：依赖这一层会被缓存，以后改代码不用重新装一遍
COPY requirements.txt .
# CPU 版 torch：PyPI 默认的 Linux 版会顺带装上几个 GB 的 CUDA 包（给 GPU 用的），
# 我们这台机器没 GPU，只装 CPU 版，镜像小一大截
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install -r requirements.txt

# 2) 再拷代码和手册（.dockerignore 已经把 .env / .venv / 索引挡在外面）
COPY . .

# 3) 构建时下载 embedding 模型 + 重建索引：镜像自带模型，启动时不用联网等
RUN python rag_build.py

EXPOSE 8000

# 健康检查：镜像里没有 curl，直接让 python 去问自己的 /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=3)"

# 注意：这里不写 --host 参数，web_app.py 会自己读 HOST / PORT 环境变量
CMD ["python", "web_app.py"]
