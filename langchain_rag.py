"""Day 10 · LangChain 第三步：用组件重写 RAG（对照手写版 rag_build.py + rag.py）

手写版：自己切块 → bge 变向量 → npz/json 存索引 → 余弦 top3 → 拼 prompt → 调模型
LangChain：TextSplitter 切块 → HuggingFaceEmbeddings 向量化 → InMemoryVectorStore 向量库
           → Retriever 取 top3 → ChatPromptTemplate 拼 prompt → 用 | 串成一条链

运行：.venv/bin/python langchain_rag.py
"""

import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import MarkdownHeaderTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "rag_docs"
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
llm_model = os.getenv("LLM_MODEL", "deepseek-flash").strip()

TOP_K = 3

SYSTEM_PROMPT = """你是一个只依据给定资料回答问题的助手，请遵守以下规则：
1. 只使用【资料】里的内容回答，不要使用资料之外的知识；
2. 回答中每一个关键结论后面都用 [编号] 标注出处，例如：图书馆晚上 10 点闭馆 [1]；
3. 如果【资料】里找不到能回答问题的内容，就直接回答“提供的资料中没有找到相关信息”，不要猜测；
4. 用简洁的中文回答。"""


def format_docs(docs: list[Document]) -> str:
    """把检索到的几块资料按 [1][2][3] 编号，对应手写版 build_messages 里的拼法。"""
    return "\n\n".join(
        f"[{i}] （来源：{d.metadata['source']}）\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


# ---------- 1) 读文档：一个文件一个 Document（文字 + metadata） ----------
documents = [
    Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
    for path in sorted(DOCS_DIR.glob("*.md"))
]

# ---------- 2) 切块：对应手写版 split_markdown（按 ## 小节切） ----------
# MarkdownHeaderTextSplitter 按标题层级切：'#' 存进 metadata["title"]，'##' 存进 metadata["section"]。
# 标题下面那段“> 说明”没有小节名，和手写版一样跳过。
# （如果文档是没有标题结构的纯文本，才用 RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50) 按长度递归切）
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")],
    strip_headers=True,
)
chunks: list[Document] = []
for doc in documents:
    for piece in splitter.split_text(doc.page_content):
        section = piece.metadata.get("section", "")
        if not section:
            continue
        title = piece.metadata.get("title", "")
        chunks.append(Document(
            page_content=f"《{title}》{section}\n{piece.page_content}",
            metadata={"source": doc.metadata["source"], "section": section},
        ))
print(f"{len(documents)} 篇文档 → 切成 {len(chunks)} 块（每块带着 source 和 section）")

# ---------- 3) 向量化 + 向量库：对应手写版 bge 编码 + rag_index.npz/json ----------
# 才 20 多块，放内存就够了，不用自己存文件；HuggingFaceEmbeddings 就是把 bge 包成组件
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={"local_files_only": True, "device": "cpu"},  # 用本机缓存，不联网
)
vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(chunks)

# ---------- 4) 检索器：对应手写版 search(qv, vectors, chunks, top_k=3) ----------
retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

# ---------- 5) prompt 模板：对应手写版 SYSTEM_PROMPT + build_messages ----------
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("user", "【资料】\n{context}\n\n【问题】\n{question}"),
])

# ---------- 6) 模型 ----------
model = ChatOpenAI(
    model=llm_model,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)

# ---------- 7) 串成链（LCEL）：问题 → 检索 → 拼 prompt → 模型 → 纯文本 ----------
# 竖线 | 就是“把上一步的输出交给下一步”，和 Unix 管道一个意思
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

print("\n输入问题开始问；/exit 退出。\n")
while True:
    try:
        question = input("你: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not question:
        continue
    if question == "/exit":
        break

    # 把检索结果单独打印出来（带分数），和手写版对得上
    hits = vector_store.similarity_search_with_score(question, k=TOP_K)
    print("\n【检索到 top 3】")
    for rank, (doc, score) in enumerate(hits, 1):
        preview = doc.page_content.replace("\n", " ")[:30]
        print(f"  [{rank}] {score:.3f}  {doc.metadata['source']} | {preview}…")

    answer = rag_chain.invoke(question)  # 想流式：换成 rag_chain.stream(question) 逐段打印
    print(f"\nAI: {answer}\n")
