"""Day 8 · 手写 RAG 第一步：建库

文档 → 切块 → 每块变成向量 → 存进两个索引文件：
  rag_index.json  每一块的文字 + 来源（给人看的）
  rag_index.npz   每一块的向量（给程序算相似度用的）

运行：.venv/bin/python rag_build.py
"""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "rag_docs"
INDEX_JSON = BASE_DIR / "rag_index.json"
INDEX_NPZ = BASE_DIR / "rag_index.npz"

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
CHUNK_SIZE = 300     # 每块最多约 300 字
CHUNK_OVERLAP = 50   # 相邻两块重叠 50 字：一句话被切开时，两边都还留着半句上下文


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度：和 embedding_demo 里一样，越接近 1 越像。"""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_embedder() -> SentenceTransformer:
    """加载 embedding 模型：优先用本机缓存（不联网，速度也快），没有缓存时才联网下载。"""
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception:
        print("本机没有模型缓存，正在从镜像下载模型……")
        return SentenceTransformer(MODEL_NAME)


def split_markdown(text: str) -> tuple[str, list[tuple[str, str]]]:
    """按 Markdown 的 '## 小节' 把一篇文档拆开，返回 (文章标题, [(小节名, 正文), ...])。"""
    title = ""
    cur_name = None
    cur_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if cur_name is not None:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append((cur_name, body))
            cur_name = line[3:].strip()
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)

    if cur_name is not None:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_name, body))
    return title, sections


def split_long_text(text: str, size: int, overlap: int) -> list[str]:
    """把长正文切成不超过 size 字的块，相邻块重叠 overlap 字；尽量在句号处断开。"""
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind("。", start + size // 2, end)  # 在后半段找最近的句号
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks() -> list[dict]:
    """读 rag_docs 下的所有 .md，切成块。

    每块文字前面都拼上「《文章标题》小节名」：
    块被切开后单看正文可能不知道在说啥，带上标题检索会更准。
    """
    chunks: list[dict] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        title, sections = split_markdown(path.read_text(encoding="utf-8"))
        for section, body in sections:
            for piece in split_long_text(body, CHUNK_SIZE, CHUNK_OVERLAP):
                chunks.append({
                    "doc": path.name,
                    "section": section,
                    "text": f"《{title}》{section}\n{piece}",
                })
    return chunks


def search(query_vec: np.ndarray, vectors: np.ndarray, chunks: list[dict], top_k: int = 3):
    """拿问题的向量，和每一块比相似度，返回最像的 top_k 块。"""
    scores = [cosine(query_vec, v) for v in vectors]
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(scores[i], chunks[i]) for i in order]


def main() -> None:
    doc_files = sorted(DOCS_DIR.glob("*.md"))
    chunks = build_chunks()

    print(f"共读取 {len(doc_files)} 篇文档，切成 {len(chunks)} 块：\n")
    for i, c in enumerate(chunks, 1):
        preview = c["text"].replace("\n", " ")[:44]
        print(f"  [{i:02d}] {c['doc']} / {c['section']}  |  {preview}…")

    print("\n正在把每一块变成向量……")
    model = load_embedder()
    vectors = model.encode([c["text"] for c in chunks])

    np.savez(INDEX_NPZ, vectors=vectors)
    INDEX_JSON.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {INDEX_NPZ.name}：向量矩阵 {vectors.shape}（{len(chunks)} 块 × {vectors.shape[1]} 维）")
    print(f"已保存 {INDEX_JSON.name}：{len(chunks)} 条文字和来源")

    # 先不调大模型，看看检索找得准不准
    print("\n=== 检索测试（这一步只有 embedding，还没叫大模型）===")
    test_questions = [
        "奖学金申请要准备哪些材料",
        "在校外怎么下载论文",
        "宿舍能用多大功率的电器",
    ]
    for q in test_questions:
        qv = model.encode(q)
        print(f"\n问题：{q}")
        for score, c in search(qv, vectors, chunks, top_k=3):
            print(f"  {score:.3f}  {c['doc']} / {c['section']}")


if __name__ == "__main__":
    main()
