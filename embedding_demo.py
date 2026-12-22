"""Day 7 · embedding 初体验：把句子变成一串数字，用余弦相似度找“意思最像”的句子。

运行：.venv/bin/python embedding_demo.py
第一次运行会加载模型（约 96MB；已配置国内镜像 hf-mirror.com，模型已缓存在本机）。
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦相似度：越接近 1 意思越近，0 左右无关。"""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    print("正在加载模型……（第一次要等几十秒）")
    model = SentenceTransformer(MODEL_NAME)

    # ---------- 1) 看看“向量”长什么样 ----------
    text = "怎么申请奖学金"
    vec = model.encode(text)
    print(f"\n「{text}」变成了 {len(vec)} 个数字（这就是它的“坐标”）")
    print("前 5 个数字：", [round(float(x), 4) for x in vec[:5]])

    # ---------- 2) 字面不同但意思相近 vs 字面像但意思不同 ----------
    print("\n=== 两两比较相似度 ===")
    pairs = [
        ("怎么申请奖学金", "奖学金申请条件是什么"),
        ("怎么申请奖学金", "今天天气怎么样"),
        ("苹果手机多少钱", "苹果多少钱一斤"),
        ("北京明天会下雨吗", "明天北京有雨吗"),
    ]
    for a, b in pairs:
        va, vb = model.encode([a, b])
        print(f"  {cosine(va, vb):.3f}   「{a}」 vs 「{b}」")

    # ---------- 3) 用它来做“按意思检索” ----------
    docs = [
        "北邮图书馆早上 8 点开门，晚上 10 点闭馆。",
        "研究生的国家奖学金每年 9 月开始申请，需要提交成绩单和证明材料。",
        "新一代电子信息技术专业的学制是三年，最长不超过五年。",
        "校园网账号初始密码是身份证后六位。",
        "学校食堂三楼有清真窗口，晚上营业到九点。",
        "借书逾期每本每天罚款 0.1 元，累计上限 20 元。",
        "硕士学位论文答辩一般安排在第三学年的 5 月。",
        "体育馆羽毛球场地需要提前一天在系统里预约。",
	"北邮教三教学楼每晚 10 点锁门。",

    ]
    queries = [
        "奖学金什么时候申请",
        "借的书忘了还怎么罚钱",
        "羽毛球馆怎么订",
        "教学楼几点关门",
	"晚上十点以后还能进教三吗",

    ]

    doc_vecs = model.encode(docs)   # 8 段文档 → 8 个向量
    print(f"\n=== 按意思检索（{len(docs)} 段文档，每个问题找最像的 3 段）===")
    for q in queries:
        qv = model.encode(q)
        scores = [cosine(qv, dv) for dv in doc_vecs]
        top3 = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:3]
        print(f"\n问题：{q}")
        for i in top3:
            print(f"  {scores[i]:.3f}  {docs[i]}")


if __name__ == "__main__":
    main()
