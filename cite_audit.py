"""Day 14 · 引用内容核查：回答里的 [n] 真的被对应资料支持吗？

eval_agent.py 只查了“回答里的 [n] 是工具发过的编号”——编号合法 ≠ 引对了：
模型可能把甲句的结论标到讲乙事的资料块上（编号合法，但内容对不上）。
这里在“一定会带引用”的题上（eval_set 110 道可答 + extra 3 道 need_cite = 113 道）做两路核对：

  1. 数字核对（规则，便宜）：引句里的阿拉伯数字（如 800、22:00、1.2）要能在被引资料里找到
  2. 内容核对（模型当裁判）：把（引句, 资料原文）交给模型判 SUPPORTED / PARTIAL / UNSUPPORTED

“引句”怎么切：一个 [n] 管的是它前面、上一个 [n] 之后（或本句开头）的那段话。
  例：“国家奖学金 2 万元[1]，学业奖学金一等奖 0.8 万元[2]。”
      [1] 的引句 = “国家奖学金 2 万元”；[2] 的引句 = “学业奖学金一等奖 0.8 万元”。
  如果是 [1][2] 连着标，后一个的引句为空，就退回整句（两个编号都对整句负责）。

运行：
  .venv/bin/python cite_audit.py --quick   # 抽样 27 + 3 = 30 题
  .venv/bin/python cite_audit.py           # 113 题全量（约 5~8 分钟）
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

import campus_agent as ca
from eval_rag import CITE_RE, norm

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
model_name = os.getenv("LLM_MODEL", "deepseek-flash").strip()

NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
LABEL_RE = re.compile(r"UNSUPPORTED|PARTIAL|SUPPORTED")  # 注意：UNSUPPORTED 里含 SUPPORTED，长的放前面
WORKERS = 4

# 核查用的模型：和助手同一个 key / 模型，只是换了一份 prompt 当“裁判”
llm = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)

JUDGE_PROMPT = """你是严格的事实核查员。下面给你【句子】和【资料】，判断资料是否支持句子里的说法。
第一行只写结论标签（三选一），第二行用一句中文说理由：
SUPPORTED：资料明确写到了句子里的信息（换个说法也算，如“三年”和“3 年”）
PARTIAL：资料只支持一部分，或数字/说法有出入
UNSUPPORTED：资料没提到这件事，或与资料矛盾
注意：句子可能只是列表里的一个词或短语（如“录取通知书”“成绩单”），只要资料里写了这个内容就算 SUPPORTED。

【资料】
{chunk}

【句子】
{claim}"""


LEAD_IN_RE = re.compile(r"(如下|以下|下列|包括|包括以下|有)")  # “需要携带以下材料 [1]：”这类领起句


def split_citations(answer: str) -> list[dict]:
    """把回答拆成一条条引用：{"num": 编号, "claim": 引句, "sentence": 所在整句}。"""
    out: list[dict] = []
    # 按句末标点和换行切句，记下每句在原文里的位置
    bounds = [0] + [m.end() for m in re.finditer(r"[。！？!?\n]", answer)] + [len(answer)]
    prev_clean = ""  # 上一句（去掉引用号后的文字）：处理“句号后才标 [1]”的情况
    prev_intro = ""  # 最近的“非列表项”句子（比如列表前的“需要携带以下材料”）：给短列表项补上下文
    for s, e in zip(bounds, bounds[1:]):
        sent = answer[s:e]
        matches = list(CITE_RE.finditer(sent))
        prev_end = 0
        for m in matches:
            claim = CITE_RE.sub("", sent[prev_end:m.start()]).strip(" \t，,、：:；;")
            if len(claim) < 4:  # 连着标 [1][2] 或引句太短：退回整句
                claim = CITE_RE.sub("", sent).strip(" \t，,、：:；;。！？!?\n")
            if len(claim) < 2:  # 引用号单独落在句号后面（“…通报批评。[1]”）：算到上一句头上
                claim = prev_clean
            # 列表项（“- 录取通知书 [1]”）太短，单独看没头没尾：把列表前的领起句并进来
            if re.match(r"^[-*·•\d]", claim) and len(claim) < 30 and prev_intro:
                claim = f"{prev_intro}：{claim.lstrip('-*·•0123456789. 、')}"
            # 引句是“材料如下 / 包括以下”这种领起句时，真正的条目在后面（列表里），
            # 把编号之后到下一个空行之间的内容并进引句，否则裁判只看到“如下”两个字会判不支持
            if LEAD_IN_RE.search(claim[-12:]):
                tail = answer[e:].lstrip(" \t\r\n：:")
                tail = re.split(r"\n\s*\n", tail)[0]
                tail = CITE_RE.sub("", tail)[:300].strip()
                if tail:
                    claim = f"{claim}：{tail.replace(chr(10), '；')}"
            out.append({"num": int(m.group(1)), "claim": claim, "sentence": sent.strip()})
            prev_end = m.end()
        cleaned = CITE_RE.sub("", sent).strip(" \t，,、：:；;。！？!?\n")
        if cleaned:
            prev_clean = cleaned
            if not re.match(r"^[-*·•\d]", cleaned):
                prev_intro = cleaned
    return out


def check_numbers(claim: str, chunk: str) -> list[str]:
    """引句里的阿拉伯数字在资料里找不到的，返回这些数字（空列表 = 都对得上）。"""
    chunk_norm = norm(chunk)
    missing: list[str] = []
    for tok in NUM_RE.findall(claim):
        tok_norm = norm(tok)
        pattern = r"(?<![\d.])" + re.escape(tok_norm) + r"(?![\d.])"
        if not re.search(pattern, chunk_norm):
            missing.append(tok)
    return missing


def judge(claim: str, chunk: str) -> tuple[str, str]:
    """让模型判“资料支不支持这句话”，返回 (标签, 理由)。"""
    if not claim.strip():
        return "EMPTY", "编号前面没有文字，没法核对"
    resp = llm.invoke([HumanMessage(content=JUDGE_PROMPT.format(chunk=chunk, claim=claim))])
    text = str(resp.content or "")
    m = LABEL_RE.search(text)
    label = m.group(0) if m else "NO_LABEL"
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    reason = lines[1][:70] if len(lines) > 1 else ""
    return label, reason


def main() -> None:
    quick = "--quick" in sys.argv

    handbook = json.loads((BASE_DIR / "eval_set.json").read_text(encoding="utf-8"))
    extra = json.loads((BASE_DIR / "agent_eval_extra.json").read_text(encoding="utf-8"))

    questions = [q["question"] for q in handbook if q["source"] is not None]
    if quick:
        questions = questions[::4]  # 110 道里均匀抽 27 道
    questions += [q["question"] for q in extra if q.get("need_cite")]  # 3 道多跳题固定跑

    print(f"引用内容核查：{len(questions)} 道题" + ("（--quick 抽样）" if quick else "") + "\n")

    # ---------- 1. 逐题跑助手（有全局引用表，必须串行） ----------
    records: list[dict] = []
    for i, question in enumerate(questions, 1):
        ca.reset_citations()
        result = ca.agent.invoke({"messages": [{"role": "user", "content": question}]})
        answer = str(result["messages"][-1].content or "")
        cites = split_citations(answer)
        print(f"[{i:02d}] {question}  → {len(cites)} 处引用")
        records.append({"question": question, "answer": answer, "chunks": ca.issued_chunks()})

    # ---------- 2. 拆出所有 (引句, 编号) 对，逐个核对 ----------
    items: list[dict] = []
    for r in records:
        for c in split_citations(r["answer"]):
            c["question"] = r["question"]
            c["chunk"] = r["chunks"].get(c["num"])
            items.append(c)

    def audit(it: dict) -> dict:
        if it["chunk"] is None:
            it["missing_nums"] = []
            it["label"], it["reason"] = "NO_CHUNK", "编号不是工具发过的"
        else:
            it["missing_nums"] = check_numbers(it["claim"], it["chunk"])
            it["label"], it["reason"] = judge(it["claim"], it["chunk"])
        return it

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        items = list(pool.map(audit, items))

    # ---------- 3. 汇总 ----------
    total = len(items)
    exists = sum(1 for it in items if it["chunk"] is not None)
    num_checked = sum(1 for it in items if it["chunk"] is not None and NUM_RE.search(it["claim"]))
    num_ok = sum(1 for it in items
                 if it["chunk"] is not None and NUM_RE.search(it["claim"]) and not it["missing_nums"])
    labels = {"SUPPORTED": 0, "PARTIAL": 0, "UNSUPPORTED": 0, "EMPTY": 0, "NO_LABEL": 0, "NO_CHUNK": 0}
    for it in items:
        labels[it["label"]] = labels.get(it["label"], 0) + 1

    print("\n================ 汇总 ================")
    print(f"引用总数（一处 [n] 算一条）：{total} 条，来自 {len(records)} 道题")
    print(f"  编号是工具发过的：{exists}/{total} = {exists / total:.0%}")
    print(f"  数字核对通过（引句含阿拉伯数字的 {num_checked} 条）：{num_ok}/{num_checked} = {num_ok / num_checked:.0%}"
          if num_checked else "  数字核对：引句里没有阿拉伯数字")
    print(f"  模型判定资料支持（SUPPORTED）：{labels['SUPPORTED']}/{total} = {labels['SUPPORTED'] / total:.0%}")
    print(f"    部分支持 PARTIAL：{labels['PARTIAL']}    不支持 UNSUPPORTED：{labels['UNSUPPORTED']}"
          f"    空引句：{labels['EMPTY']}    判不出来：{labels['NO_LABEL']}")

    flagged = [it for it in items
               if it["chunk"] is None or it["missing_nums"] or it["label"] != "SUPPORTED"]
    if flagged:
        print(f"\n需要人工看一眼的引用（{len(flagged)} 条）：")
        for it in flagged:
            print(f"  - 题：{it['question']}")
            print(f"    引句：“{it['claim']}” [{it['num']}]")
            print(f"    判定：{it['label']}  {it['reason']}")
            if it["missing_nums"]:
                print(f"    数字对不上：{it['missing_nums']}")
            chunk_preview = (it["chunk"] or "（无此编号）").replace("\n", " ")[:60]
            print(f"    资料 [{it['num']}]：{chunk_preview}…")
    else:
        print("\n所有引用都通过：编号存在、数字对得上、资料支持。")


if __name__ == "__main__":
    main()
