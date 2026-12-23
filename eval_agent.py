"""Day 13 · 评测校园问答助手（campus_agent）——在手册 RAG 评测上，加上 agent 层的检查

评测集：
  eval_set.json         135 道手册题（可答 110 + 无答案 25）——沿用 RAG 评测用过的题
  agent_eval_extra.json 15 道新题：天气 / 时间 / 算术 / 闲聊 / 混合 / 手册混合

查什么：
  手册可答题：有没有调 handbook_search、要点全不全、引用编号合不合法
  手册无答案题：有没有先查手册、拒答对不对
  新题：该调的工具调了没（不该调的没乱调）、结果（要点 / 正则 / 引用）对不对

运行：
  .venv/bin/python eval_agent.py            # 150 题全量（约 6~10 分钟）
  .venv/bin/python eval_agent.py --quick    # 手册可答题均匀抽 27 道 + 25 道无答案 + 15 道新题（约 3 分钟）
"""

import json
import re
import sys
from pathlib import Path

import campus_agent as ca
from eval_rag import CITE_RE, REFUSAL_WORDS, norm

BASE_DIR = Path(__file__).resolve().parent
HANDBOOK_PATH = BASE_DIR / "eval_set.json"
EXTRA_PATH = BASE_DIR / "agent_eval_extra.json"


def run_question(question: str):
    """跑一道题。返回：(调过的工具名列表, 最终回答, 工具发过的引用编号集合)。"""
    ca.reset_citations()
    result = ca.agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result["messages"]

    called: list[str] = []
    for m in messages:
        if type(m).__name__ == "AIMessage" and m.tool_calls:
            called.extend(tc["name"] for tc in m.tool_calls)

    answer = str(messages[-1].content or "")
    issued = set(ca.issued_chunks())
    return called, answer, issued


def main() -> None:
    quick = "--quick" in sys.argv

    handbook = json.loads(HANDBOOK_PATH.read_text(encoding="utf-8"))
    extra = json.loads(EXTRA_PATH.read_text(encoding="utf-8"))

    answerable = [q for q in handbook if q["source"] is not None]
    no_answer = [q for q in handbook if q["source"] is None]
    if quick:
        answerable = answerable[::4]  # 110 道里均匀抽 27 道

    print(f"开始评测校园助手：手册可答题 {len(answerable)} + 无答案题 {len(no_answer)} + 新题 {len(extra)}"
          + ("（--quick 抽样）" if quick else "") + "\n")

    stats = {k: 0 for k in [
        "ha_total", "ha_tool", "ha_answer", "ha_cite",
        "hn_total", "hn_ok",
        "ex_total", "ex_tool", "ex_result",
    ]}
    failures: list[tuple[str, str, str]] = []
    idx = 0

    # ---------- 1. 手册可答题（expect 关键词组沿用 eval_set.json 的） ----------
    for q in answerable:
        idx += 1
        called, answer, issued = run_question(q["question"])
        tool_ok = "handbook_search" in called
        groups_ok = [any(alt in norm(answer) for alt in g) for g in q["expect"]]
        answer_ok = all(groups_ok)
        cites = [int(n) for n in CITE_RE.findall(answer)]
        cite_ok = bool(cites) and set(cites) <= issued

        stats["ha_total"] += 1
        stats["ha_tool"] += int(tool_ok)
        stats["ha_answer"] += int(answer_ok)
        stats["ha_cite"] += int(cite_ok)

        marks = f"查手册 {'✓' if tool_ok else '✗'}  要点 {'✓' if answer_ok else '✗'}  引用 {'✓' if cite_ok else '✗'}"
        print(f"[{idx:02d}] 手册可答  {marks}  {q['question']}")

        if not (tool_ok and answer_ok and cite_ok):
            reasons = []
            if not tool_ok:
                reasons.append(f"没调 handbook_search（调了 {called}）")
            if not answer_ok:
                reasons.append(f"漏要点 {[g for g, ok in zip(q['expect'], groups_ok) if not ok]}")
            if not cite_ok:
                reasons.append(f"引用不合法：答案里 {cites}，工具发过的 {sorted(issued)}")
            failures.append((q["question"], "；".join(reasons), answer[:80]))

    # ---------- 2. 手册无答案题：先查手册 + 正确拒答 ----------
    for q in no_answer:
        idx += 1
        called, answer, issued = run_question(q["question"])
        tool_ok = "handbook_search" in called
        refused = any(w in answer for w in REFUSAL_WORDS)
        ok = tool_ok and refused

        stats["hn_total"] += 1
        stats["hn_ok"] += int(ok)
        print(f"[{idx:02d}] 手册无答  查手册 {'✓' if tool_ok else '✗'}  拒答 {'✓' if refused else '✗'}  {q['question']}")

        if not ok:
            reasons = []
            if not tool_ok:
                reasons.append(f"没查手册（调了 {called}）")
            if not refused:
                reasons.append("没有拒答")
            failures.append((q["question"], "；".join(reasons), answer[:80]))

    # ---------- 3. 新题：工具选择 + 结果 ----------
    for q in extra:
        idx += 1
        called, answer, issued = run_question(q["question"])
        must = q.get("must_tools", [])
        forbid = q.get("forbid_tools", [])
        tools_ok = all(t in called for t in must) and not (set(forbid) & set(called))

        groups_ok = [any(alt in norm(answer) for alt in g) for g in q.get("expect", [])]
        regex_ok = all(re.search(p, answer) for p in q.get("regex", []))
        cites = [int(n) for n in CITE_RE.findall(answer)]
        cite_ok = (not q.get("need_cite")) or (bool(cites) and set(cites) <= issued)
        result_ok = all(groups_ok) and regex_ok and cite_ok

        stats["ex_total"] += 1
        stats["ex_tool"] += int(tools_ok)
        stats["ex_result"] += int(result_ok)

        marks = f"工具 {'✓' if tools_ok else '✗'}  结果 {'✓' if result_ok else '✗'}"
        print(f"[{idx:02d}] {q['type']:<7s} {marks}  {q['question']}   ← 调了 {called or '无'}")

        if not (tools_ok and result_ok):
            reasons = []
            if not tools_ok:
                reasons.append(f"工具不对：要 {must}、别 {forbid}，实际 {called}")
            if not result_ok:
                if not all(groups_ok):
                    reasons.append(f"漏要点 {[g for g, ok in zip(q.get('expect', []), groups_ok) if not ok]}")
                if not regex_ok:
                    reasons.append(f"正则不匹配 {q.get('regex')}")
                if not cite_ok:
                    reasons.append(f"引用不合法：{cites}，工具发过的 {sorted(issued)}")
            failures.append((q["question"], "；".join(reasons), answer[:80]))

    # ---------- 汇总 ----------
    ha, hn, ex = stats["ha_total"], stats["hn_total"], stats["ex_total"]
    print("\n================ 汇总 ================")
    print(f"手册可答题：{ha} 道")
    print(f"  调了 handbook_search：{stats['ha_tool']}/{ha} = {stats['ha_tool'] / ha:.0%}")
    print(f"  要点覆盖：{stats['ha_answer']}/{ha} = {stats['ha_answer'] / ha:.0%}")
    print(f"  引用编号合法：{stats['ha_cite']}/{ha} = {stats['ha_cite'] / ha:.0%}")
    print(f"手册无答案题：{hn} 道")
    print(f"  先查手册且正确拒答：{stats['hn_ok']}/{hn} = {stats['hn_ok'] / hn:.0%}")
    print(f"新增工具 / 闲聊 / 混合题：{ex} 道")
    print(f"  工具选择正确：{stats['ex_tool']}/{ex} = {stats['ex_tool'] / ex:.0%}")
    print(f"  结果正确（要点 / 正则 / 引用）：{stats['ex_result']}/{ex} = {stats['ex_result'] / ex:.0%}")

    if failures:
        print(f"\n没满分的题（{len(failures)} 道）：")
        for q, why, ans in failures:
            print(f"  - {q}\n      原因：{why}\n      回答：{ans}…")
    else:
        print("\n全部通过。")


if __name__ == "__main__":
    main()
