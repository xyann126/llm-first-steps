"""L2 · LoRA 训练：用 45 条玩具数据把整条流程跑通

任务：校园问答「意图分类」——学生问题分 教务 / 生活 / 其他，只输出 JSON
数据：lora_data_toy.jsonl，每行 {"instruction": 学生问题, "output": 期望输出}
做法：原模型全部参数冻结，只在注意力的 q/k/v/o 四个投影层旁挂 LoRA 旁路（A、B），
      只训练这 100 万出头个参数（约 0.22%），训完 save_pretrained 得到一个几 MB 的适配器。

运行：
  .venv/bin/python lora_train.py                 # 默认 r=8 alpha=16 6 轮
  .venv/bin/python lora_train.py --epochs 2 --r 16
产物：lora_adapter/adapter_config.json + adapter_model.safetensors
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE = Path(os.path.expanduser("~")) / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"

# LoRA 挂在哪些层上：注意力四个投影；想连 MLP 一起微调就加上 gate_proj, up_proj, down_proj
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

SYSTEM = (
    "你是校园问答助手的意图分类器。根据学生的问题判断它属于哪一类："
    "教务、生活、其他。教务指选课、成绩、考试、学籍等；生活指宿舍、食堂、校车、校园卡等；"
    "其余都算其他。只输出 JSON，例如 {\"intent\": \"教务\"}，不要解释。"
)


def find_model_path() -> str:
    """在 HF 缓存里找 Qwen2.5-0.5B-Instruct 的快照目录。"""
    snaps = sorted(CACHE.glob("*"))
    if not snaps:
        raise SystemExit(
            "没找到模型缓存，先下载：\n"
            "  HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 .venv/bin/python -c "
            "\"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')\""
        )
    return str(snaps[-1])


def load_data(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or "instruction" not in rows[0] or "output" not in rows[0]:
        raise SystemExit('数据格式应为每行 {"instruction": ..., "output": ...}')
    return rows


def build_example(tok, instruction: str, output: str):
    """把一条样本变成 (input_ids, labels)：prompt 部分的 label 是 -100，不参与 loss。"""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(output, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    labels = [-100] * len(prompt_ids) + answer_ids
    return prompt_ids + answer_ids, labels


def collate(batch, pad_id: int):
    max_len = max(len(ids) for ids, _ in batch)
    input_ids, labels, masks = [], [], []
    for ids, lab in batch:
        n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * n)
        labels.append(lab + [-100] * n)
        masks.append([1] * len(ids) + [0] * n)
    return torch.tensor(input_ids), torch.tensor(masks), torch.tensor(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE_DIR / "lora_data_toy.jsonl"))
    ap.add_argument("--out", default=str(BASE_DIR / "lora_adapter"))
    ap.add_argument("--r", type=int, default=8, help="LoRA 秩，越大旁路越宽")
    ap.add_argument("--alpha", type=int, default=16, help="缩放系数，常用 r 或 2r")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(find_model_path())
    rows = load_data(Path(args.data))
    data = [build_example(tok, r["instruction"], r["output"]) for r in rows]
    print(f"数据 {len(data)} 条 | 最长样本 {max(len(x[0]) for x in data)} tokens | 设备 {device}")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(find_model_path(), dtype=torch.float16).to(device)
    model.config.use_cache = False
    lora = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"加载 {time.time() - t0:.1f}s | 可训练 {trainable:,} / 总 {total:,} = {trainable / total * 100:.2f}%")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    model.train()
    for ep in range(1, args.epochs + 1):
        random.shuffle(data)
        tot_loss, seen, t1 = 0.0, 0, time.time()
        for i in range(0, len(data), args.batch_size):
            batch = data[i:i + args.batch_size]
            ids, mask, labels = [t.to(device) for t in collate(batch, tok.pad_token_id)]
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            tot_loss += loss.item() * len(batch)
            seen += len(batch)
        print(f"epoch {ep}/{args.epochs}  loss={tot_loss / seen:.4f}  本 epoch {time.time() - t1:.0f}s")

    out = Path(args.out)
    model.save_pretrained(str(out))
    print("适配器已保存到", out)
    for p in sorted(out.iterdir()):
        size = p.stat().st_size
        print(f"  {p.name}  {size / 1024:.0f} KB" if size < 1e6 else f"  {p.name}  {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
